# routes/voice_bot.py
from __future__ import annotations

import asyncio
import logging
import re
import time
import inspect
from typing import Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from openai.types.chat import ChatCompletionMessageParam

from services.session_manager import session_manager
from services.openai_service import (
    get_llm_reply_text,
    system_msg,
    user_msg,
    assistant_msg,
)
from services.twilio_service import hangup_call
from ws.stt_proxy import DeepgramSTT
from ws.tts_proxy import ElevenLabsTTS
from ws.gateway import (
    recv_twilio,
    send_twilio_media,
    send_twilio_mark,
    send_twilio_clear,
)
from utils.helpers import mulaw_b64_rms
from websockets.exceptions import (
    ConnectionClosed,
    ConnectionClosedError,
)

logger = logging.getLogger(__name__)
router = APIRouter()

# Twilio requires 20 ms pacing (160-byte μ-law frames @8 kHz).
_FRAME_SEC = 0.02

# We allow barge-in during this window after VAD/energy detects speech.
_HEARING_WINDOW_S = 1.2  # Reduced for faster interruption

# Energy-based speech detection (μ-law → PCM16 → RMS).
# Lowered threshold for more sensitive interruption
_RMS_SPEECH = 900  # More sensitive than 1100
_RMS_THROTTLE_S = 0.04  # Faster sampling for quicker detection

# Early-reply tuning on partials (for faster turn-taking).
_PARTIAL_MIN_WORDS = 6
_PARTIAL_PROMOTE_PAUSE_S = 0.5  # Reduced pause for faster response

# Energy barge requires sustained energy while the bot is speaking.
_ENERGY_BARGE_HITS = 3        # ~60 ms @ 20 ms frames
_ENERGY_BARGE_MIN_AGE_S = 0.35  # don't barge in first 350 ms of TTS

_SYS = (
    "You are a friendly voice assistant. Speak in short, natural "
    "sentences. No lists or markdown. If the user says goodbye, end "
    "the call."
)


def _is_goodbye(text: str) -> bool:
    return bool(re.search(r"\b(bye|goodbye|khuda hafiz)\b", text, re.I))


def _sanitize(text: str) -> str:
    text = re.sub(r"[`\*_#>\[\]\(\)]", "", text)
    text = re.sub(r"\s*[-•]\s*", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _looks_like_echo(last_bot: str, user_txt: str) -> bool:
    """Return True if user text is likely an echo of the last bot reply."""
    if not last_bot:
        return False
    a = re.sub(r"\W+", " ", last_bot.lower()).strip()
    b = re.sub(r"\W+", " ", user_txt.lower()).strip()
    if not a or not b:
        return False
    # Cheap similarity; avoids importing difflib for speed.
    aset, bset = set(a.split()), set(b.split())
    if not aset or not bset:
        return False
    overlap = len(aset & bset) / max(1, len(aset | bset))
    return overlap >= 0.55


# Very small stoplist so we don't pay a perf penalty
_STOP = {
    "a", "an", "the", "is", "are", "am", "to", "of", "in", "and", "or",
    "on", "for", "you", "me", "it", "that", "with", "my", "your", "i",
    "we", "they", "this", "there", "be", "was", "were", "do", "did",
    "can", "could", "would", "should", "please",
}


def _is_contentful_query(text: str) -> bool:
    """
    Heuristic: require >=5 tokens and at least 3 non-stopword tokens OR
    a question/intention cue. Filters out 'can you tell me', 'hello', etc.
    """
    t = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not t:
        return False
    words = [w for w in re.findall(r"[a-z']+", t) if w]
    if len(words) < 5:
        return False

    cues = {
        "what", "how", "why", "explain", "difference", "different",
        "types", "models", "overview", "compare", "benefits", "steps",
    }
    if any(w in cues for w in words):
        return True

    content = sum(1 for w in words if w not in _STOP)
    return content >= 3


async def _play_text(ws: WebSocket, sess, stream_sid: str, text: str) -> int:
    """
    Stream one TTS utterance with precise 20 ms pacing.
    Enhanced cancellation handling for proper interruption.
    """
    sent = 0
    preroll = 12           # ~240 ms at 20 ms/frame
    frame_dur = _FRAME_SEC
    sess.meta["cancel_speech"] = False

    try:
        async with ElevenLabsTTS() as tts:
            # Make TTS cancel callable available to other coroutines
            sess.meta["tts_cancel_active"] = tts.cancel_active

            gen = tts.synthesize_stream_b64(text)

            # Build a small pre-buffer so Twilio doesn't underrun.
            prebuf: list[str] = []
            async for b64 in gen:
                # Check cancellation during prebuffer building
                if sess.meta.get("cancel_speech"):
                    await tts.cancel_active()
                    await send_twilio_mark(ws, "bot_cancelled", stream_sid)
                    return 0

                prebuf.append(b64)
                if len(prebuf) >= preroll:
                    break

            # If TTS yielded nothing OR we were cancelled, bail.
            if not prebuf:
                await send_twilio_mark(ws, "bot_done", stream_sid)
                logger.info("TTS frames sent: %d", sent)
                return sent

            base = time.perf_counter()
            idx = 0

            # Send preroll at exact 20 ms intervals with cancellation checks
            for b64 in prebuf:
                if sess.meta.get("cancel_speech"):
                    await tts.cancel_active()
                    await send_twilio_mark(ws, "bot_cancelled", stream_sid)
                    logger.info(
                        "TTS cancelled during preroll at frame %d", idx
                    )
                    return sent

                target = base + idx * frame_dur
                delay = target - time.perf_counter()
                if delay > 0:
                    try:
                        await asyncio.sleep(delay)
                    except asyncio.CancelledError:
                        sess.meta["cancel_speech"] = True
                        await tts.cancel_active()
                        await send_twilio_mark(ws, "bot_cancelled", stream_sid)
                        return sent

                await send_twilio_media(ws, b64, stream_sid)
                sent += 1
                idx += 1

            # Continue consuming the stream with enhanced cancellation checks
            async for b64 in gen:
                if sess.meta.get("cancel_speech"):
                    await tts.cancel_active()
                    await send_twilio_mark(ws, "bot_cancelled", stream_sid)
                    logger.info("TTS cancelled at frame %d", idx)
                    return sent

                target = base + idx * frame_dur
                delay = target - time.perf_counter()
                if delay > 0:
                    try:
                        await asyncio.sleep(delay)
                    except asyncio.CancelledError:
                        sess.meta["cancel_speech"] = True
                        await tts.cancel_active()
                        await send_twilio_mark(ws, "bot_cancelled", stream_sid)
                        return sent

                await send_twilio_media(ws, b64, stream_sid)
                sent += 1
                idx += 1

    except Exception as exc:  # noqa: BLE001
        logger.error("TTS failed: %s", exc)
        try:
            await send_twilio_mark(ws, "bot_error", stream_sid)
        except Exception:
            pass
        return sent
    finally:
        # Remove the cancel hook when this utterance ends
        sess.meta.pop("tts_cancel_active", None)

    # Only send completion mark if we weren't cancelled
    if not sess.meta.get("cancel_speech"):
        await send_twilio_mark(ws, "bot_done", stream_sid)

    logger.info("TTS frames sent: %d", sent)
    return sent


async def _reply_once(
    ws: WebSocket,
    sess,
    history: list[ChatCompletionMessageParam],
) -> None:
    """
    Generate and play one reply with cancellation and echo guard.
    """
    if sess.meta.get("speaking", False):
        logger.debug("Already speaking, skipping reply")
        return

    now = time.monotonic()
    if now - float(sess.meta.get("last_reply_ts", 0.0)) < 0.1:
        return

    stream_sid = str(sess.meta.get("stream_sid", ""))
    text = await get_llm_reply_text(history, max_tokens=160)
    text = _sanitize(text)
    if not text:
        return

    logger.info("[CALL %s] Bot: %s", sess.session_id, text)
    sess.add_bot_text(text)

    try:
        sess.meta["speaking"] = True
        sess.meta["last_reply_ts"] = now     # used for energy barge age
        # Slightly longer guard to suppress immediate TTS echo on STT.
        sess.meta["tts_guard_until"] = now + 0.27
        frames_sent = await _play_text(ws, sess, stream_sid, text)
        if sess.meta.get("cancel_speech") and frames_sent > 0:
            logger.info(
                "[CALL %s] Reply interrupted after %d frames",
                sess.session_id, frames_sent
            )
    finally:
        sess.meta["speaking"] = False


async def _cancel_tts_if_any(sess) -> None:
    """Call ElevenLabs cancel hook if present (sync or async)."""
    cb = sess.meta.get("tts_cancel_active")
    if not cb or not callable(cb):
        return
    try:
        res = cb()
        if inspect.isawaitable(res):
            await res
    except Exception as exc:
        logger.debug("TTS cancel error (non-critical): %s", exc)


async def _execute_barge_in(ws: WebSocket, sess) -> None:
    """
    Cancel any ongoing TTS, clear Twilio buffer, and reset flags so the
    next user speech promotes and replies normally.
    """
    now = time.monotonic()

    # Debounce rapid repeated barge-ins
    if now - float(sess.meta.get("last_barge_ts", 0.0)) < 0.15:
        return

    logger.info("[CALL %s] Executing barge-in", sess.session_id)

    # 1) Signal cancellation for any ongoing TTS send loop
    sess.meta["cancel_speech"] = True

    # 2) Abort the ElevenLabs HTTP stream if active
    await _cancel_tts_if_any(sess)

    # 3) Clear Twilio's jitter buffer to stop pending audio
    stream_sid = str(sess.meta.get("stream_sid", ""))
    if stream_sid:
        await send_twilio_clear(ws, stream_sid)
        await send_twilio_mark(ws, "barge", stream_sid)

    # 4) Hard reset local output + hearing state
    sess.meta["speaking"] = False
    sess.meta["last_reply_ts"] = 0.0
    sess.meta["hearing_until"] = 0.0
    sess.meta["speech_detected"] = False
    sess.meta["barge_cleared"] = True
    sess.meta["last_barge_ts"] = now
    sess.meta["tts_guard_until"] = 0.0
    # NEW: clear energy barge accumulation
    sess.meta["barge_hits"] = 0

    # 5) Optional: stop any local playback task
    if hasattr(sess, "cancel_playback_if_any"):
        try:
            sess.cancel_playback_if_any()
        except Exception:
            pass


def _energy_tick(sess, b64_payload: str, now: float) -> None:
    """
    Enhanced energy-based hearing window with more sensitive detection.
    """
    # More sensitive settings for better interruption
    RMS_SPEECH = 800        # Lowered from 1000
    HITS_NEEDED = 2         # Keep at 2 for balance
    RMS_THROTTLE_S = 0.03   # Faster sampling: ~33/s

    if not b64_payload:
        return

    last = float(sess.meta.get("rms_last_ts", 0.0))
    if now - last < RMS_THROTTLE_S:
        return

    sess.meta["rms_last_ts"] = now
    level = mulaw_b64_rms(b64_payload)

    hits = int(sess.meta.get("energy_hits", 0))
    if level >= RMS_SPEECH:
        hits += 1
        sess.meta["energy_hits"] = hits
        if hits >= HITS_NEEDED:
            # Open hearing window
            # and trigger immediate interruption if speaking
            sess.meta["hearing_until"] = now + _HEARING_WINDOW_S
            sess.meta["speech_detected"] = True  # New flag for coordination
            sess.meta["energy_hits"] = 0
    else:
        # Reset hits but don't clear speech_detected immediately
        sess.meta["energy_hits"] = 0


async def _reopen_stt(stt_ctx: Optional[DeepgramSTT]) -> DeepgramSTT:
    """
    Close any existing Deepgram WS and open a fresh one. Used by the
    media sender path when the STT socket is closed mid-call.
    """
    try:
        if stt_ctx:
            await stt_ctx.__aexit__(None, None, None)
    except Exception:
        # Best-effort shutdown; continue with a fresh socket.
        pass

    new_ctx = await DeepgramSTT().__aenter__()
    logger.info("Deepgram reconnected (sender path).")
    return new_ctx


async def _swap_stt_ctx(sess) -> DeepgramSTT:
    """
    Atomically replace the shared Deepgram STT websocket.
    Only the media-sender path should call this.
    """
    lock = sess.meta.get("stt_lock")
    if lock is None:
        lock = asyncio.Lock()
        sess.meta["stt_lock"] = lock

    async with lock:
        old = sess.meta.get("stt_ctx")
        try:
            if old:
                await old.__aexit__(None, None, None)
        except Exception:
            pass

        new_ctx = await DeepgramSTT().__aenter__()
        gen = int(sess.meta.get("stt_gen", 0)) + 1
        sess.meta["stt_ctx"] = new_ctx
        sess.meta["stt_gen"] = gen
        logger.info("Deepgram reconnected (gen %s).", gen)
        return new_ctx


@router.websocket("/voice")
async def voice_ws(websocket: WebSocket) -> None:
    """
    Twilio Media Stream websocket with enhanced interruption handling.
    """
    await websocket.accept()
    sess = None
    stt_ctx: Optional[DeepgramSTT] = None

    try:
        while True:
            ev = await recv_twilio(websocket)

            if ev.event == "start":
                call_sid = ev.call_sid or ev.stream_sid
                stream_sid = ev.stream_sid
                sess = await session_manager.get_or_create(f"call:{call_sid}")
                sess.meta.update(
                    {
                        "call_sid": call_sid,
                        "stream_sid": stream_sid,
                        "speaking": False,
                        "cancel_speech": False,
                        "last_barge_ts": 0.0,
                        "hearing_until": 0.0,
                        "speech_detected": False,
                        "barge_cleared": False,
                        "rms_last_ts": 0.0,
                        "last_partial_ts": 0.0,
                        "last_partial_words": 0,
                        "stt_lock": asyncio.Lock(),
                        "stt_ctx": None,
                        "stt_gen": 0,
                    }
                )
                logger.info("[CALL %s] start", call_sid)
                await send_twilio_mark(websocket, "bot_ready", stream_sid)

                try:
                    # Open shared STT once and store it
                    sess.meta["stt_ctx"] = await DeepgramSTT().__aenter__()
                    sess.meta["stt_gen"] = 1
                    # NEW: seed 'last result' and 'probe' timers
                    now = time.monotonic()
                    sess.meta["stt_last_result_ts"] = now
                    sess.meta["stt_probe_ts"] = 0.0
                except Exception as exc:
                    sess.meta["stt_ctx"] = None
                    logger.error("Deepgram connect failed: %s", exc)

                # Optional greeting ...
                await asyncio.sleep(0.08)
                if not sess.meta.get("greeted"):
                    greet = (
                        "Hello! I'm your assistant. How can I help you today?"
                    )
                    logger.info("[CALL %s] Bot: %s", call_sid, greet)
                    try:
                        sess.meta["speaking"] = True
                        await _play_text(websocket, sess, stream_sid, greet)
                        sess.add_bot_text(greet)
                        sess.meta["greeted"] = True
                    finally:
                        sess.meta["speaking"] = False

                # Start the consumer WITHOUT passing a private stt_ctx
                asyncio.create_task(_consume_stt_and_reply(websocket, sess))

            elif ev.event == "media":
                # Forward Twilio audio to the shared STT socket.
                stt_ctx = sess.meta.get("stt_ctx") if sess else None
                if stt_ctx and ev.payload_b64:
                    try:
                        await stt_ctx.send_audio_base64(ev.payload_b64)
                    except (ConnectionClosedError, ConnectionClosed) as exc:
                        logger.warning(
                            "STT WS closed while sending (%s)."
                            " Reconnecting...", exc
                        )
                        stt_ctx = await _swap_stt_ctx(sess)
                        # Best-effort resend of the current frame (ok to drop).
                        try:
                            await stt_ctx.send_audio_base64(ev.payload_b64)
                        except Exception as resend_exc:
                            logger.debug(
                                "Resend after reconnect failed: %s", resend_exc
                            )

                if not sess:
                    continue

                # Maintain a hearing window from energy,
                # but DO NOT promote here.
                now = time.monotonic()
                rms = mulaw_b64_rms(ev.payload_b64) if ev.payload_b64 else 0.0
                if rms > _RMS_SPEECH:
                    sess.meta["rms_last_ts"] = now
                    if (not sess.meta.get("speech_detected", False) and
                            now >= sess.meta.get("hearing_until", 0.0)):
                        sess.meta["hearing_until"] = now + _HEARING_WINDOW_S
                        sess.meta["speech_detected"] = True
                else:
                    # Reset energy hit counter; keep speech_detected untouched.
                    sess.meta["energy_hits"] = 0

                # NEW: speaking-only energy barge.
                # If the bot is currently speaking and we detect sustained user
                # energy (no transcript yet), cancel TTS immediately. We guard
                # against early echo via 'tts_guard_until' and a 350 ms minimum
                # age since TTS started (tracked via last_reply_ts).
                if sess.meta.get("speaking", False):
                    guard = float(sess.meta.get("tts_guard_until", 0.0))
                    old = float(sess.meta.get("last_reply_ts", 0.0))
                    if now >= guard and (now - old) >= _ENERGY_BARGE_MIN_AGE_S:
                        hits = int(sess.meta.get("barge_hits", 0))
                        if rms > _RMS_SPEECH:
                            hits += 1
                        else:
                            # Decay to avoid latching on brief spikes
                            hits = max(0, hits - 1)
                        sess.meta["barge_hits"] = hits

                        if hits >= _ENERGY_BARGE_HITS:
                            # Reset counter before we actually barge.
                            sess.meta["barge_hits"] = 0
                            await _execute_barge_in(websocket, sess)

                # Stall watchdog —
                # reconnect if results go silent while audio flows.
                last_res = float(sess.meta.get("stt_last_result_ts", 0.0))
                last_probe = float(sess.meta.get("stt_probe_ts", 0.0))
                if (now - last_res) > 6.0 and (now - last_probe) > 10.0:
                    logger.warning(
                        "No STT results for %.1fs; probing reconnect",
                        now - last_res
                    )
                    await _swap_stt_ctx(sess)
                    sess.meta["stt_probe_ts"] = now

            elif ev.event == "stop":
                if sess:
                    logger.info("[CALL %s] stop", sess.session_id)
                break

            pass

    except WebSocketDisconnect:
        logger.info("Twilio WS disconnect.")
    except Exception as exc:  # noqa: BLE001
        logger.exception("WS error: %s", exc)
    finally:
        try:
            # Close the shared ctx (might differ from local variable)
            ctx = sess.meta.get("stt_ctx") if sess else None
            if ctx:
                await ctx.__aexit__(None, None, None)
        except Exception:
            pass
        if sess:
            await session_manager.drop(sess.session_id)


async def _consume_stt_and_reply(
    twilio_ws: WebSocket,
    sess,
) -> None:
    """
    Consume STT events from the shared ctx in sess.meta.
    Reconnects are handled ONLY by the media sender to avoid thrash.
    Adds a tiny TTS 'echo guard' to reduce self-talk right after TTS.
    """
    PARTIAL_MIN_PAUSE_S = 0.28
    DEDUPE_WINDOW_S = 2.5

    def _is_dup(txt: str) -> bool:
        last_txt = sess.meta.get("last_user_txt", "")
        last_ts = float(sess.meta.get("last_user_ts", 0.0))
        if not last_txt:
            return False
        same = txt.strip().lower() == last_txt.strip().lower()
        recent = (time.monotonic() - last_ts) < DEDUPE_WINDOW_S
        return same and recent

    seen_gen = -1

    while True:
        try:
            # Follow current shared ctx/generation.
            gen = int(sess.meta.get("stt_gen", 0))
            ctx = sess.meta.get("stt_ctx")
            if ctx is None:
                await asyncio.sleep(0.1)
                continue
            seen_gen = gen

            async for ev in ctx.stream_transcripts():
                now = time.monotonic()

                # If sender swapped ctx, switch on next loop.
                cur_gen = int(sess.meta.get("stt_gen", 0))
                if cur_gen != seen_gen:
                    break

                # Small guard to avoid immediate self-echo after TTS start
                guard = float(sess.meta.get("tts_guard_until", 0.0))
                if now < guard:
                    continue

                # NEW: record that STT is alive
                if ev.type in {"speech_started", "partial", "final"}:
                    sess.meta["stt_last_result_ts"] = now

                if ev.type == "speech_started":
                    sess.meta["cancel_speech"] = False
                    sess.meta["hearing_until"] = now + _HEARING_WINDOW_S
                    sess.meta["speech_detected"] = True
                    if sess.meta.get("speaking", False):
                        await _execute_barge_in(twilio_ws, sess)
                    continue

                if ev.type == "partial":
                    text = (ev.text or "").strip()
                    if not text:
                        continue

                    sess.meta["hearing_until"] = now + _HEARING_WINDOW_S
                    sess.meta["speech_detected"] = True

                    if sess.meta.get("speaking", False):
                        await _execute_barge_in(twilio_ws, sess)
                        continue

                    await asyncio.sleep(PARTIAL_MIN_PAUSE_S)
                    if sess.meta.get("speaking", False):
                        continue

                    last_bot = (
                        sess.bot_transcript[-1] if sess.bot_transcript else ""
                    )
                    if (_looks_like_echo(last_bot, text) or
                            not _is_contentful_query(text) or
                            _is_dup(text)):
                        continue

                    logger.info(
                        "[CALL %s] User* (promoted): %s",
                        sess.session_id, text
                    )
                    sess.add_user_text(text)
                    sess.meta["last_user_txt"] = text
                    sess.meta["last_user_ts"] = time.monotonic()

                    # Clear hearing flags before responding.
                    sess.meta["hearing_until"] = 0.0
                    sess.meta["speech_detected"] = False
                    sess.meta["barge_cleared"] = False

                    history: list[ChatCompletionMessageParam] = [
                        system_msg(_SYS)
                    ]
                    for u in sess.user_transcript[-4:]:
                        history.append(user_msg(u))
                    for b in sess.bot_transcript[-4:]:
                        history.append(assistant_msg(b))

                    try:
                        await _reply_once(twilio_ws, sess, history)
                    except asyncio.CancelledError:
                        logger.info(
                            "[CALL %s] reply cancelled", sess.session_id
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.error("Reply error: %s", exc)
                    continue

                if ev.type != "final":
                    continue

                txt = (ev.text or "").strip()
                if not txt:
                    continue
                if sess.meta.get("speaking", False):
                    continue

                last_bot = (
                    sess.bot_transcript[-1] if sess.bot_transcript else ""
                )
                if _looks_like_echo(last_bot, txt) or _is_dup(txt):
                    continue

                # Always store last user text
                sess.add_user_text(txt)
                sess.meta["last_user_txt"] = txt
                sess.meta["last_user_ts"] = time.monotonic()

                # Clear hearing flags for the next turn.
                sess.meta["hearing_until"] = 0.0
                sess.meta["speech_detected"] = False
                sess.meta["barge_cleared"] = False

                if _is_goodbye(txt):
                    try:
                        call_sid = str(sess.meta.get("call_sid", ""))
                        if call_sid:
                            hangup_call(call_sid)
                        else:
                            logger.warning("Missing call_sid for hangup.")
                    except Exception as exc:  # noqa: BLE001
                        logger.error("Hangup failed: %s", exc)
                    return

                # NEW: if not contentful, still reply with a clarifier
                if not _is_contentful_query(txt):
                    history = [system_msg(_SYS)]
                    for u in sess.user_transcript[-4:]:
                        history.append(user_msg(u))
                    for b in sess.bot_transcript[-4:]:
                        history.append(assistant_msg(b))
                    try:
                        await _reply_once(twilio_ws, sess, history)
                    except asyncio.CancelledError:
                        logger.info(
                            "[CALL %s] reply cancelled", sess.session_id
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.error("Reply error: %s", exc)
                    continue

                logger.info("[CALL %s] User: %s", sess.session_id, txt)

                history = [system_msg(_SYS)]
                for u in sess.user_transcript[-4:]:
                    history.append(user_msg(u))
                for b in sess.bot_transcript[-4:]:
                    history.append(assistant_msg(b))

                try:
                    await _reply_once(twilio_ws, sess, history)
                except asyncio.CancelledError:
                    logger.info(
                        "[CALL %s] reply cancelled", sess.session_id
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.error("Reply error: %s", exc)

            # Stream ended (likely due to reconnect). Follow new ctx.
            await asyncio.sleep(0.05)

        except Exception as exc:  # noqa: BLE001
            logger.error("STT loop error: %s", exc)
            await asyncio.sleep(0.1)
            continue
