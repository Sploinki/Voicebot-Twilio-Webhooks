# ws/stt_proxy.py
from __future__ import annotations

import base64
import json
import logging
import time
from typing import AsyncGenerator, Optional

import websockets
from websockets.exceptions import InvalidStatusCode
from websockets.legacy.client import WebSocketClientProtocol

from config.settings import settings

logger = logging.getLogger(__name__)

# Twilio Media Streams = μ-law (PCMU) 8 kHz mono
DG_WS = (
    "wss://api.deepgram.com/v1/listen"
    "?model=general"
    "&encoding=mulaw"
    "&sample_rate=8000"
    "&interim_results=true"
    "&vad_events=true"
    "&endpointing=100"   # was 200
)


class STTEvent:
    """Normalized STT event."""

    def __init__(self, type_: str, text: str) -> None:
        self.type = type_
        self.text = text


class DeepgramSTT:
    """Realtime Deepgram STT session."""

    def __init__(self) -> None:
        self._ws: Optional[WebSocketClientProtocol] = None
        self._last_fwd_log = 0.0
        self._bytes_sent = 0

    async def __aenter__(self) -> "DeepgramSTT":
        if not settings.deepgram_api_key:
            raise RuntimeError("Missing DEEPGRAM_API_KEY")

        headers = {"Authorization": f"Token {settings.deepgram_api_key}"}
        try:
            self._ws = await websockets.connect(
                DG_WS,
                extra_headers=headers,
                compression=None,
                max_size=2**23,
            )
            logger.info("Deepgram connected (header auth).")
        except InvalidStatusCode as err:
            logger.error("Deepgram WS 400. %s", err)
            raise

        start_cfg = {
            "type": "start",
            "encoding": "mulaw",
            "sample_rate": 8000,
            "channels": 1,
            "interim_results": True,
            "vad_events": True,
            "endpointing": 100,   # ← match the URL to avoid extra lag
            "punctuate": True,
            "smart_format": True,
        }
        await self._ws.send(json.dumps(start_cfg))
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._ws and not self._ws.closed:
            try:
                await self._ws.send(json.dumps({"type": "stop"}))
            except Exception:
                pass
            await self._ws.close()
        self._ws = None

    async def send_audio_base64(self, b64_payload: str) -> None:
        """Send Twilio base64 μ-law audio to Deepgram as raw bytes."""
        if not self._ws:
            return
        try:
            data = base64.b64decode(b64_payload)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Bad base64 from Twilio: %s", exc)
            return
        await self._ws.send(data)
        self._bytes_sent += len(data)
        now = time.monotonic()
        if now - self._last_fwd_log > 5.0:
            kb = self._bytes_sent / 1024.0
            logger.info("Deepgram audio forwarded: %.1f KiB", kb)
            self._last_fwd_log = now

    async def stream_transcripts(self) -> AsyncGenerator[STTEvent, None]:
        """Yield normalized STT events from Deepgram."""
        if not self._ws:
            return

        async for msg in self._ws:
            if isinstance(msg, str):
                try:
                    data = json.loads(msg)
                except Exception:
                    continue

                t = data.get("type")

                # Normalize VAD start to 'speech_started'
                if t in ("VadStart", "SpeechStarted"):
                    yield STTEvent("speech_started", "")
                    continue

                if t != "Results":
                    continue

                chan = (data.get("channel") or {})
                alts = chan.get("alternatives") or []
                if not alts:
                    continue

                transcript = (alts[0].get("transcript") or "").strip()
                if not transcript:
                    continue

                is_final = bool(data.get("is_final"))
                if is_final:
                    yield STTEvent("final", transcript)
                else:
                    yield STTEvent("partial", transcript)
