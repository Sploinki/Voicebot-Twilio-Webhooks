# ws/tts_proxy.py
from __future__ import annotations

import base64
import logging
import re
import asyncio
from typing import AsyncGenerator, Optional

import httpx

from config.settings import settings

logger = logging.getLogger(__name__)

EL_API = "https://api.elevenlabs.io/v1"
# 20 ms @ 8 kHz μ-law (Twilio requires 160-byte frames)
_ULAW_FRAME = 160
# ElevenLabs default “Rachel” voice_id (free tier)
_DEFAULT_RACHEL_ID = "21m00Tcm4TlvDq8ikWAM"


def _looks_like_voice_id(value: str) -> bool:
    """Return True if value looks like an ElevenLabs voice_id."""
    return bool(re.fullmatch(r"[0-9a-f]{32}|[0-9a-f\\-]{36}", value, re.I))


def _normalize_voice_id(env_value: Optional[str]) -> str:
    """
    Map common names (e.g., 'Rachel') to a valid voice_id for free tier.
    If a real voice_id is provided, use it as-is.
    """
    if not env_value:
        return _DEFAULT_RACHEL_ID
    v = env_value.strip()
    if _looks_like_voice_id(v):
        return v
    if v.lower() == "rachel":
        return _DEFAULT_RACHEL_ID
    logger.warning("Unknown ELEVEN_VOICE_ID '%s'; using default voice.", v)
    return _DEFAULT_RACHEL_ID


def _clean_api_key(val: str | None) -> str:
    """Return a sanitized ElevenLabs API key (no 'Bearer ', trimmed)."""
    if not val:
        return ""
    key = val.strip()
    if key.lower().startswith("bearer "):
        key = key.split(" ", 1)[1].strip()
    return key


def _mask(s: str, left: int = 4, right: int = 4) -> str:
    """Mask a secret for logs: abcd...wxyz"""
    s = s or ""
    if len(s) <= left + right:
        return "*" * len(s)
    return f"{s[:left]}...{s[-right:]}"


class ElevenLabsTTS:
    """
    Stream TTS from ElevenLabs and yield base64 μ-law frames of 160 bytes.
    Supports explicit cancellation via cancel_active().
    """

    def __init__(self) -> None:
        self._voice_id: Optional[str] = None
        self._client: Optional[httpx.AsyncClient] = None
        self._active_resp: Optional[httpx.Response] = None

    async def __aenter__(self) -> "ElevenLabsTTS":
        key = _clean_api_key(settings.eleven_api_key)
        if not key:
            raise RuntimeError("Missing ELEVEN_API_KEY")
        self._api_key = key
        self._voice_id = _normalize_voice_id(settings.eleven_voice_id)
        self._client = httpx.AsyncClient(timeout=None)
        logger.debug("ElevenLabs key prefix: %s", _mask(self._api_key))
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.cancel_active()
        if self._client:
            await self._client.aclose()
        self._client = None
        self._voice_id = None

    async def cancel_active(self) -> None:
        """
        Immediately abort the current HTTP stream (if any).
        Called on barge-in to stop downloading more audio.
        """
        try:
            if self._active_resp and not self._active_resp.is_closed:
                await self._active_resp.aclose()
        except Exception:
            pass
        finally:
            self._active_resp = None

    async def _stream_once(
        self, voice_id: str, text: str
    ) -> AsyncGenerator[bytes, None]:
        """
        Stream raw μ-law bytes from ElevenLabs once.
        We keep a handle to the Response so cancel_active() can close it.
        """
        assert self._client, "client not initialized"
        url = (
            f"{EL_API}/text-to-speech/{voice_id}"
            "/stream?output_format=ulaw_8000"
        )
        headers = {
            "xi-api-key": self._api_key,                # raw key, no Bearer
            "Content-Type": "application/json",
            "Accept": "audio/mulaw;rate=8000",
        }
        body = {
            "text": text,
            # keep your model/voice_settings here if you have them
        }

        async with self._client.stream(
            "POST", url, headers=headers, json=body
        ) as resp:
            self._active_resp = resp

            if resp.status_code == 404:
                raise httpx.HTTPStatusError(
                    "voice not found", request=resp.request, response=resp
                )

            if resp.status_code == 401:
                # Read body for 'invalid_api_key' vs 'voice_not_found'
                try:
                    detail = (await resp.aread()).decode("utf-8", "ignore")
                except Exception:
                    detail = "<no body>"
                logger.warning(
                    "ElevenLabs 401: body=%s key_prefix=%s voice=%s",
                    detail, _mask(self._api_key), voice_id
                )
                resp.raise_for_status()

            resp.raise_for_status()

            async for chunk in resp.aiter_bytes():
                # If cancel_active() closed the stream, exit quickly.
                if self._active_resp is None or resp.is_closed:
                    break
                if chunk:
                    yield chunk

        # Context is closed; clear active handle.
        self._active_resp = None

    async def synthesize_stream_b64(
        self, text: str
    ) -> AsyncGenerator[str, None]:
        """
        Yield base64-encoded 160B μ-law frames (20 ms each) for Twilio.
        Retries once with default voice_id if 404 (bad voice) and once
        on 401 (free-tier hiccup). On second 401, LOG and RETURN (no raise)
        so the caller can continue the call gracefully.
        """
        assert self._voice_id, "voice not initialized"

        tried_default = False
        retried_401 = False
        voice_id = self._voice_id

        while True:
            try:
                buf = bytearray()
                async for chunk in self._stream_once(voice_id, text):
                    buf.extend(chunk)
                    while len(buf) >= _ULAW_FRAME:
                        frame = bytes(buf[:_ULAW_FRAME])
                        del buf[:_ULAW_FRAME]
                        yield base64.b64encode(frame).decode("utf-8")

                if buf:
                    pad = _ULAW_FRAME - len(buf)
                    buf.extend(b"\xff" * pad)
                    yield base64.b64encode(bytes(buf)).decode("utf-8")
                return

            except httpx.HTTPStatusError as err:
                status = err.response.status_code if err.response else None
                body = ""
                try:
                    body = err.response.text
                except Exception:
                    body = "<no body>"

                if status == 404 and not tried_default:
                    logger.warning(
                        "ElevenLabs 404 for voice '%s'; retrying with '%s'. "
                        "Body=%s",
                        voice_id, _DEFAULT_RACHEL_ID, body
                    )
                    voice_id = _DEFAULT_RACHEL_ID
                    tried_default = True
                    continue

                if status == 401 and not retried_401:
                    logger.warning(
                        "ElevenLabs 401; retrying once. Body=%s key_prefix=%s",
                        body, _mask(self._api_key)
                    )
                    await asyncio.sleep(0.3)
                    retried_401 = True
                    continue

                if status == 401 and retried_401:
                    logger.error(
                        "ElevenLabs 401 persisted; skipping TTS turn. Body=%s "
                        "key_prefix=%s",
                        body, _mask(self._api_key)
                    )
                    return

                raise
