# ws/gateway.py
import json
from typing import Any, Dict
from fastapi import WebSocket


class TwilioEvent:
    """
    Minimal Twilio Media Streams event normalizer.
    """

    def __init__(self, raw: Dict[str, Any]) -> None:
        self.raw = raw
        self.event = raw.get("event", "")
        self.media = raw.get("media") or {}
        self.start = raw.get("start") or {}
        self.stop = raw.get("stop") or {}
        self.mark = raw.get("mark") or {}

    @property
    def stream_sid(self) -> str:
        sid = self.start.get("streamSid") or self.raw.get("streamSid")
        return sid or ""

    @property
    def call_sid(self) -> str:
        sid = self.start.get("callSid") or self.stream_sid
        return sid or ""

    @property
    def payload_b64(self) -> str:
        if self.event == "media":
            return self.media.get("payload") or ""
        return ""


async def recv_twilio(ws: WebSocket) -> TwilioEvent:
    data = await ws.receive_text()
    return TwilioEvent(json.loads(data))


async def send_twilio_media(
    ws: WebSocket,
    b64_audio: str,
    stream_sid: str,
) -> None:
    """
    Send μ-law base64 audio back to Twilio for playback.
    """
    await ws.send_text(
        json.dumps(
            {
                "event": "media",
                "streamSid": stream_sid,
                "media": {"payload": b64_audio},
            }
        )
    )


async def send_twilio_mark(
    ws: WebSocket, name: str, stream_sid: str = ""
) -> None:
    """
    Marks help for debugging/timing in Twilio logs.
    """
    msg: Dict[str, Any] = {"event": "mark", "name": name}
    if stream_sid:
        msg["streamSid"] = stream_sid
    await ws.send_text(json.dumps(msg))


async def send_twilio_clear(ws: WebSocket, stream_sid: str) -> None:
    """
    Clear any queued outbound audio at Twilio when barge-in occurs.
    """
    await ws.send_text(
        json.dumps({"event": "clear", "streamSid": stream_sid})
    )
