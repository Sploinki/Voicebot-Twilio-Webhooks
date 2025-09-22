# routes/initiate_call.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from twilio.base.exceptions import TwilioException
from urllib.parse import urlparse, urlunparse

from config.settings import settings
from services.twilio_service import create_call_and_stream

router = APIRouter()


class CallRequest(BaseModel):
    phone_number: str = Field(..., min_length=8, max_length=20)


def _to_wss(base_https: str) -> str:
    """
    Convert https://host[:port][/path] --> wss://host[:port]/ws/voice.
    Ignores any existing path and ensures a single leading slash.
    """
    p = urlparse(base_https.strip())
    if p.scheme not in ("http", "https"):
        raise HTTPException(status_code=500, detail="Bad PUBLIC_BASE_URL")
    scheme = "wss" if p.scheme == "https" else "ws"
    netloc = p.netloc
    path = "/ws/voice"
    return urlunparse((scheme, netloc, path, "", "", ""))


@router.post("/initiate-call")
def initiate_call(req: CallRequest) -> dict:
    """
    Creates an outbound call and attaches a Twilio Media Stream to our
    websocket /ws/voice. Input must be an E.164 number.
    """
    number = req.phone_number.strip()
    if not number.startswith("+"):
        raise HTTPException(
            status_code=400,
            detail="phone_number must be E.164 (e.g., +15551234567)",
        )

    ws_url = _to_wss(settings.public_base_url)

    try:
        call_sid = create_call_and_stream(number, ws_url)
    except TwilioException as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"status": "initiated", "call_sid": call_sid, "ws_url": ws_url}
