# services/twilio_service.py
from twilio.rest import Client
from twilio.base.exceptions import TwilioException
from config.settings import settings


def _require(v: str, name: str) -> str:
    if not v:
        raise TwilioException(f"Missing required setting: {name}")
    return v


def _client() -> Client:
    sid = _require(settings.twilio_account_sid, "TWILIO_ACCOUNT_SID")
    token = _require(settings.twilio_auth_token, "TWILIO_AUTH_TOKEN")
    return Client(sid, token)


def create_call_and_stream(to_number: str, ws_url: str) -> str:
    """
    Outbound call with inline TwiML that connects the media stream to
    ws_url.
    """
    client = _client()
    from_number = _require(settings.twilio_from_number, "TWILIO_FROM_NUMBER")

    twiml = (
        "<Response>"
        "<Connect>"
        f'<Stream url="{ws_url}" />'
        "</Connect>"
        "</Response>"
    )
    call = client.calls.create(to=to_number, from_=from_number, twiml=twiml)
    return call.sid or ""


def hangup_call(call_sid: str) -> None:
    """
    Ends the call via REST. This is the reliable way to hang up.
    """
    if not call_sid:
        raise TwilioException("hangup_call: empty call_sid")
    client = _client()
    client.calls(call_sid).update(status="completed")
