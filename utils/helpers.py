# helpers.py
import base64
import audioop


def pcmu_bytes_to_b64(data: bytes) -> str:
    """Encode μ-law bytes to base64 string."""
    return base64.b64encode(data).decode("utf-8")


def b64_to_pcmu_bytes(b64_data: str) -> bytes:
    """Decode base64 string to μ-law bytes."""
    return base64.b64decode(b64_data)


def mulaw_b64_rms(b64_data: str) -> int:
    """
    Compute a fast RMS level from a μ-law base64 frame.
    Converts to 16-bit PCM and returns audioop.rms (0..~32767).
    """
    try:
        ulaw = base64.b64decode(b64_data)
        pcm16 = audioop.ulaw2lin(ulaw, 2)  # 16-bit PCM
        return audioop.rms(pcm16, 2)
    except Exception:
        return 0
