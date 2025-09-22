# services/session_manager.py
import asyncio
import time
from typing import Any, Dict, Optional


class ConversationSession:
    """
    Holds per-call state: transcripts, meta flags, and the current
    playback task (so we can cancel on barge-in).
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.created_at = time.time()
        self.user_transcript: list[str] = []
        self.bot_transcript: list[str] = []
        self.meta: Dict[str, Any] = {}
        self._active_playback: Optional[asyncio.Task] = None

    def add_user_text(self, text: str) -> None:
        self.user_transcript.append(text)

    def add_bot_text(self, text: str) -> None:
        self.bot_transcript.append(text)

    def set_playback_task(self, task: Optional[asyncio.Task]) -> None:
        self._active_playback = task

    def cancel_playback_if_any(self) -> None:
        if self._active_playback and not self._active_playback.done():
            self._active_playback.cancel()
            self._active_playback = None


class SessionManager:
    def __init__(self) -> None:
        self._sessions: Dict[str, ConversationSession] = {}
        self._lock = asyncio.Lock()

    async def get_or_create(self, session_id: str) -> ConversationSession:
        async with self._lock:
            sess = self._sessions.get(session_id)
            if not sess:
                sess = ConversationSession(session_id=session_id)
                self._sessions[session_id] = sess
            return sess

    async def drop(self, session_id: str) -> None:
        async with self._lock:
            self._sessions.pop(session_id, None)


session_manager = SessionManager()
