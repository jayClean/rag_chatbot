import threading


class SessionStore:
    def __init__(self):
        self._lock = threading.Lock()
        self._sessions: dict[str, list[dict]] = {}

    def get_history(self, session_id: str) -> list[dict]:
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def save_history(self, session_id: str, history: list[dict]) -> None:
        with self._lock:
            self._sessions[session_id] = list(history)


sessions = SessionStore()
