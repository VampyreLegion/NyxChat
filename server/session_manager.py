###############################################################################
#  Global session manager
###############################################################################

import asyncio
import uuid
from typing import Dict, Optional
from utils.logger import logger
from utils.safety import validate_safe_id
from avatars.base_avatar import BaseAvatar


class MaxSessionError(Exception):
    """Raised when the session limit is reached"""
    pass

def _rand_session_id() -> str:
    """Generate a UUID session ID"""
    return str(uuid.uuid4())

class SessionManager:
    """
    Global avatar session manager.
    
    Owns avatar_sessions lifecycle and keeps the service usable outside WebRTC too.
    """
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "initialized"):
            self.sessions: Dict[str, BaseAvatar] = {}
            self.build_session_fn = None
            self.max_session = 1   # default, override via set_max_session()
            self.initialized = True

    def set_max_session(self, n: int):
        """Set the max concurrent sessions"""
        self.max_session = max(1, n)

    def init_builder(self, build_session_fn):
        """Configure the factory that builds avatar_session instances"""
        self.build_session_fn = build_session_fn
        
    def get_session(self, sessionid: str) -> Optional[BaseAvatar]:
        """Get a live session"""
        return self.sessions.get(sessionid)

    def has_session(self, sessionid: str) -> bool:
        """Check whether a session exists"""
        return sessionid in self.sessions and self.sessions[sessionid] is not None
        
    async def create_session(self, params: dict, sessionid: str = None) -> str:
        """
        Create a new session in an async context
        If sessionid is None, one is generated.
        """
        if self.build_session_fn is None:
            raise Exception("SessionManager builder not initialized")
            
        if sessionid is None:
            sessionid = _rand_session_id()
        else:
            validate_safe_id(sessionid, "sessionid")

        if sessionid in self.sessions:
            raise ValueError(f"sessionid already exists: {sessionid}")

        # Count in-flight reservations (None) as well — prevents concurrent overbooking.
        active_count = len(self.sessions)
        if active_count >= self.max_session:
            raise MaxSessionError(
                f"Maximum session limit reached ({active_count}/{self.max_session})"
            )

        logger.info('Creating sessionid=%s, current session num=%d', sessionid, active_count)
        # Reserve slot before awaiting executor build.
        self.sessions[sessionid] = None

        try:  # build in executor (model loads are slow); release reservation on failure
            avatar_session = await asyncio.get_event_loop().run_in_executor(
                None, self.build_session_fn, sessionid, params
            )
        except Exception:
            self.sessions.pop(sessionid, None)
            raise
        self.sessions[sessionid] = avatar_session
        return sessionid
        
    def add_session(self, sessionid: str, avatar_session: BaseAvatar):
        """Add a static or externally managed session synchronously (for non-server entry points)"""
        self.sessions[sessionid] = avatar_session
        
    def remove_session(self, sessionid: str):
        """Destroy session resources: set quit_event; cascades to render/inference/compose/TTS threads"""
        if sessionid in self.sessions:
            logger.info(f"Removing session {sessionid}")
            avatar_session = self.sessions.pop(sessionid, None)
            try:
                if avatar_session is not None:
                    if hasattr(avatar_session, 'close_eyes') or hasattr(avatar_session, 'close_vision'):
                        import threading

                        def _close_senses(s=avatar_session):
                            for name in ('close_eyes', 'close_vision'):
                                fn = getattr(s, name, None)
                                if fn is not None:
                                    try:
                                        fn()
                                    except Exception:
                                        logger.debug(f"{name} failed", exc_info=True)
                        threading.Thread(target=_close_senses, daemon=True).start()
                    if getattr(avatar_session, 'quit_event', None) is not None:
                        avatar_session.flush_talk()
                        avatar_session.quit_event.set()
            except Exception:
                logger.exception(f"session {sessionid} cleanup error")

# raise the singleton
session_manager = SessionManager()
