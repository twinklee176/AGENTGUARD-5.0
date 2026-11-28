"""Authentication, authorization, replay protection, and rate limiting utilities."""

from collections import defaultdict, deque
from datetime import datetime, timezone
import hashlib
import hmac
import threading
from typing import Deque, Dict, Optional, Tuple

from sqlalchemy.orm import Session

from app.config import runtime_policy, settings
from app.models.db_models import Agent, AgentCredential, Command


def hash_api_key(raw_key: str) -> str:
    return hmac.new(
        settings.AGENT_KEY_PEPPER.encode("utf-8"),
        raw_key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_api_key(raw_key: str, stored_hash: str) -> bool:
    candidate = hash_api_key(raw_key)
    return hmac.compare_digest(candidate, stored_hash)


def verify_operator_token(token: str) -> bool:
    return hmac.compare_digest(token.strip(), settings.OPERATOR_TOKEN)


def authenticate_agent(db: Session, agent_id: str, api_key: str) -> Tuple[bool, Optional[Agent], str]:
    agent = db.query(Agent).filter(Agent.agent_id == agent_id).first()
    if not agent:
        return False, None, f"Unknown agent identity '{agent_id}'."

    if agent.status == "SUSPENDED":
        return False, agent, f"Agent '{agent_id}' is suspended due to security policy."

    creds = (
        db.query(AgentCredential)
        .filter(AgentCredential.agent_id == agent_id, AgentCredential.is_active == True)  # noqa: E712
        .all()
    )
    if not creds:
        return False, agent, f"No active credentials registered for '{agent_id}'."

    for cred in creds:
        if verify_api_key(api_key, cred.key_hash):
            cred.last_used_at = datetime.now(timezone.utc)
            db.flush()
            return True, agent, "Agent API key verified server-side."

    return False, agent, "Invalid API key credential for agent."


class SlidingWindowRateLimiter:
    def __init__(self):
        self._history: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_record(self, agent_id: str, record: bool = True) -> Tuple[bool, int]:
        now = datetime.now(timezone.utc).timestamp()
        window = runtime_policy.rate_limit_window_seconds
        max_cmds = runtime_policy.rate_limit_max_commands

        with self._lock:
            q = self._history[agent_id]
            while q and (now - q[0]) > window:
                q.popleft()
            if record:
                q.append(now)
            count = len(q)
            return count <= max_cmds, count

    def reset(self):
        with self._lock:
            self._history.clear()


class ReplayProtector:
    def __init__(self):
        self._seen_nonces: set[str] = set()
        self._lock = threading.Lock()

    def validate(
        self,
        db: Session,
        agent_id: str,
        nonce: Optional[str],
        client_timestamp: Optional[datetime],
    ) -> Tuple[bool, str]:
        if nonce:
            scoped_nonce = f"{agent_id}:{nonce}"
            with self._lock:
                if scoped_nonce in self._seen_nonces:
                    return False, f"Replay detected: nonce '{nonce}' was already used."
            existing = (
                db.query(Command)
                .filter(Command.agent_id == agent_id, Command.nonce == nonce)
                .first()
            )
            if existing:
                return False, f"Replay detected: nonce '{nonce}' exists in command history."

        if client_timestamp is not None:
            ts = client_timestamp
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age_seconds = (datetime.now(timezone.utc) - ts).total_seconds()
            if age_seconds > runtime_policy.replay_window_seconds:
                return (
                    False,
                    f"Stale command timestamp ({int(age_seconds)}s old > {runtime_policy.replay_window_seconds}s replay window).",
                )
            if age_seconds < -60:
                return False, "Command timestamp is too far in the future."

        if nonce:
            with self._lock:
                self._seen_nonces.add(f"{agent_id}:{nonce}")
        return True, "Nonce and timestamp freshness verified."

    def reset(self):
        with self._lock:
            self._seen_nonces.clear()


rate_limiter = SlidingWindowRateLimiter()
replay_protector = ReplayProtector()
