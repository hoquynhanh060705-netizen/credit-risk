"""Demo login and in-memory sessions for the 3-role workflow (SPEC-UI-POLISH-AUTH-GRAPH-V1.1, WS-AUTH).

Passwords are kept only as PBKDF2-SHA256 hashes and compared in constant time; neither ever leaves the server.
shortcut: sessions live in process memory (lost on uvicorn restart / --reload, single worker only); use a shared store before multi-worker deployment.
"""

import hashlib
import hmac
import os
import secrets
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

Role = Literal["maker", "checker", "risk_manager"]
SESSION_COOKIE = "cr_session"
PBKDF2_ITERATIONS = 100_000

# username -> (display name, role). Makers/checkers match the API rosters; risk_manager is read-only (2nd line of defence).
DEMO_STAFF: dict[str, tuple[str, Role]] = {
    "maker_01": ("Thẩm định viên 01", "maker"),
    "maker_02": ("Thẩm định viên 02", "maker"),
    "analyst_01": ("Chuyên viên phân tích 01", "maker"),
    "checker_a": ("Kiểm soát viên A", "checker"),
    "checker_b": ("Kiểm soát viên B", "checker"),
    "senior_checker_02": ("Kiểm soát viên cấp cao 02", "checker"),
    "risk_manager": ("Quản trị Rủi ro Mô hình", "risk_manager"),
}


@dataclass(frozen=True)
class DemoAccount:
    username: str
    display_name: str
    role: Role
    salt: bytes
    password_hash: bytes


@dataclass(frozen=True)
class SessionUser:
    username: str
    display_name: str
    role: Role
    expires_at: float


def hash_password(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)


def make_account(username: str, display_name: str, role: Role, password: str) -> DemoAccount:
    salt = os.urandom(16)
    return DemoAccount(username, display_name, role, salt, hash_password(password, salt))


@lru_cache(maxsize=4)
def default_demo_accounts(password: str) -> tuple[DemoAccount, ...]:
    """Hashed once per process and password (PBKDF2 is deliberately slow)."""
    return tuple(make_account(u, name, role, password) for u, (name, role) in DEMO_STAFF.items())


_DUMMY_SALT = b"\x00" * 16


def verify_login(accounts: dict[str, DemoAccount], username: str, password: str) -> DemoAccount | None:
    """Constant-time check; an unknown user still pays one PBKDF2 round so timing does not reveal valid usernames."""
    account = accounts.get(username.strip())
    candidate = hash_password(password, account.salt if account else _DUMMY_SALT)
    if account is not None and hmac.compare_digest(candidate, account.password_hash):
        return account
    return None


class SessionStore:
    """token -> SessionUser with a fixed TTL; thread-safe for the sync FastAPI thread pool."""

    def __init__(self, ttl_seconds: int) -> None:
        self.ttl_seconds = ttl_seconds
        self._sessions: dict[str, SessionUser] = {}
        self._lock = threading.Lock()

    def create(self, account: DemoAccount) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._sessions[token] = SessionUser(account.username, account.display_name, account.role, time.time() + self.ttl_seconds)
        return token

    def get(self, token: str) -> SessionUser | None:
        with self._lock:
            user = self._sessions.get(token)
            if user is not None and user.expires_at <= time.time():
                del self._sessions[token]
                return None
            return user

    def revoke(self, token: str) -> None:
        with self._lock:
            self._sessions.pop(token, None)


def presented_token(authorization: str | None, cookie: str | None) -> str | None:
    """`Authorization: Bearer <t>` wins over the `cr_session` cookie; None when neither is sent."""
    if authorization:
        scheme, _, value = authorization.partition(" ")
        if scheme.lower() == "bearer" and value.strip():
            return value.strip()
    return cookie or None
