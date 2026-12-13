"""
NANOMIMIC (formerly NEXORA v1.0.0) — Stage 8H-R3: Secure Owner Mode Authentication Module
Provides stateless, constant-time validation of owner credentials against
CUDA_ENGINE_OWNER_KEY with thread-safe sliding-window rate limiting on
failed authentication attempts (max 10 failures / 300s) and spoof-resistant
client IP resolution. Fail-safe closed if owner key is not configured.
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import math
import re
import secrets
import threading
import time
from collections import deque
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from fastapi import HTTPException, status
from starlette.requests import Request

from backend.config import get_settings


class AuthRateLimiter:
    """
    Thread-safe sliding-window rate limiter for failed authentication attempts.
    Tracks timestamps of failed attempts per client IP.
    Enforces maximum `max_failures` within `window_seconds`.
    Exceeding limit raises HTTP 429 Too Many Requests with Retry-After header.
    Guarantees atomic check-and-record under a single lock to eliminate TOCTOU races.

    Single-process architecture note: state is held in-memory per process; production
    deployments must run with a single worker (`--workers 1` / `WEB_CONCURRENCY=1`).
    """

    def __init__(self, max_failures: int = 10, window_seconds: float = 300.0):
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._failures: Dict[str, deque[float]] = {}

    def _purge_expired_locked(self, client_ip: str, now: float) -> Optional[deque[float]]:
        """Purge timestamps older than window_seconds for client_ip. Assumes self._lock is held."""
        history = self._failures.get(client_ip)
        if not history:
            return None

        cutoff = now - self.window_seconds
        while history and history[0] < cutoff:
            if isinstance(history, deque):
                history.popleft()
            else:
                history.pop(0)

        if not history:
            del self._failures[client_ip]
            return None

        return history

    def _raise_rate_limited(self, history: deque[float], now: float) -> None:
        """Helper to compute Retry-After and raise HTTP 429. Assumes self._lock is held."""
        retry_after = max(1, min(int(self.window_seconds), math.ceil(self.window_seconds - (now - history[0]))))
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many failed authentication attempts. Access locked for {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )

    def check_rate_limit(self, client_ip: str) -> None:
        """Raise HTTP 429 if client_ip has exceeded max_failures within window_seconds."""
        now = time.time()
        with self._lock:
            history = self._purge_expired_locked(client_ip, now)
            if history and len(history) >= self.max_failures:
                self._raise_rate_limited(history, now)

    def record_failure(self, client_ip: str) -> None:
        """Record a failed authentication attempt."""
        now = time.time()
        with self._lock:
            history = self._purge_expired_locked(client_ip, now)
            if history is None:
                history = deque()
                self._failures[client_ip] = history
            history.append(now)

    def check_and_record_failure(self, client_ip: str) -> None:
        """
        Atomically check whether client_ip has exceeded max_failures within window_seconds,
        and if not, record the failed authentication attempt under the same lock.
        Raises HTTP 429 Too Many Requests if the limit is reached/exceeded.
        """
        now = time.time()
        with self._lock:
            history = self._purge_expired_locked(client_ip, now)
            if history and len(history) >= self.max_failures:
                self._raise_rate_limited(history, now)
            if history is None:
                history = deque()
                self._failures[client_ip] = history
            history.append(now)

    def check_and_record_success(self, client_ip: str) -> None:
        """
        Atomically check whether client_ip is currently rate-limited before confirming success.
        If locked out, raises HTTP 429 Too Many Requests.
        Otherwise, clears any failure history for client_ip under the same lock.
        """
        now = time.time()
        with self._lock:
            history = self._purge_expired_locked(client_ip, now)
            if history and len(history) >= self.max_failures:
                self._raise_rate_limited(history, now)
            if client_ip in self._failures:
                del self._failures[client_ip]

    def process_attempt(self, client_ip: str, is_valid: bool) -> bool:
        """
        Atomically evaluate and record an authentication attempt under a single lock.
        If is_valid is False: records failure or raises 429 if limit already reached.
        If is_valid is True: clears failure history or raises 429 if already locked out.
        """
        if is_valid:
            self.check_and_record_success(client_ip)
            return True
        else:
            self.check_and_record_failure(client_ip)
            return False

    def record_success(self, client_ip: str) -> None:
        """Clear failure history upon successful owner authentication."""
        with self._lock:
            if client_ip in self._failures:
                del self._failures[client_ip]

    def reset(self) -> None:
        """Reset state across all client IPs (used for testing and lifecycle reloads)."""
        with self._lock:
            self._failures.clear()


AUTH_RATE_LIMITER = AuthRateLimiter(max_failures=10, window_seconds=300.0)


def get_trusted_client_ip(request: Request, settings: Optional[Any] = None) -> str:
    """
    Safely extract client IP, preventing spoofed forwarding headers from bypassing rate limiting.

    Rules:
    1. If direct connection (request.client.host) is not a trusted reverse proxy or loopback
       (per `is_trusted_proxy()` / `CUDA_ENGINE_TRUSTED_PROXIES`), return `request.client.host`
       directly and ignore all forwarding headers.
    2. If coming through a trusted proxy/tunnel:
       a. Only honor `CF-Connecting-IP` when `settings.trust_cf_connecting_ip`
          (`CUDA_ENGINE_TRUST_CF_HEADERS=1`) is explicitly enabled. Behind ngrok or other
          proxies that do not strip client-supplied `CF-Connecting-IP`, this stays disabled.
       b. Otherwise take the rightmost valid entry in `X-Forwarded-For` (since proxies append
          to the end, preventing client-injected prefixes from being accepted).
    3. Validate IP format using `ipaddress`; fallback to direct host if malformed.
    """
    if settings is None:
        settings = get_settings()

    direct_ip = request.client.host if request.client else "127.0.0.1"

    if not is_trusted_proxy(request, settings=settings):
        # Untrusted external peer; ignore forwarding headers to prevent header spoofing
        return direct_ip

    # Only honor CF-Connecting-IP when explicitly configured for Cloudflare edge/tunnel
    if bool(getattr(settings, "trust_cf_connecting_ip", False)):
        cf_ip = request.headers.get("cf-connecting-ip")
        if cf_ip and cf_ip.strip():
            val = cf_ip.strip()
            try:
                return str(ipaddress.ip_address(val))
            except ValueError:
                pass

    # Next check X-Forwarded-For: take the rightmost valid entry before trusted proxy
    xff = request.headers.get("x-forwarded-for")
    if xff and xff.strip():
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        for part in reversed(parts):
            try:
                parsed = ipaddress.ip_address(part)
                return str(parsed)
            except ValueError:
                continue

    return direct_ip


def get_owner_token_from_request(request: Request) -> Optional[str]:
    """Extract owner key/token from X-Owner-Key or Authorization: Bearer headers (login only)."""
    # 1. Custom header
    x_key = request.headers.get("x-owner-key")
    if x_key and x_key.strip():
        return x_key.strip()

    # 2. Authorization header
    auth = request.headers.get("authorization")
    if auth and auth.strip():
        auth_str = auth.strip()
        if auth_str.lower().startswith("bearer "):
            token = auth_str[7:].strip()
            if token:
                return token
        return auth_str

    return None


class OwnerSessionManager:
    """
    Thread-safe, server-managed cryptographic session store for Owner Mode.
    Issues HMAC-SHA256 signed tokens (<jti>.<exp>.<sig>) bound to an in-memory
    active session registry with per-session CSRF tokens and explicit revocation.
    Fails closed if CUDA_ENGINE_SESSION_SECRET is not configured.

    Single-process architecture note: active session registry is held in-memory per process;
    deployments must run with a single worker (`--workers 1` / `WEB_CONCURRENCY=1`).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _sign(payload: str, secret: str) -> str:
        return hmac.new(
            secret.encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def create_session(self, session_secret: str, ttl_seconds: int = 28800) -> Dict[str, Any]:
        """Create a new signed session token and server-side CSRF token."""
        secret = (session_secret or "").strip()
        if not secret:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Owner session signing is not configured on the server.",
            )

        now = int(time.time())
        ttl = max(60, int(ttl_seconds))
        exp = now + ttl
        jti = secrets.token_urlsafe(24)
        csrf_token = secrets.token_urlsafe(24)

        payload = f"{jti}.{exp}"
        sig = self._sign(payload, secret)
        cookie_value = f"{payload}.{sig}"

        with self._lock:
            self._prune_expired_locked(now)
            self._sessions[jti] = {
                "exp": exp,
                "csrf": csrf_token,
                "created_at": now,
            }

        return {
            "cookie_value": cookie_value,
            "jti": jti,
            "exp": exp,
            "ttl": ttl,
            "csrf_token": csrf_token,
        }

    def verify_session(self, cookie_value: Optional[str], session_secret: str) -> Optional[Dict[str, Any]]:
        """Verify signature, expiration, and server-side active registry. Returns session dict or None."""
        secret = (session_secret or "").strip()
        if not secret or not cookie_value or not isinstance(cookie_value, str):
            return None

        parts = cookie_value.strip().split(".")
        if len(parts) != 3:
            return None

        jti, exp_str, provided_sig = parts
        if not jti or not exp_str or not provided_sig:
            return None

        try:
            exp = int(exp_str)
        except ValueError:
            return None

        payload = f"{jti}.{exp_str}"
        expected_sig = self._sign(payload, secret)
        if not hmac.compare_digest(provided_sig.encode("utf-8"), expected_sig.encode("utf-8")):
            return None

        now = time.time()
        if exp <= now:
            with self._lock:
                self._sessions.pop(jti, None)
            return None

        with self._lock:
            self._prune_expired_locked(int(now))
            record = self._sessions.get(jti)
            if not record or record["exp"] <= now:
                self._sessions.pop(jti, None)
                return None
            return {"jti": jti, "exp": record["exp"], "csrf": record["csrf"]}

    def revoke_session(self, cookie_value: Optional[str], session_secret: str) -> None:
        """Invalidate a session server-side by removing its jti from active registry."""
        if not cookie_value or not isinstance(cookie_value, str):
            return
        parts = cookie_value.strip().split(".")
        if len(parts) != 3:
            return
        jti, exp_str, provided_sig = parts
        secret = (session_secret or "").strip()
        if secret and jti and exp_str and provided_sig:
            expected_sig = self._sign(f"{jti}.{exp_str}", secret)
            if not hmac.compare_digest(provided_sig.encode("utf-8"), expected_sig.encode("utf-8")):
                return
        with self._lock:
            self._sessions.pop(jti, None)

    def _prune_expired_locked(self, now: int) -> None:
        expired = [k for k, v in self._sessions.items() if v["exp"] <= now]
        for k in expired:
            del self._sessions[k]

    def reset(self) -> None:
        """Clear all active sessions (used in tests)."""
        with self._lock:
            self._sessions.clear()


OWNER_SESSION_MANAGER = OwnerSessionManager()


def is_trusted_proxy(request: Request, settings: Optional[Any] = None) -> bool:
    """Return True only when the direct TCP peer is an explicitly configured trusted proxy or loopback."""
    if settings is None:
        settings = get_settings()
    direct_ip = (request.client.host if request.client else "") or ""
    direct_norm = direct_ip.strip().lower()
    if not direct_norm:
        return False

    trusted_proxies = getattr(settings, "trusted_proxies", ["127.0.0.1", "::1", "localhost", "testclient"]) or []
    if direct_norm in [p.strip().lower() for p in trusted_proxies]:
        return True

    try:
        return ipaddress.ip_address(direct_norm).is_loopback
    except ValueError:
        return False


def is_https_request(request: Request, settings: Optional[Any] = None) -> bool:
    """
    Determine whether the request arrived over HTTPS.
    Only honors X-Forwarded-Proto when the direct peer is a trusted reverse proxy.
    """
    if request.url.scheme == "https":
        return True
    if not is_trusted_proxy(request, settings=settings):
        return False
    forwarded_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    return forwarded_proto == "https"


def is_trusted_host(host_header: str, settings: Optional[Any] = None) -> bool:
    """
    Validate incoming Host header against explicitly trusted hostnames and configured
    public-demo origins/patterns. Rejects malformed or untrusted Host values.
    """
    if settings is None:
        settings = get_settings()
    if not host_header or not isinstance(host_header, str) or "\r" in host_header or "\n" in host_header:
        return False
    raw = host_header.strip()
    if not raw or any(ch.isspace() for ch in raw) or "@" in raw or "/" in raw or "\\" in raw:
        return False

    parsed = urlparse(f"http://{raw}")
    if parsed.netloc.lower() != raw.lower() or not parsed.hostname:
        return False
    try:
        _ = parsed.port
    except ValueError:
        return False

    hostname = parsed.hostname.lower()
    trusted_hosts = getattr(settings, "trusted_hosts", ["127.0.0.1", "localhost", "testserver"]) or []
    if hostname in [h.strip().lower() for h in trusted_hosts]:
        return True

    # Allow explicitly configured CORS origins (e.g. public-demo hosts)
    allowed_origins = getattr(settings, "cors_origins", []) or []
    for origin in allowed_origins:
        o_parsed = urlparse(origin.strip().rstrip("/"))
        if o_parsed.netloc and o_parsed.netloc.lower() == raw.lower():
            return True
        if o_parsed.hostname and o_parsed.hostname.lower() == hostname:
            return True

    # Allow explicitly configured CORS origin regex (e.g. *.trycloudflare.com, *.ngrok-free.app, *.onrender.com)
    regex = getattr(settings, "cors_origin_regex", "")
    if regex:
        try:
            if re.fullmatch(regex, f"https://{raw}") or re.fullmatch(regex, f"https://{hostname}"):
                return True
        except re.error:
            pass

    return False


def _is_origin_trusted(origin_val: str, request_host: str, settings: Any) -> bool:
    """Check if an Origin or Referer origin matches a verified trusted host or configured CORS origins."""
    if not origin_val or not isinstance(origin_val, str) or "\r" in origin_val or "\n" in origin_val:
        return False
    origin_raw = origin_val.strip()
    if not origin_raw or any(ch.isspace() for ch in origin_raw):
        return False

    origin_norm = origin_raw.rstrip("/")
    parsed = urlparse(origin_norm)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    if parsed.path or parsed.params or parsed.query or parsed.fragment or parsed.username is not None or parsed.password is not None:
        return False

    canonical_origin = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"

    # 1. Exact same-host origin ONLY when request_host itself is a verified trusted host
    if request_host and is_trusted_host(request_host, settings) and parsed.netloc.lower() == request_host.lower():
        return True

    # 2. Explicitly configured CORS origins
    allowed_origins = getattr(settings, "cors_origins", []) or []
    if any(canonical_origin == o.strip().rstrip("/").lower() for o in allowed_origins):
        return True

    # 3. Configured CORS origin regex
    regex = getattr(settings, "cors_origin_regex", "")
    if regex:
        try:
            if re.fullmatch(regex, canonical_origin):
                return True
        except re.error:
            pass

    return False


def validate_trusted_origin(request: Request, settings: Optional[Any] = None) -> None:
    """
    Validate Host header and Origin (or Referer fallback) on state-changing requests
    to defend against Host-header manipulation and CSRF.
    """
    if settings is None:
        settings = get_settings()

    raw_host = request.headers.get("host") or ""
    if raw_host.strip() or "\r" in raw_host or "\n" in raw_host:
        if not is_trusted_host(raw_host, settings=settings):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Untrusted Host header (CSRF protection).",
            )
    host_header = raw_host.strip()

    raw_origin = request.headers.get("origin") or ""
    if raw_origin.strip() or "\r" in raw_origin or "\n" in raw_origin:
        if not _is_origin_trusted(raw_origin, host_header, settings):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Untrusted request origin (CSRF protection).",
            )
        return

    raw_referer = request.headers.get("referer") or ""
    if raw_referer.strip() or "\r" in raw_referer or "\n" in raw_referer:
        if "\r" in raw_referer or "\n" in raw_referer:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Untrusted request referer (CSRF protection).",
            )
        ref_parsed = urlparse(raw_referer.strip())
        ref_origin = f"{ref_parsed.scheme}://{ref_parsed.netloc}" if ref_parsed.scheme and ref_parsed.netloc else ""
        if not ref_origin or not _is_origin_trusted(ref_origin, host_header, settings):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Untrusted request referer (CSRF protection).",
            )

    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-site request missing trusted Origin header (CSRF protection).",
        )


def validate_csrf_for_request(
    request: Request,
    session_data: Dict[str, Any],
    settings: Optional[Any] = None,
) -> None:
    """
    Enforce both Origin validation and per-session X-CSRF-Token header on
    cookie-authenticated state-changing requests (POST, PUT, PATCH, DELETE).
    """
    method = (request.method or "GET").upper()
    if method in ("GET", "HEAD", "OPTIONS"):
        return

    validate_trusted_origin(request, settings=settings)

    provided_csrf = (request.headers.get("x-csrf-token") or "").strip()
    expected_csrf = session_data.get("csrf", "")
    if not provided_csrf or not expected_csrf:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing CSRF token for authenticated state-changing request.",
        )

    if not secrets.compare_digest(provided_csrf.encode("utf-8"), expected_csrf.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid CSRF token.",
        )


def authenticate_owner_login(
    request: Request,
    provided_key: Optional[str],
    settings: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Validate owner login credentials against CUDA_ENGINE_OWNER_KEY using
    constant-time comparison and AUTH_RATE_LIMITER (10 failures / 300s / IP).
    Issues a new server-managed session on success; raises 401/429/503 on failure.
    """
    if settings is None:
        settings = get_settings()

    validate_trusted_origin(request, settings=settings)

    client_ip = get_trusted_client_ip(request, settings=settings)
    configured_key = (getattr(settings, "owner_key", None) or "").strip()
    session_secret = (getattr(settings, "session_secret", None) or "").strip()
    candidate = (provided_key or "").strip()

    if not configured_key or not session_secret:
        AUTH_RATE_LIMITER.check_and_record_failure(client_ip)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Owner authentication is not configured on the server.",
        )

    is_valid = bool(candidate) and secrets.compare_digest(
        candidate.encode("utf-8"),
        configured_key.encode("utf-8"),
    )

    if not AUTH_RATE_LIMITER.process_attempt(client_ip, is_valid):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid owner credentials.",
        )

    ttl = getattr(settings, "session_ttl_seconds", 28800)
    return OWNER_SESSION_MANAGER.create_session(session_secret=session_secret, ttl_seconds=ttl)


def get_verified_owner_session(
    request: Request,
    settings: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Verify the HttpOnly owner session cookie on the request, caching per-request on ASGI scope."""
    if settings is None:
        settings = get_settings()

    scope = getattr(request, "scope", None)
    if isinstance(scope, dict) and "_nexora_owner_session" in scope:
        return scope["_nexora_owner_session"]

    cookie_name = getattr(settings, "session_cookie_name", "nexora_owner_session")
    session_secret = (getattr(settings, "session_secret", None) or "").strip()
    cookie_val = request.cookies.get(cookie_name) if hasattr(request, "cookies") else None

    session_data = OWNER_SESSION_MANAGER.verify_session(cookie_val, session_secret)
    if isinstance(scope, dict):
        scope["_nexora_owner_session"] = session_data
    return session_data


def verify_session_from_scope(scope: Dict[str, Any], settings: Optional[Any] = None) -> bool:
    """
    Verify owner session cookie directly from ASGI scope for RequestSizeLimitMiddleware.
    Never inspects raw X-Owner-Key or Authorization headers.
    """
    req = Request(scope)
    session_data = get_verified_owner_session(req, settings=settings)
    if not session_data:
        return False
    validate_csrf_for_request(req, session_data, settings=settings)
    return True


def is_owner_authorized(
    request: Request,
    settings: Optional[Any] = None,
    enforce_rate_limit: bool = True,
    enforce_csrf: bool = True,
) -> bool:
    """
    Check if the incoming request holds a valid, non-expired server-managed Owner Session.
    - Never accepts raw X-Owner-Key / Bearer headers on general API routes.
    - Fails closed if session secret or session cookie is missing/invalid/expired/revoked.
    - Enforces Origin + X-CSRF-Token validation on state-changing requests.
    """
    if settings is None:
        settings = get_settings()

    session_data = get_verified_owner_session(request, settings=settings)
    if not session_data:
        return False

    if enforce_csrf:
        validate_csrf_for_request(request, session_data, settings=settings)

    return True
