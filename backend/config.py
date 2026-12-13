"""
backend/config.py
Centralized Configuration and Security Settings for CUDA GPU Acceleration Engine.
Manages environment variables, CORS policies, logging infrastructure, and hardware limits.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent

logger = logging.getLogger("cuda_engine")


def _resolve_demo_mode(host: str) -> bool:
    """
    Resolve demo_mode fail-closed for public/container deployments:
    - If CUDA_ENGINE_DEMO_MODE is explicitly set, honor its boolean value.
    - If unset, fail closed to True when binding a non-loopback host (e.g. 0.0.0.0, ::)
      or when running inside a container/cloud runtime (RENDER, KUBERNETES, /.dockerenv).
    - Local loopback (127.0.0.1 / localhost / ::1) outside containers defaults to False.
    """
    raw = os.getenv("CUDA_ENGINE_DEMO_MODE")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "true", "yes", "on")
    normalized_host = (host or "").strip().lower()
    is_loopback_host = normalized_host in ("127.0.0.1", "localhost", "::1")
    is_cloud_or_container = bool(
        os.getenv("RENDER")
        or os.getenv("RENDER_EXTERNAL_URL")
        or os.getenv("KUBERNETES_SERVICE_HOST")
        or Path("/.dockerenv").exists()
    )
    return (not is_loopback_host) or is_cloud_or_container


@dataclass
class EngineSettings:
    """Production configuration settings with environment variable overrides."""

    host: str = field(
        default_factory=lambda: os.getenv("CUDA_ENGINE_HOST", "127.0.0.1")
    )
    port: int = field(
        default_factory=lambda: int(os.getenv("CUDA_ENGINE_PORT", "8000"))
    )
    cors_origins: List[str] = field(
        default_factory=lambda: [
            origin.strip()
            for origin in os.getenv(
                "CUDA_ENGINE_CORS_ORIGINS",
                "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:4173,http://localhost:4173,http://127.0.0.1:8000,http://localhost:8000",
            ).split(",")
            if origin.strip()
        ]
    )
    cors_origin_regex: str = field(
        default_factory=lambda: os.getenv(
            "CUDA_ENGINE_CORS_ORIGIN_REGEX",
            r"^https://[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(\.ngrok-free\.app|\.ngrok\.app|\.ngrok\.io|\.trycloudflare\.com|\.onrender\.com)$",
        )
    )
    log_level: str = field(
        default_factory=lambda: os.getenv("CUDA_ENGINE_LOG_LEVEL", "INFO").upper()
    )
    environment: str = field(
        default_factory=lambda: os.getenv("CUDA_ENGINE_ENV", "production").lower()
    )
    device: str = field(
        default_factory=lambda: os.getenv("CUDA_ENGINE_DEVICE", "auto").lower()
    )
    max_vram_reserve_mb: float = field(
        default_factory=lambda: float(os.getenv("CUDA_ENGINE_MAX_VRAM_RESERVE_MB", "2000.0"))
    )
    thermal_throttle_threshold_c: float = field(
        default_factory=lambda: float(os.getenv("CUDA_ENGINE_THERMAL_LIMIT_C", "82.0"))
    )
    demo_mode: bool = field(
        default_factory=lambda: _resolve_demo_mode(os.getenv("CUDA_ENGINE_HOST", "127.0.0.1"))
    )
    trust_cf_connecting_ip: bool = field(
        default_factory=lambda: os.getenv("CUDA_ENGINE_TRUST_CF_HEADERS", "0").strip().lower() in ("1", "true", "yes", "on")
    )
    owner_key: str = field(
        default_factory=lambda: os.getenv("CUDA_ENGINE_OWNER_KEY", "").strip()
    )
    session_secret: str = field(
        default_factory=lambda: os.getenv("CUDA_ENGINE_SESSION_SECRET", "").strip()
    )
    session_ttl_seconds: int = field(
        default_factory=lambda: int(os.getenv("CUDA_ENGINE_SESSION_TTL_SECONDS", "28800"))
    )
    session_cookie_name: str = "nexora_owner_session"
    session_cookie_samesite: str = field(
        default_factory=lambda: os.getenv("CUDA_ENGINE_SESSION_SAMESITE", "lax").strip().lower()
    )
    session_cookie_secure: Optional[bool] = field(
        default_factory=lambda: (
            os.getenv("CUDA_ENGINE_SESSION_COOKIE_SECURE", "").strip().lower() in ("1", "true", "yes", "on")
            if os.getenv("CUDA_ENGINE_SESSION_COOKIE_SECURE", "").strip()
            else None
        )
    )
    trusted_hosts: List[str] = field(
        default_factory=lambda: [
            h.strip().lower()
            for h in os.getenv("CUDA_ENGINE_TRUSTED_HOSTS", "127.0.0.1,localhost,testserver").split(",")
            if h.strip()
        ]
    )
    trusted_proxies: List[str] = field(
        default_factory=lambda: [
            p.strip().lower()
            for p in os.getenv("CUDA_ENGINE_TRUSTED_PROXIES", "127.0.0.1,::1,localhost,testclient").split(",")
            if p.strip()
        ]
    )
    demo_max_request_bytes: int = 32768
    demo_min_vram_reserve_mb: float = 1024.0
    demo_max_temperature_c: float = 75.0
    demo_max_prompt_chars: int = 256
    demo_max_gen_tokens: int = 48
    demo_max_tensor_floats: int = 128


_SETTINGS: Optional[EngineSettings] = None


def get_settings() -> EngineSettings:
    """Retrieve or initialize singleton application settings."""
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = EngineSettings()
    return _SETTINGS


def reload_settings() -> EngineSettings:
    """Reinitialize application settings from environment (used for testing and lifecycle reloads)."""
    global _SETTINGS
    _SETTINGS = EngineSettings()
    return _SETTINGS


def setup_logging(level: Optional[str] = None) -> None:
    """Configure structured logging across backend components."""
    settings = get_settings()
    log_lvl = getattr(logging, (level or settings.log_level).upper(), logging.INFO)

    log_format = "%(asctime)s [%(levelname)s] [%(name)s] %(message)s"
    logging.basicConfig(
        level=log_lvl,
        format=log_format,
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )

    # Silence excessively verbose third-party loggers
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("multipart").setLevel(logging.WARNING)


def log_hardware_diagnostic_banner() -> None:
    """
    Log an explicit diagnostic banner clearly distinguishing actual CUDA GPU execution
    from CPU fallback or emulation mode.
    """
    try:
        import torch
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            cc = torch.cuda.get_device_capability(0)
            props = torch.cuda.get_device_properties(0)
            vram_mb = props.total_memory / (1024 ** 2)
            logger.info("======================================================================")
            logger.info("  CUDA GPU ACCELERATION ENGINE — HARDWARE INITIALIZED")
            logger.info(f"  Physical Device: {dev_name}")
            logger.info(f"  Compute Capability: {cc[0]}.{cc[1]} (Ampere SM 8.6)")
            logger.info(f"  Total Dedicated VRAM: {vram_mb:.2f} MB")
            logger.info(f"  SM Count: {props.multi_processor_count} multiprocessors")
            logger.info("  Execution Mode: BARE-METAL CUDA HARDWARE ACCELERATION (ACTIVE)")
            logger.info("======================================================================")
        else:
            logger.warning("======================================================================")
            logger.warning("  [WARNING] CPU FALLBACK / EMULATION MODE ACTIVE")
            logger.warning("  PyTorch did not detect an accessible CUDA-enabled GPU.")
            logger.warning("  Workloads will execute on the host CPU with reduced throughput.")
            logger.warning("======================================================================")

        settings = get_settings()
        if settings.demo_mode:
            logger.info("======================================================================")
            logger.info("  [SECURITY] PUBLIC DEMO MODE ACTIVE (CUDA_ENGINE_DEMO_MODE=1)")
            logger.info("  Mutating training & laboratory endpoints: BLOCKED (403)")
            logger.info("  Public model whitelist active: resnet18_cifar10, transformer_50m, baseline_mlp")
            logger.info("  Request limit: 32 KB | Max Gen Tokens: 48 | Max Prompt: 256 chars")
            logger.info("  Hardware limits: >=1024 MB free VRAM reserve, <=75.0 C GPU temperature")
            logger.info("======================================================================")
    except Exception as e:
        logger.error(f"Error querying hardware during startup: {e}")


_WINDOWS_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/][^\s'\"<>|]*|\\\\[^\s\\/:*?\"<>|]+\\[^\s'\"<>|]*)")
_POSIX_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.:-])/(?:app|home|Users|var|tmp|etc|usr|opt|root|mnt|srv|private|Volumes|proc|sys|dev|run)(?:/[^\s'\"<>|]*)?"
)


def contains_sensitive_path(text: str) -> bool:
    """Return True if text appears to contain an absolute Windows or POSIX filesystem path."""
    if not text:
        return False
    return bool(_WINDOWS_PATH_RE.search(text) or _POSIX_PATH_RE.search(text))


def sanitize_error_detail(
    exc: BaseException,
    *,
    is_public_demo: bool,
    generic_message: str = "An error occurred while processing the request.",
) -> str:
    """
    Sanitize exception details for HTTP responses.
    - When `is_public_demo` is False (standard mode or verified owner), returns `str(exc)`.
    - When `is_public_demo` is True, never exposes filesystem paths, usernames, or
      sensitive OS/exception details from FileNotFoundError, OSError, or path-bearing errors.
    """
    if not is_public_demo:
        return str(exc)

    if isinstance(exc, (FileNotFoundError, OSError)):
        return generic_message

    raw = str(exc)
    if contains_sensitive_path(raw):
        return generic_message

    return generic_message if not raw.strip() else raw

