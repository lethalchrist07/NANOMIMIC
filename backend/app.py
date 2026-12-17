from contextlib import asynccontextmanager
import logging
import re
import secrets
from pathlib import Path
from typing import Any, List, Optional

import torch
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.routing import Match
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.auth import (
    OWNER_SESSION_MANAGER,
    authenticate_owner_login,
    get_owner_token_from_request,
    get_verified_owner_session,
    is_https_request,
    is_owner_authorized,
    validate_csrf_for_request,
    validate_trusted_origin,
    verify_session_from_scope,
)
from backend.config import get_settings, setup_logging, log_hardware_diagnostic_banner, sanitize_error_detail
from backend.data import (
    ArtifactStore,
    collect_capabilities,
    collect_hardware,
    utc_now,
)
from backend.routes.training import router as training_router
from backend.routes.laboratory import router as laboratory_router
from backend.serving import ModelServer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger("cuda_engine.app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager: configures logging & hardware banners on startup, graceful shutdown on exit."""
    setup_logging()
    log_hardware_diagnostic_banner()
    yield
    logger.info("Initiating graceful shutdown of CUDA Acceleration Engine...")
    try:
        from engine.training.orchestrator import TrainingOrchestrator
        TrainingOrchestrator.get_instance().shutdown()
    except Exception as e:
        logger.warning(f"Error shutting down training orchestrator: {e}")
    try:
        ModelServer.unload_model("all", is_owner=True)
    except Exception as e:
        logger.warning(f"Error unloading serving models: {e}")
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    logger.info("CUDA Acceleration Engine shutdown completed cleanly.")


class LoadModelRequest(BaseModel):
    model_name: str = "ResNet18"
    checkpoint: Optional[str] = None
    device: Optional[str] = "auto"


class PredictRequest(BaseModel):
    sample_index: Optional[int] = None
    tensor: Optional[List[Any]] = None


class GenerateTextRequest(BaseModel):
    prompt: str = ""
    max_new_tokens: int = 32
    temperature: float = 0.8
    top_k: Optional[int] = 50
    top_p: Optional[float] = 0.95
    seed: Optional[int] = 42
    checkpoint: Optional[str] = None
    device: Optional[str] = "auto"
    model_name: Optional[str] = None


class RequestSizeLimitMiddleware:
    """
    Pure ASGI middleware enforcing 32 KB request size limit before body parsing in public demo mode.
    Protects against memory exhaustion from oversized payloads and unbounded chunked transfer streams.
    Verified owner requests bypass this restriction up to 50 MB.
    """

    def __init__(self, app, max_bytes: int = 32768, owner_max_bytes: int = 52428800):
        self.app = app
        self.max_bytes = max_bytes
        self.owner_max_bytes = owner_max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            settings = get_settings()
            if settings.demo_mode:
                method = scope.get("method", "").upper()
                if method in ("POST", "PUT", "PATCH"):
                    headers = dict(scope.get("headers", []))
                    cl_header = headers.get(b"content-length")
                    if cl_header:
                        try:
                            cl_val = int(cl_header.decode("latin1"))
                            if cl_val > self.owner_max_bytes:
                                response = JSONResponse(
                                    status_code=413,
                                    content={
                                        "status": "error",
                                        "error_type": "PAYLOAD_TOO_LARGE",
                                        "detail": f"Request payload exceeds maximum allowed size of {self.owner_max_bytes} bytes in public demo mode.",
                                    },
                                )
                                await response(scope, receive, send)
                                return
                            if cl_val > self.max_bytes:
                                try:
                                    is_owner = verify_session_from_scope(scope, settings=settings)
                                except HTTPException as exc:
                                    response = JSONResponse(
                                        status_code=exc.status_code,
                                        content={"detail": exc.detail},
                                        headers=exc.headers or {},
                                    )
                                    await response(scope, receive, send)
                                    return
                                if not is_owner:
                                    response = JSONResponse(
                                        status_code=413,
                                        content={
                                            "status": "error",
                                            "error_type": "PAYLOAD_TOO_LARGE",
                                            "detail": f"Request payload exceeds maximum allowed size of {self.max_bytes} bytes in public demo mode.",
                                        },
                                    )
                                    await response(scope, receive, send)
                                    return
                        except ValueError:
                            pass

                    # Guard against chunked streams or mismatched Content-Length exceeding limit
                    total_bytes = 0

                    async def bounded_receive():
                        nonlocal total_bytes
                        message = await receive()
                        if message["type"] == "http.request":
                            body = message.get("body", b"")
                            total_bytes += len(body)
                            if total_bytes > self.owner_max_bytes:
                                class StreamPayloadTooLarge(Exception):
                                    def __init__(self, limit_bytes: int):
                                        self.limit_bytes = limit_bytes
                                raise StreamPayloadTooLarge(self.owner_max_bytes)
                            if total_bytes > self.max_bytes:
                                is_owner = verify_session_from_scope(scope, settings=settings)
                                if not is_owner:
                                    class StreamPayloadTooLarge(Exception):
                                        def __init__(self, limit_bytes: int):
                                            self.limit_bytes = limit_bytes
                                    raise StreamPayloadTooLarge(self.max_bytes)
                        return message

                    try:
                        await self.app(scope, bounded_receive, send)
                        return
                    except HTTPException as exc:
                        response = JSONResponse(
                            status_code=exc.status_code,
                            content={"detail": exc.detail},
                            headers=exc.headers or {},
                        )
                        await response(scope, receive, send)
                        return
                    except Exception as exc:
                        if exc.__class__.__name__ == "StreamPayloadTooLarge":
                            limit_bytes = getattr(exc, "limit_bytes", self.max_bytes)
                            response = JSONResponse(
                                status_code=413,
                                content={
                                    "status": "error",
                                    "error_type": "PAYLOAD_TOO_LARGE",
                                    "detail": f"Request stream payload exceeds maximum allowed size of {limit_bytes} bytes in public demo mode.",
                                },
                            )
                            await response(scope, receive, send)
                            return
                        raise exc

        await self.app(scope, receive, send)


def create_app(root: Path = PROJECT_ROOT) -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="NANOMIMIC — CUDA GPU Acceleration Engine",
        version="1.2.0",
        description="FastAPI service for GPU benchmarks, AI training records, telemetry, and live model serving.",
        lifespan=lifespan,
    )
    app.add_middleware(RequestSizeLimitMiddleware, max_bytes=settings.demo_max_request_bytes)
    cors_kwargs = {
        "allow_origins": settings.cors_origins,
        "allow_credentials": True,
        "allow_methods": ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        "allow_headers": [
            "Accept",
            "Authorization",
            "Content-Type",
            "X-CSRF-Token",
            "X-Owner-Key",
            "ngrok-skip-browser-warning",
            "cf-access-token",
        ],
    }
    if getattr(settings, "cors_origin_regex", None):
        cors_kwargs["allow_origin_regex"] = settings.cors_origin_regex
    app.add_middleware(CORSMiddleware, **cors_kwargs)

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    # Global Exception Handlers
    @app.exception_handler(torch.cuda.OutOfMemoryError)
    async def cuda_oom_handler(request: Request, exc: torch.cuda.OutOfMemoryError):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.critical(f"CUDA OutOfMemory on request {request.url.path}: {exc}")
        return JSONResponse(
            status_code=507,
            content={
                "status": "error",
                "error_type": "CUDA_OUT_OF_MEMORY",
                "detail": "CUDA Out of Memory: The requested operation exceeded the available GPU memory. Memory cache was evacuated. Reduce the workload or use a smaller batch size.",
            },
        )

    def _is_public_demo(request: Request) -> bool:
        current_settings = get_settings()
        return bool(current_settings.demo_mode and not is_owner_authorized(request, settings=current_settings))

    @app.exception_handler(FileNotFoundError)
    async def file_not_found_handler(request: Request, exc: FileNotFoundError):
        logger.warning(f"Resource not found on {request.url.path}: {exc}")
        detail = sanitize_error_detail(
            exc,
            is_public_demo=_is_public_demo(request),
            generic_message="Requested resource was not found.",
        )
        return JSONResponse(
            status_code=404,
            content={
                "status": "error",
                "error_type": "FILE_NOT_FOUND",
                "detail": detail,
            },
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError):
        logger.warning(f"Invalid value on {request.url.path}: {exc}")
        detail = sanitize_error_detail(
            exc,
            is_public_demo=_is_public_demo(request),
            generic_message="Invalid request value.",
        )
        return JSONResponse(
            status_code=422,
            content={
                "status": "error",
                "error_type": "VALUE_ERROR",
                "detail": detail,
            },
        )

    store = ArtifactStore(root)

    # Mount Training Orchestration Router (Phase 10 Milestone 5)
    app.include_router(training_router)

    # Mount Comparative Training Laboratory Router (Phase 13 Milestone 7)
    app.include_router(laboratory_router)

    # ---------------------------------------------------------
    # Owner Mode Server-Managed Session Endpoints (HttpOnly Cookie + CSRF)
    # ---------------------------------------------------------
    class OwnerSessionLoginRequest(BaseModel):
        owner_key: Optional[str] = None

    @app.post("/api/auth/session")
    def create_owner_session(request: Request, body: Optional[OwnerSessionLoginRequest] = None):
        current_settings = get_settings()
        provided_key = body.owner_key if (body and body.owner_key) else get_owner_token_from_request(request)
        session_info = authenticate_owner_login(request, provided_key, settings=current_settings)

        if current_settings.session_cookie_secure is not None:
            is_secure = current_settings.session_cookie_secure
        else:
            is_secure = is_https_request(request, settings=current_settings)

        samesite_val = current_settings.session_cookie_samesite
        if samesite_val not in ("lax", "strict", "none"):
            samesite_val = "lax"

        resp = JSONResponse(
            status_code=200,
            content={
                "authenticated": True,
                "mode": "owner",
                "expires_at": session_info["exp"],
                "csrf_token": session_info["csrf_token"],
            },
        )
        resp.set_cookie(
            key=current_settings.session_cookie_name,
            value=session_info["cookie_value"],
            max_age=session_info["ttl"],
            httponly=True,
            secure=is_secure,
            samesite=samesite_val,
            path="/",
        )
        return resp

    @app.get("/api/auth/session")
    def get_owner_session_status(request: Request):
        current_settings = get_settings()
        session_data = get_verified_owner_session(request, settings=current_settings)
        if session_data:
            return {
                "authenticated": True,
                "mode": "owner",
                "expires_at": session_data["exp"],
                "csrf_token": session_data["csrf"],
            }
        return {
            "authenticated": False,
            "mode": "public-demo" if current_settings.demo_mode else "read-write",
        }

    @app.post("/api/auth/logout")
    def logout_owner_session(request: Request):
        current_settings = get_settings()
        validate_trusted_origin(request, settings=current_settings)
        session_data = get_verified_owner_session(request, settings=current_settings)
        if session_data:
            validate_csrf_for_request(request, session_data, settings=current_settings)
        cookie_val = request.cookies.get(current_settings.session_cookie_name)
        OWNER_SESSION_MANAGER.revoke_session(cookie_val, current_settings.session_secret)

        resp = JSONResponse(
            status_code=200,
            content={
                "authenticated": False,
                "mode": "public-demo" if current_settings.demo_mode else "read-write",
            },
        )
        resp.delete_cookie(key=current_settings.session_cookie_name, path="/")
        return resp

    # ---------------------------------------------------------
    # Core Historical & Telemetry Endpoints (Preserved 100%)
    # ---------------------------------------------------------
    @app.get("/api/health")
    def health(request: Request):
        current_settings = get_settings()
        is_owner = is_owner_authorized(request, settings=current_settings)
        if is_owner:
            mode = "owner"
        elif current_settings.demo_mode:
            mode = "public-demo"
        else:
            mode = "read-write"
        return {"status": "ok", "version": app.version, "time": utc_now(), "mode": mode}

    @app.get("/api/overview")
    def overview():
        return store.overview()

    @app.get("/api/benchmarks")
    def benchmarks():
        return store.benchmarks()

    @app.get("/api/training")
    def training():
        return store.experiments("training")

    @app.get("/api/inference")
    def inference():
        return store.experiments("inference")

    @app.get("/api/hardware")
    def hardware():
        return collect_hardware()

    @app.get("/api/verification")
    def verification():
        return store.verification()

    @app.get("/api/artifacts/{artifact_id}")
    def artifact(artifact_id: str):
        if not re.match(r"^[a-zA-Z0-9_-]+$", artifact_id):
            raise HTTPException(status_code=404, detail="Invalid artifact identifier")
        path = store.artifact_paths().get(artifact_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Unknown artifact")
        return FileResponse(path, filename=path.name, media_type="application/octet-stream")

    # ---------------------------------------------------------
    # Phase 9: Model Registry, Checkpoints, & Serving Endpoints
    # ---------------------------------------------------------
    @app.get("/api/capabilities")
    def capabilities():
        return collect_capabilities()

    @app.get("/api/experiments")
    def experiments():
        training = store.phase9_experiments()
        benchmarks = store.phase9_benchmarks()
        return {
            "status": "available",
            "fetched_at": utc_now(),
            "phase9_training": training,
            "phase9_benchmarks": benchmarks,
        }

    @app.get("/api/checkpoints")
    def checkpoints(request: Request, force_rehash: bool = False):
        current_settings = get_settings()
        if force_rehash and current_settings.demo_mode and not is_owner_authorized(request, settings=current_settings):
            raise HTTPException(
                status_code=403,
                detail="Forced checkpoint rehashing requires owner authorization in public demo mode.",
            )
        return store.checkpoints_catalog(force_rehash=force_rehash)

    @app.get("/api/checkpoints/{checkpoint_id}")
    def checkpoint_detail(checkpoint_id: str, request: Request, force_rehash: bool = False):
        current_settings = get_settings()
        if force_rehash and current_settings.demo_mode and not is_owner_authorized(request, settings=current_settings):
            raise HTTPException(
                status_code=403,
                detail="Forced checkpoint rehashing requires owner authorization in public demo mode.",
            )
        catalog = store.checkpoints_catalog(force_rehash=force_rehash)
        for c in catalog.get("checkpoints", []):
            if c["id"] == checkpoint_id:
                return {"status": "available", "checkpoint": c}
        raise HTTPException(status_code=404, detail=f"Checkpoint '{checkpoint_id}' not found.")

    @app.get("/api/models")
    def list_models():
        return {"status": "available", "fetched_at": utc_now(), "models": ModelServer.list_available_models()}

    @app.post("/api/models/load")
    def load_model(req: LoadModelRequest, request: Request):
        try:
            current_settings = get_settings()
            is_owner = is_owner_authorized(request, settings=current_settings)
            if current_settings.demo_mode and not is_owner:
                if req.checkpoint is not None and str(req.checkpoint).strip() != "":
                    raise HTTPException(
                        status_code=403,
                        detail="Arbitrary checkpoint paths are forbidden in demo mode. Only approved public model IDs are permitted.",
                    )
                norm = req.model_name.strip().lower()
                is_resnet = norm in ("resnet18_cifar10", "resnet18", "resnet-18")
                is_trans = norm in (
                    "transformer_50m",
                    "nanomimic gpt-86.8m",
                    "nanomimic_gpt_86.8m",
                    "nanomimic_gpt_86m",
                    "nanomimic_gpt",
                    "nanomimic",
                    "nexora gpt-86.8m",
                    "nexora_gpt_86.8m",
                    "nexora_gpt_86m",
                    "nexora_gpt",
                    "transformer",
                    "gpt",
                    "nexora",
                ) and not ("100m" in norm or "pilot" in norm)
                is_mlp = norm in ("baseline_mlp", "baselinemlp", "mlp")
                if not (is_resnet or is_trans or is_mlp):
                    raise HTTPException(
                        status_code=403,
                        detail=f"Model '{req.model_name}' is not in the approved public demo whitelist. Permitted models: resnet18_cifar10, transformer_50m, baseline_mlp.",
                    )
            result = ModelServer.load_model(
                model_name=req.model_name,
                checkpoint_path=req.checkpoint,
                device_str=req.device,
                is_owner=is_owner,
            )
            return result
        except HTTPException:
            raise
        except FileNotFoundError as fnf:
            logger.warning(f"Model load resource not found: {fnf}")
            raise HTTPException(
                status_code=404,
                detail=sanitize_error_detail(
                    fnf,
                    is_public_demo=_is_public_demo(request),
                    generic_message="Requested model checkpoint is unavailable in public demo mode.",
                ),
            )
        except Exception as exc:
            logger.warning(f"Model load failed: {exc}")
            raise HTTPException(
                status_code=400,
                detail=sanitize_error_detail(
                    exc,
                    is_public_demo=_is_public_demo(request),
                    generic_message="Unable to load the requested model.",
                ),
            )

    @app.post("/api/models/unload")
    def unload_model(request: Request):
        try:
            current_settings = get_settings()
            is_owner = is_owner_authorized(request, settings=current_settings)
            if current_settings.demo_mode and not is_owner:
                raise HTTPException(status_code=403, detail="Model unloading is forbidden in public demo mode.")
            return ModelServer.unload_model(is_owner=is_owner)
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning(f"Model unload failed: {exc}")
            raise HTTPException(
                status_code=400,
                detail=sanitize_error_detail(
                    exc,
                    is_public_demo=_is_public_demo(request),
                    generic_message="Unable to unload model.",
                ),
            )

    @app.post("/api/models/predict")
    def predict(req: PredictRequest, request: Request):
        try:
            current_settings = get_settings()
            is_owner = is_owner_authorized(request, settings=current_settings)
            if current_settings.demo_mode and not is_owner and req.tensor is not None:
                def _count_floats(obj):
                    if isinstance(obj, (list, tuple)):
                        return sum(_count_floats(x) for x in obj)
                    return 1
                if _count_floats(req.tensor) > current_settings.demo_max_tensor_floats:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Input tensor exceeds maximum allowed {current_settings.demo_max_tensor_floats} floats in demo mode.",
                    )
            return ModelServer.predict(sample_index=req.sample_index, tensor_data=req.tensor, is_owner=is_owner)
        except HTTPException:
            raise
        except FileNotFoundError as fnf:
            logger.warning(f"Prediction resource not found: {fnf}")
            raise HTTPException(
                status_code=404,
                detail=sanitize_error_detail(
                    fnf,
                    is_public_demo=_is_public_demo(request),
                    generic_message="Requested model or sample resource is unavailable in public demo mode.",
                ),
            )
        except Exception as exc:
            logger.warning(f"Prediction failed: {exc}")
            raise HTTPException(
                status_code=400,
                detail=sanitize_error_detail(
                    exc,
                    is_public_demo=_is_public_demo(request),
                    generic_message="Prediction request could not be completed.",
                ),
            )

    @app.post("/api/models/generate")
    def generate_text(req: GenerateTextRequest, request: Request):
        try:
            current_settings = get_settings()
            is_owner = is_owner_authorized(request, settings=current_settings)
            if current_settings.demo_mode and not is_owner:
                if req.checkpoint is not None and str(req.checkpoint).strip() != "":
                    cleaned = str(req.checkpoint).strip().replace("\\", "/").lower()
                    is_approved_50m = (
                        cleaned == "checkpoints/transformer/pretraining_50m_campaign/best_model.pt"
                        or cleaned == "checkpoints/transformer/pretraining_50m_campaign/final_model.pt"
                        or cleaned in (
                            "transformer_50m",
                            "50m",
                            "nanomimic gpt-86.8m",
                            "nanomimic_gpt_86.8m",
                            "nexora gpt-86.8m",
                            "nexora_gpt_86.8m",
                        )
                    )
                    if not is_approved_50m:
                        raise HTTPException(
                            status_code=403,
                            detail="Arbitrary checkpoint paths are forbidden in demo mode. Only approved public model IDs are permitted.",
                        )
                # Clamp generation parameters in demo mode
                req.max_new_tokens = min(max(1, req.max_new_tokens), current_settings.demo_max_gen_tokens)
                if req.prompt and len(req.prompt) > current_settings.demo_max_prompt_chars:
                    req.prompt = req.prompt[:current_settings.demo_max_prompt_chars]
            elif req.checkpoint:
                resolved_model_name = req.model_name or ("NANOMIMIC GPT-86.8M" if "50m" in str(req.checkpoint) else "NANOMIMIC GPT-100M")
                ModelServer.load_model(
                    model_name=resolved_model_name,
                    checkpoint_path=req.checkpoint,
                    device_str=req.device,
                    is_owner=is_owner,
                )
            return ModelServer.generate(
                prompt=req.prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                seed=req.seed,
                device_str=req.device,
                is_owner=is_owner,
            )
        except HTTPException:
            raise
        except FileNotFoundError as fnf:
            logger.warning(f"Text generation resource not found: {fnf}")
            raise HTTPException(
                status_code=404,
                detail=sanitize_error_detail(
                    fnf,
                    is_public_demo=_is_public_demo(request),
                    generic_message="Requested language model checkpoint is unavailable in public demo mode.",
                ),
            )
        except RuntimeError as re_err:
            logger.warning(f"Text generation runtime error: {re_err}")
            is_public_demo = _is_public_demo(request)
            if "actively reserved by training job" in str(re_err):
                raise HTTPException(
                    status_code=409,
                    detail=sanitize_error_detail(
                        re_err,
                        is_public_demo=is_public_demo,
                        generic_message="GPU is actively reserved by a training job.",
                    ),
                )
            raise HTTPException(
                status_code=400,
                detail=sanitize_error_detail(
                    re_err,
                    is_public_demo=is_public_demo,
                    generic_message="Text generation could not be completed.",
                ),
            )
        except Exception as exc:
            logger.warning(f"Text generation failed: {exc}")
            raise HTTPException(
                status_code=400,
                detail=sanitize_error_detail(
                    exc,
                    is_public_demo=_is_public_demo(request),
                    generic_message="Text generation could not be completed.",
                ),
            )

    @app.get("/api/models/evaluation")
    def evaluate_model():
        benchmarks = store.phase9_benchmarks()
        experiments = store.phase9_experiments()
        return {
            "status": "available",
            "fetched_at": utc_now(),
            "model_name": "ResNet18",
            "dataset": "CIFAR-10",
            "benchmarks": benchmarks.get("training_benchmarks", []),
            "inference_benchmarks": benchmarks.get("inference_benchmarks", []),
            "training_runs": experiments.get("rows", []),
        }

    # ---------------------------------------------------------
    # Single-Server Deployment & SPA Static Asset Serving (BLK-03)
    # ---------------------------------------------------------
    dist_dir = (root / "frontend" / "dist").resolve()
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_root():
        index_file = dist_dir / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        raise HTTPException(
            status_code=404,
            detail="Frontend static build not found. Please build the frontend via 'npm run build' inside frontend/.",
        )

    @app.api_route("/{full_path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def serve_spa(full_path: str, request: Request):
        # Protect API endpoints: unmatched /api/... routes must return JSON 404, not HTML
        if full_path == "api" or full_path.startswith("api/"):
            # HEAD on an existing GET-only API route keeps its 405 (not the catch-all).
            if request.method == "HEAD":
                for route in app.router.routes:
                    if route.matches(request.scope)[0] == Match.PARTIAL:
                        allow = ", ".join(sorted(getattr(route, "methods", None) or ["GET"]))
                        raise HTTPException(status_code=405, detail="Method Not Allowed", headers={"Allow": allow})
            raise HTTPException(
                status_code=404,
                detail=f"API endpoint '/{full_path}' not found",
            )

        # Direct static file in dist root (e.g. favicon, robots.txt, vite.svg)
        if dist_dir.is_dir():
            candidate = (dist_dir / full_path).resolve()
            if candidate.is_file() and str(candidate).startswith(str(dist_dir)):
                return FileResponse(candidate)

            index_path = dist_dir / "index.html"
            if index_path.is_file():
                return FileResponse(index_path)

        raise HTTPException(
            status_code=404,
            detail="Frontend static build not found. Please build the frontend via 'npm run build' inside frontend/.",
        )

    return app


app = create_app()
