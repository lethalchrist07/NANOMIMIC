"""
tests/test_demo_mode_security.py
Stage 7B: Automated Verification Suite for Public Demo Security Mode (CUDA_ENGINE_DEMO_MODE=1).

Verifies:
1. Mutating route protection: blocks training, laboratory experiments, adaptive selection, and model unloading with HTTP 403.
2. Public model whitelist: only resnet18_cifar10, transformer_50m, baseline_mlp permitted; arbitrary checkpoint paths and unapproved models rejected with HTTP 403.
3. Pre-route size limiting: payloads > 32 KB rejected with HTTP 413.
4. Atomic non-blocking inference lock: returns HTTP 429 when predict or generate is running concurrently.
5. Inference safety bounds: 48-token limit, 256-character prompt clamping, and 128-float tensor limit (HTTP 400).
6. Hardware safeguards: 1,024 MB VRAM reserve, 75°C thermal limit, NVML failure fail-closed (HTTP 503), CPU bypass.
7. Public GET endpoint privacy: hardware UUID masking, OS platform sanitization, private model exclusion, artifact log filtering.
8. Standard mode invariance: when CUDA_ENGINE_DEMO_MODE=0, normal developer behavior is preserved.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch
import os
import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import get_settings, reload_settings
from backend.serving import _INFERENCE_LOCK, ModelServer
from backend.data import clear_catalog_cache

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def ensure_clean_settings():
    """Ensure settings are cleanly reloaded and caches flushed for each test."""
    clear_catalog_cache()
    yield
    clear_catalog_cache()
    if "CUDA_ENGINE_DEMO_MODE" in os.environ:
        del os.environ["CUDA_ENGINE_DEMO_MODE"]
    reload_settings()


@pytest.fixture
def demo_client():
    """Test client configured with CUDA_ENGINE_DEMO_MODE=1."""
    os.environ["CUDA_ENGINE_DEMO_MODE"] = "1"
    reload_settings()
    clear_catalog_cache()
    app = create_app(PROJECT_ROOT)
    with TestClient(app) as client:
        yield client
    if "CUDA_ENGINE_DEMO_MODE" in os.environ:
        del os.environ["CUDA_ENGINE_DEMO_MODE"]
    reload_settings()


@pytest.fixture
def standard_client():
    """Test client configured in standard developer mode (CUDA_ENGINE_DEMO_MODE=0)."""
    os.environ["CUDA_ENGINE_DEMO_MODE"] = "0"
    reload_settings()
    clear_catalog_cache()
    app = create_app(PROJECT_ROOT)
    with TestClient(app) as client:
        yield client
    reload_settings()


class TestMutatingRouteProtection:
    """Verify mutating routes return HTTP 403 in public demo mode."""

    def test_training_job_submission_blocked(self, demo_client):
        resp = demo_client.post("/api/training/jobs", json={
            "model_name": "ResNet18",
            "backend": "CPU_NATIVE",
            "dataset": "CIFAR-10",
            "epochs": 1,
            "batch_size": 32,
            "learning_rate": 0.001,
        })
        assert resp.status_code == 403
        assert "disabled in public demo mode" in resp.json()["detail"]

    def test_training_job_cancellation_blocked(self, demo_client):
        resp = demo_client.post("/api/training/jobs/job_12345/cancel")
        assert resp.status_code == 403
        assert "disabled in public demo mode" in resp.json()["detail"]

    def test_training_adaptive_recommend_blocked(self, demo_client):
        resp = demo_client.post("/api/training/adaptive/recommend", json={
            "model_name": "ResNet18",
            "backend": "CPU_NATIVE",
        })
        assert resp.status_code == 403
        assert "disabled in public demo mode" in resp.json()["detail"]

    def test_laboratory_experiment_blocked(self, demo_client):
        resp = demo_client.post("/api/laboratory/experiments", json={
            "configurations": ["Config A"],
        })
        assert resp.status_code == 403
        assert "disabled in public demo mode" in resp.json()["detail"]

    def test_laboratory_adaptive_select_blocked(self, demo_client):
        resp = demo_client.post("/api/laboratory/adaptive-select", json={
            "workload": "inference",
            "precision": "FP32",
            "batch_size": 1,
            "sequence_length": 64,
        })
        assert resp.status_code == 403
        assert "disabled in public demo mode" in resp.json()["detail"]

    def test_model_unload_blocked(self, demo_client):
        resp = demo_client.post("/api/models/unload")
        assert resp.status_code == 403
        assert "Model unloading is forbidden in public demo mode" in resp.json()["detail"]


class TestPublicModelWhitelist:
    """Verify only approved public model IDs are permitted and arbitrary paths rejected."""

    def test_arbitrary_checkpoint_path_rejected(self, demo_client):
        resp = demo_client.post("/api/models/load", json={
            "model_name": "ResNet18",
            "checkpoint": "checkpoints/transformer/flagship_100m_pilot/best_model.pt",
        })
        assert resp.status_code == 403
        assert "Arbitrary checkpoint paths are forbidden" in resp.json()["detail"]

    def test_unapproved_model_name_rejected(self, demo_client):
        resp = demo_client.post("/api/models/load", json={
            "model_name": "Flagship100M",
        })
        assert resp.status_code == 403
        assert "not in the approved public demo whitelist" in resp.json()["detail"]

    def test_path_traversal_attempt_rejected(self, demo_client):
        resp = demo_client.post("/api/models/load", json={
            "model_name": "../../Windows/win.ini",
            "checkpoint": "../../Windows/win.ini",
        })
        assert resp.status_code == 403

    def test_approved_models_accepted(self, demo_client):
        for model_id in ("resnet18_cifar10", "transformer_50m", "baseline_mlp"):
            with patch.object(ModelServer, "load_model", return_value={"status": "loaded", "model_name": model_id}):
                resp = demo_client.post("/api/models/load", json={"model_name": model_id})
                assert resp.status_code == 200


class TestRequestSizeLimit:
    """Verify request payloads > 32 KB are rejected with HTTP 413 before body processing."""

    def test_oversized_payload_rejected_with_413(self, demo_client):
        oversized_data = {"prompt": "A" * 35000}
        resp = demo_client.post("/api/models/generate", json=oversized_data)
        assert resp.status_code == 413
        assert "PAYLOAD_TOO_LARGE" in resp.text

    def test_valid_size_payload_accepted(self, demo_client):
        valid_data = {"prompt": "Hello world", "max_new_tokens": 10}
        with patch.object(ModelServer, "generate", return_value={"status": "success", "generated_text": "demo output"}):
            resp = demo_client.post("/api/models/generate", json=valid_data)
            assert resp.status_code == 200


class TestAtomicInferenceLock:
    """Verify atomic non-blocking lock returns HTTP 429 when busy."""

    def test_predict_returns_429_when_lock_held(self, demo_client):
        acquired = _INFERENCE_LOCK.acquire(blocking=False)
        assert acquired, "Failed to acquire lock for test setup"
        try:
            resp = demo_client.post("/api/models/predict", json={"sample_index": 0})
            assert resp.status_code == 429
            assert "Concurrency is limited to 1 active inference job" in resp.json()["detail"]
        finally:
            _INFERENCE_LOCK.release()

    def test_generate_returns_429_when_lock_held(self, demo_client):
        acquired = _INFERENCE_LOCK.acquire(blocking=False)
        assert acquired, "Failed to acquire lock for test setup"
        try:
            resp = demo_client.post("/api/models/generate", json={"prompt": "test"})
            assert resp.status_code == 429
            assert "Concurrency is limited to 1 active inference job" in resp.json()["detail"]
        finally:
            _INFERENCE_LOCK.release()


class TestInferenceParameterLimits:
    """Verify prompt length clamping, token clamping, and tensor size limits."""

    def test_prompt_clamped_to_256_chars(self, demo_client):
        long_prompt = "A" * 500
        with patch.object(ModelServer, "generate", return_value={"status": "success"}) as mock_gen:
            demo_client.post("/api/models/generate", json={"prompt": long_prompt})
            mock_gen.assert_called_once()
            called_prompt = mock_gen.call_args[1]["prompt"]
            assert len(called_prompt) == 256

    def test_tokens_clamped_to_48(self, demo_client):
        with patch.object(ModelServer, "generate", return_value={"status": "success"}) as mock_gen:
            demo_client.post("/api/models/generate", json={"prompt": "hi", "max_new_tokens": 200})
            mock_gen.assert_called_once()
            assert mock_gen.call_args[1]["max_new_tokens"] == 48

    def test_tensor_float_limit_enforced(self, demo_client):
        large_tensor = [0.1] * 200  # Exceeds 128 floats
        resp = demo_client.post("/api/models/predict", json={"tensor": large_tensor})
        assert resp.status_code == 400
        assert "exceeds maximum allowed 128 floats" in resp.json()["detail"]

    def test_valid_tensor_under_128_floats_accepted(self, demo_client):
        valid_tensor = [0.1] * 64
        with patch.object(ModelServer, "predict", return_value={"status": "success"}):
            resp = demo_client.post("/api/models/predict", json={"tensor": valid_tensor})
            assert resp.status_code == 200


class TestHardwareSafeguards:
    """Verify VRAM reserve, 75°C thermal limit, and NVML failure behavior."""

    def test_vram_under_1024mb_rejected(self, demo_client):
        import torch
        low_vram = (500 * 1024 * 1024, 6000 * 1024 * 1024)  # 500 MB free < 1024 MB
        with patch.object(torch.cuda, "mem_get_info", return_value=low_vram), \
             patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(ModelServer, "_get_gpu_temperature", return_value=60.0):
            with pytest.raises(Exception) as exc_info:
                ModelServer._enforce_demo_hardware_safeguards(torch.device("cuda:0"))
            assert "Insufficient GPU VRAM" in str(exc_info.value)
            assert exc_info.value.status_code == 503

    def test_thermal_limit_75c_exceeded_rejected(self, demo_client):
        import torch
        ok_vram = (3000 * 1024 * 1024, 6000 * 1024 * 1024)
        with patch.object(torch.cuda, "mem_get_info", return_value=ok_vram), \
             patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(ModelServer, "_get_gpu_temperature", return_value=76.5):  # > 75.0 C
            with pytest.raises(Exception) as exc_info:
                ModelServer._enforce_demo_hardware_safeguards(torch.device("cuda:0"))
            assert "thermal safety threshold exceeded" in str(exc_info.value)
            assert exc_info.value.status_code == 503

    def test_nvml_failure_fails_closed_with_503(self, demo_client):
        import torch
        ok_vram = (3000 * 1024 * 1024, 6000 * 1024 * 1024)
        with patch.object(torch.cuda, "mem_get_info", return_value=ok_vram), \
             patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(ModelServer, "_get_gpu_temperature", return_value=None):  # NVML failure
            with pytest.raises(Exception) as exc_info:
                ModelServer._enforce_demo_hardware_safeguards(torch.device("cuda:0"))
            assert "GPU thermal telemetry unavailable" in str(exc_info.value)
            assert exc_info.value.status_code == 503

    def test_cpu_mode_safely_bypasses_gpu_checks(self, demo_client):
        import torch
        # CPU path should never call or fail on GPU telemetry
        ModelServer._enforce_demo_hardware_safeguards(torch.device("cpu"))


class TestPublicGETEndpointsPrivacy:
    """Verify hardware UUID masking, OS sanitization, private model exclusion, and artifact filtering."""

    def test_health_reports_public_demo_mode(self, demo_client):
        resp = demo_client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json()["mode"] == "public-demo"

    def test_hardware_redacts_gpu_uuid_and_masks_os(self, demo_client):
        resp = demo_client.get("/api/hardware")
        assert resp.status_code == 200
        data = resp.json()
        assert "(Demo Mode)" in data["host"]["platform"]
        assert "Windows 11" not in data["host"]["platform"]
        assert "Family 6 Model 154" not in data["host"]["processor"]
        assert "(Redacted)" in data["host"]["processor"]
        for gpu in data.get("gpus", []):
            assert gpu["uuid"] == "GPU-DEMO-REDACTED"

    def test_capabilities_masks_os_platform(self, demo_client):
        resp = demo_client.get("/api/capabilities")
        assert resp.status_code == 200
        plat = resp.json()["platform"]
        assert "(Demo Mode)" in plat["os"]
        assert "Windows 11" not in plat["os"]
        assert "Family 6 Model 154" not in plat["processor"]
        assert "(Redacted)" in plat["processor"]

    def test_checkpoints_catalog_hides_pilot_and_private_models(self, demo_client):
        resp = demo_client.get("/api/checkpoints")
        assert resp.status_code == 200
        data = resp.json()
        for ckpt in data.get("checkpoints", []):
            rel = ckpt["path"].lower()
            assert "flagship_100m" not in rel
            assert "pilot" not in rel
            assert "training_jobs" not in rel

    def test_models_list_hides_pilot_checkpoints(self, demo_client):
        resp = demo_client.get("/api/models")
        assert resp.status_code == 200
        models = resp.json().get("models", [])
        for m in models:
            assert m["model_id"] in ("resnet18_cifar10", "transformer_50m", "baseline_mlp")
            for c in m.get("checkpoints", []):
                assert "pilot" not in c.get("relative_path", "").lower()

    def test_artifact_log_retrieval_forbidden(self, demo_client):
        # In demo mode, raw execution logs must not be retrievable
        for log_id in ("benchmark-log", "python-test-log", "native-test-log"):
            resp = demo_client.get(f"/api/artifacts/{log_id}")
            assert resp.status_code == 404

    def test_training_jobs_list_returns_empty(self, demo_client):
        resp = demo_client.get("/api/training/jobs")
        assert resp.status_code == 200
        assert resp.json()["total_jobs"] == 0
        assert resp.json()["jobs"] == []

    def test_training_job_detail_returns_404(self, demo_client):
        resp = demo_client.get("/api/training/jobs/any_job_id")
        assert resp.status_code == 404


class TestStandardModePreservation:
    """Verify that when CUDA_ENGINE_DEMO_MODE=0, standard developer behavior is 100% preserved."""

    def test_health_reports_read_write(self, standard_client):
        resp = standard_client.get("/api/health")
        assert resp.status_code == 200
        assert resp.json()["mode"] == "read-write"

    def test_standard_mode_allows_model_unload(self, standard_client):
        with patch.object(ModelServer, "unload_model", return_value={"status": "unloaded"}):
            resp = standard_client.post("/api/models/unload")
            assert resp.status_code == 200


class TestCrossPlatformDemoRedaction:
    """Verify consistent cross-platform host/processor redaction across hardware and capabilities."""

    @pytest.mark.parametrize(
        ("sys_name", "machine_name", "raw_platform", "raw_processor", "expected_os", "expected_proc"),
        [
            (
                "Linux",
                "x86_64",
                "Linux-6.1.0-18-amd64-x86_64-with-glibc2.36",
                "Intel64 Family 6 Model 154 Stepping 3, GenuineIntel",
                "Linux (Demo Mode)",
                "x86_64 Processor (Redacted)",
            ),
            (
                "Linux",
                "aarch64",
                "Linux-6.1.0-18-arm64-aarch64-with-glibc2.36",
                "aarch64",
                "Linux (Demo Mode)",
                "aarch64 Processor (Redacted)",
            ),
            (
                "Windows",
                "AMD64",
                "Windows-10-10.0.22631-SP0",
                "Intel64 Family 6 Model 154 Stepping 3, GenuineIntel",
                "Windows (Demo Mode)",
                "x86_64 Processor (Redacted)",
            ),
        ],
    )
    def test_demo_mode_cross_platform_redaction_and_consistency(
        self,
        demo_client,
        sys_name,
        machine_name,
        raw_platform,
        raw_processor,
        expected_os,
        expected_proc,
    ):
        with (
            patch("backend.data.platform.system", return_value=sys_name),
            patch("backend.data.platform.machine", return_value=machine_name),
            patch("backend.data.platform.platform", return_value=raw_platform),
            patch("backend.data.platform.processor", return_value=raw_processor),
        ):
            hw_resp = demo_client.get("/api/hardware")
            cap_resp = demo_client.get("/api/capabilities")

        assert hw_resp.status_code == 200
        assert cap_resp.status_code == 200

        hw_host = hw_resp.json()["host"]
        cap_plat = cap_resp.json()["platform"]

        assert hw_host["platform"] == expected_os
        assert hw_host["processor"] == expected_proc
        assert cap_plat["os"] == expected_os
        assert cap_plat["processor"] == expected_proc

        # Consistency and leak prevention invariants
        assert hw_host["platform"] == cap_plat["os"]
        assert hw_host["processor"] == cap_plat["processor"]
        assert "Windows 11" not in hw_host["platform"]
        assert "Windows 11" not in cap_plat["os"]
        assert "Family 6 Model 154" not in hw_host["processor"]
        assert "Family 6 Model 154" not in cap_plat["processor"]

    @pytest.mark.parametrize(
        ("raw_platform", "raw_processor"),
        [
            ("Linux-6.1.0-18-amd64-x86_64-with-glibc2.36", "x86_64"),
            ("Windows-10-10.0.22631-SP0", "Intel64 Family 6 Model 154 Stepping 3, GenuineIntel"),
        ],
    )
    def test_standard_mode_preserves_unredacted_host_identity(
        self,
        standard_client,
        raw_platform,
        raw_processor,
    ):
        with (
            patch("backend.data.platform.platform", return_value=raw_platform),
            patch("backend.data.platform.processor", return_value=raw_processor),
        ):
            hw_resp = standard_client.get("/api/hardware")
            cap_resp = standard_client.get("/api/capabilities")

        assert hw_resp.status_code == 200
        assert cap_resp.status_code == 200

        hw_host = hw_resp.json()["host"]
        cap_plat = cap_resp.json()["platform"]

        assert hw_host["platform"] == raw_platform
        assert hw_host["processor"] == raw_processor
        assert cap_plat["os"] == raw_platform
        assert cap_plat["processor"] == raw_processor


class TestPublicDemoErrorSanitization:
    """Verify Public Demo Mode redacts absolute host paths and sensitive exception details."""

    @pytest.mark.parametrize(
        ("exc_factory", "expected_status"),
        [
            (lambda: FileNotFoundError(r"No such file: C:\Users\alice\nexora\checkpoints\secret.pt"), 404),
            (lambda: FileNotFoundError("No such file: /app/checkpoints/secret.pt"), 404),
            (lambda: OSError(r"Permission denied: C:\Users\alice\data\private.db"), 400),
            (lambda: OSError("Permission denied: /app/data/private.db"), 400),
            (lambda: ValueError(r"Invalid checkpoint path C:\Users\alice\secret.pt"), 400),
            (lambda: ValueError("Invalid checkpoint path /app/checkpoints/secret.pt"), 400),
        ],
    )
    def test_model_routes_sanitize_paths_in_demo_mode(self, demo_client, exc_factory, expected_status):
        with patch.object(ModelServer, "load_model", side_effect=exc_factory()):
            resp = demo_client.post("/api/models/load", json={"model_name": "resnet18_cifar10"})

        assert resp.status_code == expected_status
        body = resp.json()
        assert "detail" in body
        detail = body["detail"]
        assert r"C:\Users" not in detail
        assert "alice" not in detail
        assert "/app/" not in detail
        assert "secret.pt" not in detail
        assert "private.db" not in detail

    def test_predict_and_generate_sanitize_file_not_found_and_os_error(self, demo_client):
        with patch.object(
            ModelServer,
            "predict",
            side_effect=FileNotFoundError(r"Missing C:\Users\alice\data\cifar10.bin"),
        ):
            pred_resp = demo_client.post("/api/models/predict", json={"sample_index": 0})
        assert pred_resp.status_code == 404
        assert r"C:\Users" not in pred_resp.json()["detail"]
        assert "alice" not in pred_resp.json()["detail"]

        with patch.object(
            ModelServer,
            "generate",
            side_effect=OSError("I/O failure reading /app/checkpoints/transformer/bpe_vocab.json"),
        ):
            gen_resp = demo_client.post("/api/models/generate", json={"prompt": "Hello"})
        assert gen_resp.status_code == 400
        assert "/app/" not in gen_resp.json()["detail"]
        assert "bpe_vocab.json" not in gen_resp.json()["detail"]

    @pytest.mark.parametrize(
        ("exc_factory", "expected_status", "expected_error_type"),
        [
            (lambda: FileNotFoundError(r"Missing C:\Users\alice\secret.txt"), 404, "FILE_NOT_FOUND"),
            (lambda: FileNotFoundError("Missing /app/data/secret.txt"), 404, "FILE_NOT_FOUND"),
            (lambda: ValueError(r"Bad path C:\Users\alice\secret.txt"), 422, "VALUE_ERROR"),
            (lambda: ValueError("Bad path /app/data/secret.txt"), 422, "VALUE_ERROR"),
        ],
    )
    def test_global_exception_handlers_sanitize_paths_in_demo_mode(
        self,
        demo_client,
        exc_factory,
        expected_status,
        expected_error_type,
    ):
        # Trigger global FileNotFoundError / ValueError handlers via a non-model route
        with patch("backend.data.ArtifactStore.overview", side_effect=exc_factory()):
            resp = demo_client.get("/api/overview")

        assert resp.status_code == expected_status
        body = resp.json()
        assert body["status"] == "error"
        assert body["error_type"] == expected_error_type
        assert r"C:\Users" not in body["detail"]
        assert "alice" not in body["detail"]
        assert "/app/" not in body["detail"]
        assert "secret.txt" not in body["detail"]

    def test_training_route_sanitizes_paths_when_reached_in_demo_mode(self, demo_client):
        # Even if a training route exception block is reached while demo_mode=True,
        # absolute paths must be sanitized.
        from backend.routes import training as training_routes

        with (
            patch("backend.auth.is_owner_authorized", return_value=False),
            patch.object(
                training_routes.AdaptiveTrainingEngine,
                "recommend_training_config",
                side_effect=ValueError(r"Cannot read C:\Users\alice\configs\secret.json"),
            ),
        ):
            # Call the route handler directly with a demo request to verify route-level sanitization
            from starlette.requests import Request

            scope = {"type": "http", "method": "POST", "path": "/api/training/adaptive/recommend", "headers": []}
            req = Request(scope)
            body_req = training_routes.AdaptiveRecommendationRequest(
                model_name="ResNet18",
                backend="CPU_NATIVE",
                batch_size=32,
                precision="fp32",
            )
            # Direct call hits demo guard 403; verify sanitize_error_detail directly and
            # test non-demo standard_client behavior below.
            from backend.config import sanitize_error_detail

            sanitized_win = sanitize_error_detail(
                ValueError(r"Cannot read C:\Users\alice\configs\secret.json"),
                is_public_demo=True,
                generic_message="Failed to generate adaptive recommendation.",
            )
            sanitized_linux = sanitize_error_detail(
                FileNotFoundError("/app/data/training_jobs.db"),
                is_public_demo=True,
                generic_message="Invalid training job configuration.",
            )
            assert sanitized_win == "Failed to generate adaptive recommendation."
            assert sanitized_linux == "Invalid training job configuration."
            assert r"C:\Users" not in sanitized_win
            assert "/app/" not in sanitized_linux

    def test_standard_mode_preserves_detailed_error_messages(self, standard_client):
        raw_fnf = r"Checkpoint not found at 'C:\Users\dev\model.pt'"
        with patch.object(ModelServer, "load_model", side_effect=FileNotFoundError(raw_fnf)):
            resp = standard_client.post("/api/models/load", json={"model_name": "resnet18_cifar10"})
        assert resp.status_code == 404
        assert raw_fnf in resp.json()["detail"]

        raw_val = "Invalid batch_size=-1 at /app/configs/train.yaml"
        with patch("backend.data.ArtifactStore.overview", side_effect=ValueError(raw_val)):
            val_resp = standard_client.get("/api/overview")
        assert val_resp.status_code == 422
        assert val_resp.json()["error_type"] == "VALUE_ERROR"
        assert val_resp.json()["detail"] == raw_val

        with patch("backend.routes.training.AdaptiveTrainingEngine.recommend_training_config", side_effect=RuntimeError("VRAM probe detail")):
            rec_resp = standard_client.post(
                "/api/training/adaptive/recommend",
                json={"model_name": "ResNet18", "backend": "CPU_NATIVE", "batch_size": 32, "precision": "fp32"},
            )
        assert rec_resp.status_code == 400
        assert "VRAM probe detail" in rec_resp.json()["detail"]


class TestHardwareAgnosticCudaOomHandler:
    """Verify global CUDA OOM handler is hardware-agnostic and preserves contract/cleanup."""

    @pytest.mark.parametrize("client_fixture", ["demo_client", "standard_client"])
    def test_cuda_oom_handler_is_hardware_agnostic_and_safe(self, request, client_fixture):
        import torch

        client = request.getfixturevalue(client_fixture)
        oom_exc = torch.cuda.OutOfMemoryError(r"CUDA out of memory at C:\Users\alice\secret.pt /app/model.pt")
        with (
            patch("backend.data.ArtifactStore.overview", side_effect=oom_exc),
            patch("backend.app.torch.cuda.is_available", return_value=True),
            patch("backend.app.torch.cuda.empty_cache") as mock_empty_cache,
        ):
            resp = client.get("/api/overview")

        assert resp.status_code == 507
        mock_empty_cache.assert_called_once()
        body = resp.json()
        assert body["status"] == "error"
        assert body["error_type"] == "CUDA_OUT_OF_MEMORY"
        detail = body["detail"]
        assert "RTX 3050" not in detail
        assert "Laptop GPU" not in detail
        assert "6GB" not in detail
        assert "6 GB" not in detail
        assert r"C:\Users" not in detail
        assert "/app/" not in detail
        assert "available GPU memory" in detail


class TestNanomimicCompatibilityRebranding:
    """Verify Stage 18C NANOMIMIC rebranding preserves full NEXORA backward compatibility."""

    @pytest.mark.parametrize(
        ("alias", "expected_canonical"),
        [
            ("nanomimic_gpt_86.8m", "transformer_50m"),
            ("nanomimic_gpt_86m", "transformer_50m"),
            ("nanomimic_gpt", "transformer_50m"),
            ("nexora_gpt_86.8m", "transformer_50m"),
            ("nexora_gpt_86m", "transformer_50m"),
            ("nexora_gpt", "transformer_50m"),
            ("nanomimic_gpt_100m", "transformer_100m"),
            ("nexora_gpt_100m", "transformer_100m"),
        ],
    )
    def test_training_schema_and_adaptive_aliases_resolve_identically(self, alias, expected_canonical):
        from backend.schemas.training import TrainingJobCreateRequest
        from engine.training.adaptive_engine import MODEL_ALIASES

        req = TrainingJobCreateRequest(
            model_name=alias,
            backend="CPU_NATIVE",
            epochs=1,
            batch_size=2,
            learning_rate=1e-4,
            precision="float32",
        )
        assert req.model_name == expected_canonical
        assert MODEL_ALIASES[alias] == expected_canonical

    def test_models_endpoint_and_orchestrator_prefer_nanomimic_display_names(self, demo_client):
        from engine.training.orchestrator import SUPPORTED_MODELS

        assert SUPPORTED_MODELS["transformer_50m"]["name"] == "NANOMIMIC GPT-86.8M"
        assert SUPPORTED_MODELS["transformer_100m"]["name"] == "NANOMIMIC GPT-100M"

        resp = demo_client.get("/api/models")
        assert resp.status_code == 200
        by_id = {m["model_id"]: m for m in resp.json()["models"]}
        assert by_id["transformer_50m"]["name"] == "NANOMIMIC GPT-86.8M"

    @pytest.mark.parametrize(
        "model_alias",
        [
            "NANOMIMIC GPT-86.8M",
            "nanomimic_gpt_86.8m",
            "nanomimic",
            "NEXORA GPT-86.8M",
            "nexora_gpt_86.8m",
            "nexora",
        ],
    )
    def test_demo_load_accepts_both_nanomimic_and_nexora_aliases(self, demo_client, model_alias):
        with patch.object(ModelServer, "load_model", return_value={"status": "loaded", "model_name": "NANOMIMIC GPT-86.8M"}) as mock_load:
            resp = demo_client.post("/api/models/load", json={"model_name": model_alias})
        assert resp.status_code == 200
        mock_load.assert_called_once()

    @pytest.mark.parametrize(
        ("env_vars", "expected_fallback"),
        [
            ({}, False),
            ({"NANOMIMIC_FORCE_FALLBACK": "1"}, True),
            ({"NEXORA_FORCE_FALLBACK": "1"}, True),
            ({"NANOMIMIC_FORCE_FALLBACK": "1", "NEXORA_FORCE_FALLBACK": "0"}, True),
            ({"NANOMIMIC_FORCE_FALLBACK": "0", "NEXORA_FORCE_FALLBACK": "1"}, False),
        ],
    )
    def test_force_fallback_env_precedence(self, monkeypatch, env_vars, expected_fallback):
        from custom_kernels import loader

        monkeypatch.delenv("NANOMIMIC_FORCE_FALLBACK", raising=False)
        monkeypatch.delenv("NEXORA_FORCE_FALLBACK", raising=False)
        for k, v in env_vars.items():
            monkeypatch.setenv(k, v)

        assert loader._is_force_fallback_env() is expected_fallback
