# NANOMIMIC — CUDA GPU Acceleration Engine

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render%20Public%20Sandbox-10B981?logo=render&logoColor=white)](https://nexora-gpu-acceleration-engine.onrender.com/)
[![CUDA](https://img.shields.io/badge/CUDA-12.4%20%7C%2013.4-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![C++17](https://img.shields.io/badge/C++-17%20(MSVC%2014.38)-00599C?logo=cplusplus&logoColor=white)](https://visualstudio.microsoft.com/)
[![Python](https://img.shields.io/badge/Python-3.11.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18%20(TypeScript)-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Docker](https://img.shields.io/badge/Docker-Multi--Stage%20Non--Root-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Weights License: CC BY 4.0](https://img.shields.io/badge/Model%20Weights-CC%20BY%204.0-lightgrey.svg)](MODEL_CARD.md)

**NANOMIMIC** (`v1.2.0`, formerly NEXORA) is an end-to-end GPU acceleration engine, adaptive deep-learning training orchestrator, and real-time hardware observability platform engineered for **NVIDIA Ampere (SM 8.0+ / SM 8.6)** GPUs. It pairs bare-metal CUDA C++ kernels—tiled shared-memory GEMM, warp-level FP16 WMMA Tensor Core intrinsics, and fused Bias+GELU epilogues—with a custom PyTorch autograd bridge, a single-server FastAPI backend hardened for public demonstrations, and a React 18 TypeScript observability dashboard.

---

## 1. Live Demo & Repository Links

| Resource | Endpoint / Location | Notes |
| :--- | :--- | :--- |
| **Live Production Web App** | https://nexora-gpu-acceleration-engine.onrender.com/ | Hosted on Render Free tier in **hardened Public Demo / CPU Fallback mode** |
| **GitHub Repository** | https://github.com/lethalchrist07/CUDA-GPU-Acceleration-Engine | Branch `main`, multi-stage Docker Blueprint (`render.yaml`) |
| **Model Card & Provenance** | [MODEL_CARD.md](MODEL_CARD.md) | Training lineage, metrics, and CC BY 4.0 weight terms |
| **Authorship Declaration** | [CONTRIBUTOR_SOLE_AUTHOR_DECLARATION.md](CONTRIBUTOR_SOLE_AUTHOR_DECLARATION.md) | Repository engineering provenance and sole-author record |

> [!NOTE]
> The live Render deployment intentionally runs with `CUDA_ENGINE_DEMO_MODE=1`, `CUDA_ENGINE_DEVICE=cpu`, and `NEXORA_FORCE_FALLBACK=1` on Render's Free Docker tier. Telemetry, verified benchmark records, kernel configurations, and whitelisted demo inference endpoints remain interactive, while GPU-mutating training and laboratory mutations fail closed with HTTP `403` / `503`.

---

## 2. Project Overview & Engineering Objectives

Modern GPU engineering requires connecting low-level kernel efficiency with safe, observable runtime orchestration:

1. **Custom CUDA C++ Kernel Design:** Implement shared-memory tiled GEMM, FP16 WMMA Tensor Core matmul (`wmma::mma_sync`), and single-pass fused Bias+GELU epilogue kernels with PyTorch `torch.autograd.Function` bindings ([custom_kernels/autograd.py](custom_kernels/autograd.py)).
2. **Evidence-Based Adaptive Execution:** Dynamically route workloads between PyTorch native SDPA / cuBLASLt epilogue fusion and custom CUDA kernels depending on operational phase (forward inference vs. gradient backward pass).
3. **Safe Single-GPU Orchestration:** Enforce strict GPU mutual-exclusion locking, SQLite job persistence, cooperative step-bounded cancellation, and live NVML thermal safeguards ($75^\circ\text{C}$ warning and public-demo temperature limit, $82^\circ\text{C}$ default critical cutoff).
4. **Production-Hardened Public Serving:** Serve the compiled React SPA and FastAPI API from a single hardened process featuring fail-closed demo/container detection, `HttpOnly`/`Secure`/`SameSite=Lax` signed owner sessions, CSRF origin validation, proxy-aware rate limiting, and non-root multi-stage Docker packaging.

---

## 3. Key Implemented Features

- **Bare-Metal CUDA & Tensor Core Kernels:**
  - **Shared-Memory Tiled FP32 SGEMM:** Block tiling in on-chip SRAM with `__syncthreads()` synchronization—separating the standalone $16 \times 16$ C++ benchmark kernel (`src/matmul.cu`, $2048 \times 2048$ in `23.05 ms`, `745.39 GFLOPS`, **`116.75×` kernel speedup** and **`89.91×` end-to-end speedup** vs. a single-threaded C++ CPU baseline) from the separate $32 \times 32$ tiled SGEMM kernel (`custom_kernels/csrc/cuda/matmul_tiled.cu`) bound to the PyTorch C++/CUDA extension.
  - **FP16 WMMA Tensor Core Acceleration & Autograd:** Warp-level `nvcuda::wmma` $16 \times 16 \times 16$ matrix multiply-accumulate operations with FP32 register accumulation (`custom_kernels/csrc/cuda/matmul_wmma.cu`), achieving up to **`4.854 TFLOPS`** at $1024 \times 1024$ (measured separately from PyTorch AMP/cuBLAS). Exposes forward-only `custom_kernels.matmul_wmma` separately from the PyTorch `torch.autograd.Function` wrapper `custom_kernels.autograd.matmul_wmma` ([custom_kernels/autograd.py](custom_kernels/autograd.py)), whose backward pass computes input gradients (`dL/dA = grad_output @ B^T`, `dL/dB = A^T @ grad_output`) using two WMMA operations.
  - **Fused Bias + GELU Epilogue:** Single-pass global memory write eliminating intermediate activation round-trips (`44.49 ms` step time and `489.83 MB` peak VRAM in Config C).
- **Adaptive Execution Engine:** Automatically selects cuBLASLt epilogue-fused execution during training backward passes and custom CUDA / native SDPA kernels for inference.
- **AI Training Studio & Model Registry:** Tracks 7 architectures (`transformer_1m`, `transformer_25m`, `transformer_50m`, `transformer_100m`, `resnet18`, `cifar10_mlp`, `baseline_mlp`) backed by SQLite (`data/training_jobs.db`), atomic `.pt` checkpoint serialization, and truthful training-completeness flags (`is_partially_trained`).
- **4-Way Comparative Training Laboratory (Configs A–D):** Benchmarks Standard PyTorch FP32 (Config A), Optimized PyTorch SDPA + AMP (Config B), Optimized PyTorch + Custom CUDA Fused Bias+GELU (Config C), and Adaptive Engine cuBLASLt (Config D).
- **Live Hardware Telemetry & Thermal Guardrails:** NVML polling with automatic fallback reporting SM load, VRAM allocation, board power, and GPU temperature.
- **Enterprise Web Security & Deployment Controls:**
  - Fail-closed `CUDA_ENGINE_DEMO_MODE=1` when bound to non-loopback hosts (`0.0.0.0`, `::`) or container/cloud runtimes (Render, Kubernetes, `/.dockerenv`).
  - Owner authentication via HMAC-SHA256 `HttpOnly` session cookies (`CUDA_ENGINE_SESSION_SECRET` + `CUDA_ENGINE_OWNER_KEY`, failing closed with HTTP `503` when unset), CSRF token + `Sec-Fetch-Site` + pre-strip CR/LF `Host`/`Origin`/`Referer` checks, and `429` login lockout.
  - Non-root multi-stage [Dockerfile](Dockerfile) (`USER nexora`, `--workers 1`, graceful `exec uvicorn` `SIGTERM` handling) and [render.yaml](render.yaml) Blueprint.

---

## 4. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **GPU & Native Compute** | NVIDIA CUDA Toolkit 12.4 / 13.4, C++17 (MSVC 14.38), Shared-Memory Tiled GEMM, FP16 WMMA Tensor Cores, cuBLASLt |
| **Deep Learning Runtime** | Python 3.11.9, PyTorch 2.6.0 (`cu124` on local Windows GPU / CPU wheel in container), Native SDPA, AMP FP16 |
| **Backend & Security** | FastAPI, Starlette, Pydantic v2, Uvicorn (`--workers 1`), SQLite, NVML (`nvidia-smi` fallback), HMAC-SHA256 Session Cookies & CSRF Middleware |
| **Frontend Dashboard** | React 18, TypeScript 5.7, Vite 6.1, Tailwind CSS 3.4, Recharts, Lucide Icons |
| **Packaging & Hosting** | Multi-stage Docker (`node:20-slim` → `python:3.11-slim`), Render Blueprint (`render.yaml`), Windows Batch & PowerShell Clean-Clone Launchers |
| **Verification** | Pytest, Starlette `TestClient`, TypeScript (`tsc --noEmit`), WSL Docker Engine 29.10, Google Search Console Verification & Sitemap |

---

## 5. System Architecture

```mermaid
graph TD
    subgraph UI ["Frontend SPA (React 18 + TypeScript + Vite + Tailwind CSS)"]
        Dashboard["Single-Server Web Dashboard (/)"]
        CmdCenter["1. GPU Command Center (Live Telemetry)"]
        Studio["2. AI Training Studio (Job Orchestrator)"]
        Registry["3. Model Registry & Checkpoints"]
        Inference["4. LLM & Vision Inference Playground"]
        Lab["5. CUDA Laboratory (Configs A-D)"]
        Dashboard --> CmdCenter & Studio & Registry & Inference & Lab
    end

    subgraph API ["FastAPI Daemon (backend/app.py · Uvicorn --workers 1)"]
        Security["Security Layer (Session Cookie, CSRF, CORS, Rate Limit, Demo Guard)"]
        RouterHub["REST & Static Asset Router (/api/* + SPA)"]
        Orchestrator["TrainingOrchestrator (SQLite JobStore + GPU Lock)"]
        ModelServer["ModelServer (In-Memory Cache + KV Generation)"]
        HWMonitor["HardwareMonitor (NVML + nvidia-smi Fallback)"]
        Security --> RouterHub --> Orchestrator & ModelServer & HWMonitor
    end

    subgraph Engine ["Compute & Acceleration Engine"]
        Adaptive["AdaptiveExecutionEngine"]
        CustomCUDA["Custom CUDA C++ Kernels (Tiled GEMM & WMMA FP16)"]
        FusedOps["Fused Epilogues (Bias + GELU / cuBLASLt)"]
        PyTorchNative["PyTorch Native SDPA & AMP FP16"]
        CPUFallback["CPU Fallback Mode (Container / Cloud Safe)"]
        Adaptive --> CustomCUDA & FusedOps & PyTorchNative & CPUFallback
    end

    subgraph Hardware ["Target Hardware"]
        GPU["NVIDIA GeForce RTX 3050 6GB Laptop GPU (Ampere SM 8.6, 20 SMs)"]
        CPU["Intel Core i5-13450HX (10 Cores, 16 Threads)"]
    end

    UI <== "Same-Origin Credentialed Fetch + /assets/*" ==> API
    API <== "In-Process Dispatch" ==> Engine
    Engine <== "CUDA Driver / Runtime API" ==> GPU
    Engine -. "Fallback Path" .-> CPU
```

---

## 6. CUDA / GPU Acceleration & Verified Benchmark Evidence

All measurements below are recorded from synchronized runs on **NVIDIA GeForce RTX 3050 6GB Laptop GPU (Ampere SM 8.6)** in local bare-metal mode.

### Dense GEMM Compute Scaling (20 Synchronized Runs after 5 Warm-Up Iterations)

| Matrix Dimension | Execution Engine | Mean Latency (ms) | Throughput (TFLOPS) | Speedup vs. CPU | Speedup vs. GPU FP32 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **$1024 \times 1024$** | CPU Single-Thread Ref (FP32) | 15.44 ms | 0.139 | 1.0x | — |
| | GPU Native cuBLAS (FP32) | 0.909 ms | 2.36 | 17.0x | 1.0x |
| | GPU Native AMP (FP16) | **0.549 ms** | **3.91** | **28.1x** | **1.65x** |
| **$2048 \times 2048$** | CPU Single-Thread Ref (FP32) | 327.17 ms | 0.053 | 1.0x | — |
| | GPU Native cuBLAS (FP32) | 13.163 ms | 1.31 | 24.9x | 1.0x |
| | GPU Native AMP (FP16) | **1.920 ms** | **8.95** | **170.4x** | **6.86x** |

Separately from the PyTorch AMP/cuBLAS table above:
- **Standalone $16 \times 16$ C++ FP32 Tiled SGEMM (`src/matmul.cu`):** Achieved `23.05 ms` kernel latency, `745.39 GFLOPS`, **`116.75×` kernel speedup**, and **`89.91×` end-to-end speedup** at $2048 \times 2048$ against the single-threaded C++ CPU baseline (distinct from the separate $32 \times 32$ tiled SGEMM kernel bound to the PyTorch extension).
- **Custom Warp-Level FP16 WMMA (`custom_kernels/csrc/cuda/matmul_wmma.cu`):** Achieved up to **`4.854 TFLOPS`** (`0.442 ms`) at $1024 \times 1024$ using `nvcuda::wmma` $16 \times 16 \times 16$ operations with FP32 register accumulation (measured independently from PyTorch cuBLAS `13.797 TFLOPS` at $1024 \times 1024$; custom WMMA outperforms PyTorch FP16 cuBLAS by `1.43×–1.79×` on smaller $128 \times 128$ and $256 \times 256$ matrices).

### Matched 4-Way Comparative Training Laboratory (Configs A–D)

Synchronized micro-transformer gradient step evaluation ($d = 768, L = 4, H = 12$, Batch Size `4`, Sequence Length `128`):

| Configuration | Architectural Pipeline | Step Latency (ms) | Throughput (tok/s) | Peak VRAM (MB) | Speedup vs. Config A |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Config A** | Standard PyTorch Baseline (FP32, Quadratic Attention) | 55.80 ms | 9,175.0 | 577.86 MB | 1.00x (Baseline) |
| **Config B** | Optimized PyTorch (Native SDPA + AMP FP16) | 46.21 ms | 11,080.2 | 578.36 MB | **1.21x** |
| **Config C** | Optimized PyTorch + Custom CUDA (Fused Bias+GELU) | **44.49 ms** | **11,509.1** | **489.83 MB** | **1.25x** |
| **Config D** | Adaptive Execution Engine (cuBLASLt Epilogue Fusion) | 46.34 ms | 11,049.9 | 633.46 MB | **1.20x** |

> [!TIP]
> **Config C** delivers both the lowest gradient step latency (**44.49 ms**, `11,509.1 tok/s`) and the smallest peak VRAM footprint (**489.83 MB**, saving **88.53 MB** vs. Config B) by eliminating intermediate activation allocations via fused epilogue kernels.

---

## 7. Adaptive Training & Model Management Capabilities

The orchestrator enforces GPU mutual exclusion, step-bounded runs, cooperative mid-epoch cancellation, SQLite job history tracking, and strict scientific provenance between certified models and exploratory pilots:

| Parameter / Metric | NANOMIMIC GPT-86.8M (Production Campaign) | NANOMIMIC GPT-100M (Preset Spec) | NANOMIMIC GPT-100M (Exploratory Pilot) |
| :--- | :--- | :--- | :--- |
| **Model Role** | Certified Pretrained Foundation Model | Full Flagship Architecture Target | Exploratory Smoke Verification (Internal Only) |
| **Exact Parameters** | **86,825,472** | **92,133,888** | **85,940,736** (pilot vocab subset) |
| **Transformer Geometry** | 12 Layers · 12 Heads · $d = 768$ · $d_{\text{ff}} = 3072$ | 12 Layers · 12 Heads · $d = 768$ · $d_{\text{ff}} = 3072$ | 12 Layers · 12 Heads · $d = 768$ · $d_{\text{ff}} = 3072$ |
| **Vocabulary / Context** | $V = 2048$ · $T = 256$ (Weight Tying) | $V = 8192$ · $T = 1024$ (Weight Tying) | $V = 512$ · $T = 128$ (Weight Tying) |
| **Training Steps & Tokens** | **12,208 steps** · **50,001,920 final tokens** (`49,149,952` @ best step 12,000) | — | **15 steps** · **11,520 tokens** (step 10 best: `7,936` total) |
| **Validation Quality** | Loss **1.9383** · Perplexity **6.95** (@ step 12,000) | — | Step 15 Train Loss **5.3174** · Step 10 Val Loss **5.6888** |
| **Latency & Peak VRAM** | **17.68–18.49 ms/token** · **343.64 MB** peak | Estimated ~20 ms/token · ~520 MB | **20.95 ms/token** (`47.7 tok/s`) · **342.1 MB** |
| **Distribution / Demo Flag** | Publicly authorized (`is_partially_trained: false`) | Architecture preset only | **Withheld from public demo** (`is_partially_trained: true`) |

---

## 8. Hardware Requirements & Supported Execution Modes

### System & Hardware Specifications

| Component | Minimum Specification | Certified Reference Workstation |
| :--- | :--- | :--- |
| **GPU** | NVIDIA Ampere SM 8.0+ (4 GB VRAM) — *optional in CPU Fallback* | **NVIDIA GeForce RTX 3050 6GB Laptop GPU (SM 8.6, 20 SMs)** |
| **CPU** | x86_64 Quad-Core CPU | **Intel Core i5-13450HX (10 Cores, 16 Threads)** |
| **System RAM** | 16 GB RAM (512 MB CPU-demo container floor) | **16 GB DDR5 4800 MHz** |
| **OS** | Windows 10/11 64-bit or Linux x86_64 | **Windows 11 Home 64-bit (Build 26100)** |
| **CUDA & Compiler** | CUDA 12.0+ / MSVC 19.38+ or GCC 11+ *(native kernels)* | **CUDA 12.4 runtime / 13.4 native · MSVC 14.38.33130 (C++17)** |
| **Runtimes** | Python 3.10–3.12 · Node.js 18+ & npm 9+ | **Python 3.11.9 · Node.js 20+ / npm 10+** |

### Supported Execution Modes

| Mode | Activation | Behavior |
| :--- | :--- | :--- |
| **1. Standard Local Mode** | Loopback host (`127.0.0.1`) outside containers with `CUDA_ENGINE_DEMO_MODE` unset or `0` | Full GPU training, kernel benchmarking, checkpoint loading, and UI control |
| **2. Hardened Public Demo Mode** | `CUDA_ENGINE_DEMO_MODE=1` (automatic fail-closed default on `0.0.0.0`, Render, Kubernetes, or Docker) | Enforces 32 KB payload limit, model whitelist (`resnet18_cifar10`, `transformer_50m`, `baseline_mlp`), 48-token cap, `force_rehash=true` block, and HTTP `403` on protected mutations unless Owner Mode session cookie + CSRF token are present |
| **3. CPU Fallback Mode** | `CUDA_ENGINE_DEVICE=cpu` & `NEXORA_FORCE_FALLBACK=1` | Runs single-server FastAPI + React SPA without GPU hardware (used on Render Free) |

---

## 9. Installation & Local Startup Instructions (Windows)

### A. Python & Frontend Setup

```powershell
# 1. Clone the repository and enter the project root
git clone https://github.com/lethalchrist07/CUDA-GPU-Acceleration-Engine.git
cd CUDA-GPU-Acceleration-Engine

# 2. Create and activate an isolated Python 3.11 virtual environment (or use Conda via environment.yml)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install Python dependencies (includes PyTorch 2.6.0+cu124)
pip install -r requirements.txt

# 4. Install frontend dependencies from the pinned lockfile
npm --prefix frontend ci
```

> [!NOTE]
> **Native CUDA Extension Compilation & Fallback Detection:** `custom_kernels` lazily JIT-compiles the C++/CUDA extension (`custom_kernels_cuda`) on first use via `torch.utils.cpp_extension.load` ([custom_kernels/loader.py](custom_kernels/loader.py)), automatically discovering the CUDA Toolkit and MSVC toolset and falling back cleanly to `FallbackCUDAKernelModule` when compilers or GPUs are absent. Python `3.12+` virtual environments may require explicitly installing `setuptools` before native extension compilation (`ninja` is optional; clean-clone verification compiled successfully via `setuptools` without `ninja`).

```powershell
# Inspect native backend status
.\.venv\Scripts\python.exe -c "import custom_kernels; print(custom_kernels.get_backend_status())"

# Run focused FP32 and WMMA autograd tests
.\.venv\Scripts\python.exe -m pytest tests/test_stage2_backward.py::TestMatmulAutograd -v
```

### B. One-Click Platform Launchers

```powershell
# Standard local developer mode (Batch or PowerShell)
.\start_platform.bat
.\start_platform.ps1

# Hardened Public Demo Sandbox mode (--workers 1, CUDA_ENGINE_DEMO_MODE=1)
.\start_public_demo.bat
```

On clean Windows clones (requires Node.js 18+ / `npm` on `PATH`), `start_platform.bat`, `start_platform.ps1`, and `start_public_demo.bat` automatically run `npm --prefix frontend ci` when `frontend/node_modules` is absent before building missing or incomplete `frontend/dist` assets.

### C. Manual Development Servers

```powershell
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --workers 1

# Terminal 2 — React/Vite Dev Server (http://127.0.0.1:5173)
npm --prefix frontend run dev
```

### D. Container Build & Local Verification (Docker)

```bash
docker build -t nexora-v1.2.0 .
docker run --rm -p 127.0.0.1:8000:8000 nexora-v1.2.0
```

### E. Security Environment Variables (`v1.2.0` Fail-Closed Defaults)

| Variable | Default / Container Value | Owner Mode Required | Purpose |
| :--- | :--- | :---: | :--- |
| `CUDA_ENGINE_DEMO_MODE` | `0` on loopback · **`1` on non-loopback / Render / Docker** | Optional | Enforces read-only public demo restrictions and fail-closed boundaries |
| `CUDA_ENGINE_OWNER_KEY` | `""` (empty) | **Yes** | Owner login credential for `POST /api/auth/session` (10-fail / 300s IP lockout; fails closed with `503` if empty) |
| `CUDA_ENGINE_SESSION_SECRET` | `""` (empty) | **Yes** | HMAC-SHA256 signing key for `HttpOnly` owner session cookies (fails closed with `503` if empty) |
| `CUDA_ENGINE_SESSION_COOKIE_SECURE` | `1` in Docker / Render (auto on trusted HTTPS proxy) | Recommended | Sets `Secure` attribute on session cookies over HTTPS |
| `CUDA_ENGINE_TRUST_CF_HEADERS` | `0` | Optional | Opt-in flag to trust `CF-Connecting-IP`; ignores spoofed headers by default |
| `WEB_CONCURRENCY` | `1` (`--workers 1`) | **Yes** | Required single-worker setting for in-memory session & rate-limit state |
| `CUDA_ENGINE_TRUSTED_HOSTS` | `127.0.0.1,localhost,testserver` | Optional | Host-header & CSRF trusted host validation |

Generate cryptographically strong secrets cleanly without hardcoding:

```powershell
.\.venv\Scripts\python.exe -c "import secrets; print('OWNER_KEY=' + secrets.token_urlsafe(32)); print('SESSION_SECRET=' + secrets.token_urlsafe(32))"
```

---

## 10. API & Application Usage

Interactive OpenAPI documentation is served at `/docs`. Key endpoints include:

| Domain | Endpoints | Access in Public Demo |
| :--- | :--- | :--- |
| **Health & Telemetry** | `GET /api/health`, `GET /api/hardware`, `GET /api/overview`, `GET /api/verification`, `GET /api/capabilities` | Public read-only (`200`) |
| **Benchmarks & Catalog** | `GET /api/benchmarks`, `GET /api/experiments`, `GET /api/checkpoints`, `GET /api/models`, `GET /api/models/evaluation` | Public read-only (`force_rehash=true` owner-only `403`) |
| **Owner Authentication** | `GET /api/auth/session`, `POST /api/auth/session`, `POST /api/auth/logout` | Cookie + CSRF (`503` if secrets unset) |
| **Inference & Serving** | `POST /api/models/load`, `POST /api/models/predict`, `POST /api/models/generate`, `POST /api/models/unload` | Whitelisted models public; `unload` & arbitrary checkpoints owner-only (`403`) |
| **Training Studio** | `GET /api/training/models`, `GET /api/training/jobs`, `POST /api/training/jobs`, `POST /api/training/jobs/{job_id}/cancel`, `POST /api/training/adaptive/recommend` | History read-only; job submission, cancel & adaptive mutations owner-only (`403`) |
| **CUDA Laboratory** | `GET /api/laboratory/configurations`, `GET /api/laboratory/cuda-benchmarks`, `POST /api/laboratory/experiments`, `POST /api/laboratory/adaptive-select` | Reads public; live benchmark/selection mutations owner-only (`403`) |
| **Crawler & SPA** | `GET /`, `GET /robots.txt`, `GET /sitemap.xml` | Public static serving (`text/html`, `text/plain`, `text/xml`) |

```bash
# Check deployment health and active mode
curl -s https://nexora-gpu-acceleration-engine.onrender.com/api/health

# Generate bounded text on the whitelisted public checkpoint
curl -X POST http://127.0.0.1:8000/api/models/generate \
  -H "Content-Type: application/json" \
  -d '{"model_name":"NEXORA GPT-86.8M","prompt":"The CUDA GPU architecture","max_new_tokens":32,"temperature":0.7,"top_p":0.9,"device":"cuda:0"}'
```

---

## 11. Testing & Verification Evidence

### Hardware & Core Platform Certification (RTX 3050 6GB Local Reference)

```text
End-to-End Acceptance Domains:      10 / 10 PASS (100.0%)
Performance & Stability Domains:    5 / 5 PASS (100.0%)
Cumulative Hardening Tests:         34 / 34 PASS (100.0%)
Total Repository Test Catalog:      787 Tests Collected
Measured VRAM Leakage:              0.0000 MB across all test batteries
Thermal Safety Boundary:            SAFE (Peak 59.09 C vs 75 C warning & demo limit / 82 C default cutoff)
```

### Security, Container, Launcher & Production Verification (`v1.2.0`)

- **Consolidated Security, API, Auth & Launcher Regression (`pytest`):** **`173 passed, 0 failed, 0 skipped`** across 12 suites (`test_session_auth_and_csrf.py`, `test_host_and_proxy_hardening.py`, `test_demo_mode_security.py`, `test_asgi_rate_limit_remediation.py`, `test_stage9d_rate_limiter_concurrency.py`, `test_stage8h_owner_mode.py`, `test_stage7c_acceptance.py`, `test_stage8d_remediation.py`, `test_stage8f_connectivity.py`, `test_stage8g_ngrok.py`, `test_single_server_deployment.py`, `test_stage30b_security_remediation.py`).
- **Frontend Build & Static Verification:** `tsc --noEmit` (`exit 0`), `vite build` (`2,232` modules built cleanly), `robots.txt` (`text/plain`), and `sitemap.xml` (`text/xml`) verified in local FastAPI `TestClient` (`68 passed`).
- **Docker Container Build & Runtime Check (WSL Docker Engine 29.10.1):** Multi-stage build succeeded cleanly (`frontend-builder` + `torch-2.6.0+cpu`), verified running as non-root `nexora` (`uid=1000`), `GET /api/health` (`200`), fail-closed login (`503`), anonymous `403` guards, and graceful `exec uvicorn` `SIGTERM` shutdown with exit code `0` (`1.81s`).
- **Clean-Clone Native CUDA & WMMA Autograd Verification:** Verified on a fresh GitHub `main` clone (`ae68803`, Python `3.11.9`, `PyTorch 2.6.0+cu124`, CUDA `13.4`, MSVC `14.38.33130`, RTX 3050 6GB `sm_86`) compiling `custom_kernels_cuda` with `is_native=True`, `is_fallback=False`, and **`11/11` passed** in `tests/test_stage2_backward.py::TestMatmulAutograd` (5 FP32 + all 6 WMMA FP16 gradient tests).
- **Live Render Verification:** Verified `https://nexora-gpu-acceleration-engine.onrender.com/` (`200`, Google HTML tag verified in Search Console), `/robots.txt` (`200 text/plain`), `/sitemap.xml` (`200 text/xml`, submitted with `Status: Success`), and `/api/health` (`200`).

```powershell
# Inspect native backend status
.\.venv\Scripts\python.exe -c "import custom_kernels; print(custom_kernels.get_backend_status())"

# Run focused FP32 and WMMA autograd tests
.\.venv\Scripts\python.exe -m pytest tests/test_stage2_backward.py::TestMatmulAutograd -v

# Run core security, auth, deployment & launcher tests
.\.venv\Scripts\python.exe -m pytest tests/test_session_auth_and_csrf.py tests/test_demo_mode_security.py tests/test_single_server_deployment.py tests/test_stage30b_security_remediation.py -v

# Run Milestone 9 E2E Acceptance Suite (local GPU hardware)
.\.venv\Scripts\python.exe -m pytest tests/test_milestone9_e2e_acceptance.py -v
```

---

## 12. Known Limitations

- **Render Free-Tier Constraints:** The live demo runs exclusively in CPU Fallback mode (`CUDA_ENGINE_DEVICE=cpu`, `NEXORA_FORCE_FALLBACK=1`) without a physical GPU, enforces Render's 512 MB RAM ceiling, sleeps after ~15 minutes of inactivity (causing cold-start latency on wake), and uses ephemeral filesystem storage (SQLite state resets on redeploy/restart).
- **Pretrained Weights Excluded from Git / Docker:** Large `.pt` foundation checkpoints (`NANOMIMIC GPT-86.8M` and internal pilot weights) exceed standard Git/free-tier container budgets and are gitignored/excluded from the Render image (`checkpoints/test_checkpoint.pt` is bundled for deployment smoke verification).
- **Owner Mode Disabled by Default on Render:** `POST /api/auth/session` intentionally fails closed with HTTP `503` until `CUDA_ENGINE_OWNER_KEY` and `CUDA_ENGINE_SESSION_SECRET` are explicitly added in the Render Dashboard.
- **Single-Worker Architecture:** In-memory session revocation and rate-limit counters require `WEB_CONCURRENCY=1` (`--workers 1`).
- **Native CUDA Kernel Scope:** Custom bare-metal `.cu` kernels target NVIDIA Ampere SM 8.0+ on local Windows/Linux toolchains (CUDA 12.0+ and MSVC 14.38+ / GCC 11+); cloud containers without GPUs automatically use the CPU fallback execution path.

---

## 13. Roadmap

- [ ] **External Shared Session & Rate-Limit Store:** Back `OwnerSessionManager` and `AuthRateLimiter` with Redis to enable multi-worker Uvicorn scaling beyond `--workers 1`.
- [ ] **GPU Cloud Inference Tier:** Add optional containerized CUDA deployment profiles (NVIDIA Container Toolkit) for live cloud Tensor Core demos.
- [ ] **Frontend Bundle Code-Splitting:** Split Recharts and heavy dashboard sections via dynamic imports to reduce the main JS bundle below Vite's 500 kB chunk threshold.
- [ ] **Quantized Kernel Exploration:** Extend custom Tensor Core experiments to INT8 / FP8 inference kernels and automated GPU CI regression runners.

---

## 14. License

NANOMIMIC maintains explicit, separated licensing for software code vs. trained neural network weights:

- **Software Source Code, Custom CUDA Kernels, Backend & Dashboard UI:** Licensed under the **[MIT License](LICENSE)** (Copyright © 2026 CUDA GPU Acceleration Engine Contributors).
- **NANOMIMIC GPT-86.8M Pretrained Model Weights:** Licensed under **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)** — see [MODEL_CARD.md](MODEL_CARD.md) for attribution and distribution scope.
- **NANOMIMIC GPT-100M Exploratory Pilot Weights:** Internal engineering benchmark fixture withheld from public distribution.
- **Third-Party & Trademark Notices:** See [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). This project is independently developed and is neither sponsored, endorsed, nor certified by NVIDIA Corporation.

---

## 15. Author & Contributions

- **Author & Architect:** **Jai Akash** ([@lethalchrist07](https://github.com/lethalchrist07)) — Sole first-party contributor ([CONTRIBUTOR_SOLE_AUTHOR_DECLARATION.md](CONTRIBUTOR_SOLE_AUTHOR_DECLARATION.md)).
- **Contributions:** Issues and pull requests focused on CUDA kernel optimization, PyTorch autograd coverage, security hardening, and reproducibility are welcome. Please run `tsc --noEmit` inside `frontend/` and relevant `pytest` suites before submitting changes, and never commit `.env` files, secrets, or large `.pt` checkpoints.
