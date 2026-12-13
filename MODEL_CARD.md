# NANOMIMIC Transformer Models — Official Model Card & Documentation

**Document Version:** 1.0.0  
**Date:** November 8, 2026  
**Project:** CUDA GPU Acceleration Engine (NANOMIMIC)  
**Organization / Author:** CUDA GPU Acceleration Engine Contributors  
**Primary Hardware Certified:** NVIDIA GeForce RTX 3050 Laptop GPU 6GB (Ampere SM 8.6, 20 SMs, 70W TGP)  
**Status:** **AUTHORITATIVE MODEL DOCUMENTATION — GPT-86.8M CC-BY-4.0 AUTHORIZED FOR RELEASE | GPT-100M PILOT INTERNAL ONLY**  

---

## 1. Executive Model Summary

This Model Card provides standardized documentation for the two autoregressive transformer model checkpoints developed and pre-trained within the **CUDA GPU Acceleration Engine (NANOMIMIC)** platform.

| Model Characteristic | Model 1: NANOMIMIC GPT-86.8M | Model 2: NANOMIMIC GPT-100M Pilot |
|---|---|---|
| **Model Classification** | **Certified Pretrained Foundation Model** | **Exploratory Architecture Pilot (Internal Engineering Material)** |
| **Operational Readiness** | **Production Feasible / Converged** | **Internal Feasibility Prototype (Withheld from Public Distribution)** |
| **Partially Trained Flag**| `is_partially_trained: false` | `is_partially_trained: true` |
| **Total Exact Parameters**| **86,825,472** | **85,940,736** (active pilot configuration) |
| **Preset Spec Parameters**| 86,825,472 | 92,133,888 (target preset architecture) |
| **Architecture** | 12 Layers / 12 Heads / $d_{\text{model}}=768$ | 12 Layers / 12 Heads / $d_{\text{model}}=768$ |
| **Feed-Forward Dimension**| $d_{\text{ff}} = 3072$ | $d_{\text{ff}} = 3072$ |
| **Vocabulary Size** | 2,048 tokens (BPE) | 512 tokens (pilot subset) |
| **Context Length ($T$)** | 256 tokens | 128 tokens |
| **Weight Tying** | Enabled ($W_{\text{embed}} = W_{\text{head}}^T$) | Enabled ($W_{\text{embed}} = W_{\text{head}}^T$) |
| **Training Steps** | **Step 12,000** (Best Checkpoint) / **12,208** (Final Step) | **15 optimizer steps** (Smoke verification) |
| **Cumulative Tokens** | **49,149,952 tokens** (Best) / **50,001,920 tokens** (Final)* | **11,520 tokens** (15 steps; Step 10 checkpoint: **7,936** total / **7,680** budget) |
| **Loss Metrics** | **1.9383** Val (Best @ Step 12,000) / **1.9406** Val (Final Step 12,208) | **5.6888** Val (Step 10) / **5.3174** Train (Step 15 Final) |
| **Validation Perplexity** | **6.95** (Best at Step 12,000) / **6.96** (Final Step 12,208) | **295.53** |
| **Checkpoint File** | `checkpoints/transformer/pretraining_50m_campaign/best_model.pt` | `checkpoints/transformer/flagship_100m_pilot/best_model.pt` |
| **Checkpoint Size** | 1,042,091,280 bytes (993.82 MB) | 1,026,758,674 bytes (979.19 MB) |
| **SHA-256 Checksum** | `ABCD0FE7B305CD1CEF7809359CA7128F0AC94BED592A188F8432329CA1406AAC` | `F8B0B9F9D4FB2E9CE482AEA9C619E2C588404CAA7E5691606E9340F381932F9F` |

*\*Note: Early release manifest drafts previously reported 50,004,608 tokens; this 2,688-token documentation estimate has been reconciled to the empirical values above in `MODEL_MANIFEST.json` (see Section 4.3).*

---

## 2. Model Descriptions & Architectural Specifications

### 2.1 Model 1: NANOMIMIC GPT-86.8M (Certified Production Foundation)
`NANOMIMIC GPT-86.8M` is a causal, decoder-only transformer language model engineered to maximize autoregressive inference throughput and numerical stability within consumer GPU memory budgets (<= 6GB VRAM).
- **Attention Mechanism:** 12 multi-head self-attention heads with causal masking implemented via native PyTorch Scaled Dot-Product Attention (`torch.nn.functional.scaled_dot_product_attention` / `F.scaled_dot_product_attention`), leveraging PyTorch's available optimized attention backends (such as FlashAttention-2 or memory-efficient attention) rather than custom NANOMIMIC CUDA FlashAttention kernels.
- **Normalization & Activation:** Pre-layer normalization (`layer_norm_eps = 1e-5`) with standard Gaussian Error Linear Unit (`GELU`) activations.
- **Weight Tying:** The input embedding matrix and the final output projection matrix share weights, reducing total parameter footprint by 1.57M parameters ($2048 \times 768$) while stabilizing output token logit representations.
- **KV-Cache Acceleration:** Integrated key-value caching reduces sequential autoregressive generation latency to **17.68 – 18.49 ms/token** (54.1 – 56.6 tokens/sec warm throughput on mobile Ampere silicon).

### 2.2 Model 2: NANOMIMIC GPT-100M Pilot (Exploratory Architecture Prototype)
`NANOMIMIC GPT-100M Pilot` is an exploratory architecture checkpoint created exclusively to validate training stability, memory bounds, and gradient flow on physical RTX 3050 hardware for larger parameter configurations prior to extended pretraining campaigns.
- **Pilot Configuration:** Uses an active vocabulary of 512 tokens and context length of 128 tokens, yielding 85,940,736 parameters.
- **Target Flagship Preset:** Designed to scale to 92,133,888 parameters with an expanded 8,192 token vocabulary and 1,024 context window.
- **Status Disclosure:** This checkpoint has been trained for only **15 optimizer steps** (**11,520** cumulative tokens across 15 steps; Step 10 `best_model.pt` snapshot recorded **7,936** `total_tokens` including evaluation alignment chunks, vs. **7,680** step budget). Its Step 10 validation loss is **5.6888** (perplexity **295.53**) and Step 15 final training loss is **5.3174**. **It does NOT produce coherent natural language text.** It is preserved solely as a technical artifact demonstrating architectural initialization and forward/backward computational viability.
- **Distribution Classification:** Strictly designated as **Internal Engineering Material**. This checkpoint is permanently withheld from public distribution, release asset attachments, and external model hubs. It is retained strictly on private development infrastructure to preserve architectural validation and backward autograd stability records.

---

## 3. Training Data Provenance, Diversity & Limitations

### 3.1 Data Lineage & Legal Provenance
The training corpus for the 50M campaign was constructed and validated during Phase 13 Milestone 5 (`results/phase13_milestone5_licensing_audit.json` and `data/text/production_10m/dataset_manifest.json`, aggregate SHA-256: `ba004fd1143fdc4e38045a15f79832411585ea20758cfba78dc0a0349010f5b1`). The corpus comprises exactly **36 discrete documents** totaling **13,651,126 tokens** across three splits (34 Train, 1 Val, 1 Test), categorized into four distinct groups:

1. **Classical Literature (22 documents; 9,379,380 tokens):**
   - 21 Train documents: William Shakespeare (*Complete Dramatic Works & Poetry*), Mary Shelley (*Frankenstein*, *The Last Man*), Arthur Conan Doyle (*Sherlock Holmes*, *The Hound of the Baskervilles*, *The Sign of the Four*), Charles Dickens (*A Tale of Two Cities*, *Great Expectations*), Jane Austen (*Pride and Prejudice*), Herman Melville (*Moby-Dick*), Alexandre Dumas (*The Count of Monte Cristo*), Bram Stoker (*Dracula*), Charlotte Brontë (*Jane Eyre*), Emily Brontë (*Wuthering Heights*), Jonathan Swift (*Gulliver's Travels*), Daniel Defoe (*Robinson Crusoe*), H.G. Wells (*The War of the Worlds*, *The Invisible Man*), Jules Verne (*Twenty Thousand Leagues Under the Sea*), Robert Louis Stevenson (*Treasure Island*), Mark Twain (*Adventures of Huckleberry Finn*).
   - 1 Validation document: H.G. Wells (*The Time Machine*; 104,180 tokens).
2. **Historical Science & Philosophy Treatises (9 documents; 3,835,358 tokens):**
   - 8 Train documents: Charles Darwin (*On the Origin of Species*, *The Voyage of the Beagle*), Michael Faraday (*Experimental Researches in Electricity*), Henri Poincaré (*The Value of Science*), James Clerk Maxwell (*Matter and Motion*), Galileo Galilei (*Dialogues Concerning Two New Sciences*), Francis Bacon (*Novum Organum*), Francis Bacon & Ada Lovelace (*Foundations of Analytical Engines*).
   - 1 Test document: Sir Isaac Newton (*Opticks: Treatise of Reflections, Refractions*; 331,796 tokens).
3. **IETF Networking Standards (4 documents; 434,537 tokens):**
   - 4 Train documents: RFC 791 (IPv4), RFC 793 (TCP), RFC 1034 (DNS), RFC 2616 (HTTP/1.1). Open standards under US government work / computational fair use.
4. **Internal Systems Documentation (1 document; 1,603 tokens):**
   - 1 Train document: Parallel Computing Principles & Attention Mechanics (`computing_foundations`), authored in-repo and permissively licensed under CC0 / MIT.

**Resolution of Historical Category Tally:**  
Preliminary audit notes previously reported an arithmetic sum of $29 + 5 + 4 + 1 = 39$ documents. Reconciliation confirmed that 29 works were sourced from Project Gutenberg eBooks, of which 22 are literary works and 7 are scientific treatises. The earlier report erroneously tallied all 29 Gutenberg works under "literature" and then added scientific works separately, double-counting the treatises. The reconciled, authoritative manifest breakdown is $22 + 9 + 4 + 1 = \mathbf{36\text{ documents}}$.

### 3.2 Data Processing & Partitioning
- **Tokenizer:** Custom Byte-Pair Encoding (BPE) tokenizer trained directly from scratch on the public domain corpus (`bpe_vocab.json`). Contains 2,048 tokens with byte fallback tokens (`<byte_00>` through `<byte_ff>`), preventing out-of-vocabulary crashes.
- **Partitioning Strategy:** Strict document-level splits (Train: 95%, Validation: 5%). Entire historical works were kept in isolated sets to guarantee **0.00% validation data leakage or n-gram overlap**.
- **Sanitization:** 100% free of Personal Identifiable Information (PII), private customer records, trade secrets, or proprietary source code.

### 3.3 Training Data Limitations & Bias
- **Historical Archaic Language:** Due to reliance on 17th–19th century literature, the training distribution exhibits archaic vocabulary, dramatic prose, and 19th-century scientific terminology.
- **Zero Contemporary Knowledge:** The corpus contains no contemporary news, modern cultural references, or post-2000 technical developments (outside of baseline networking RFCs).
- **Narrow Scientific Scope:** Technical documentation is limited to networking protocols and GPU hardware principles.

---

## 4. Training Methodology & Computational Optimization

### 4.1 Hyperparameters & Optimization Schedule

```
+----------------------------------------------------------------------------------------------------+
| PRETRAINING CAMPAIGN HYPERPARAMETERS (NANOMIMIC GPT-86.8M)                                        |
+-----------------------------------+----------------------------------------------------------------+
| Parameter                         | Specification / Empirical Value                                |
+-----------------------------------+----------------------------------------------------------------+
| Optimization Algorithm            | AdamW (betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)         |
| Peak Learning Rate                | 2.0e-4 with Cosine Annealing decay to 2.0e-5                   |
| Learning Rate Warmup              | Linear warmup over 200 steps                                   |
| Gradient Clipping                 | Max norm <= 1.0                                                |
| Global Batch Size                 | 16 sequences (Per-device batch size 4 x 4 accumulation steps)  |
| Mixed Precision                   | Automatic Mixed Precision (AMP FP16) with Dynamic Scaler       |
| Best Validation Checkpoint        | Step 12,000 (49,149,952 Tokens; Val Loss: 1.9383, PPL: 6.95)   |
| Campaign Completion Checkpoint    | Step 12,208 (50,001,920 Tokens; Val Loss: 1.9406, PPL: 6.96)   |
| Tokens per Step                   | 4,096 tokens (16 sequences x 256 context length)               |
+-----------------------------------+----------------------------------------------------------------+
```

### 4.2 Hardware & Environmental Profile
- **Training Silicon:** Single NVIDIA GeForce RTX 3050 Laptop GPU (6GB GDDR6, 70W TGP, Ampere SM 8.6).
- **Execution Platform:** Windows 11 Home 64-bit, Python 3.11.9, PyTorch 2.6.0+cu124, CUDA 12.4.
- **Memory Footprint During Training:** Capped at 2,427.62 MB VRAM (39.5% of 6GB total capacity).
- **Thermal Safety Monitoring:** Continuous telemetry enforced. Average training temperature was 56.4°C with a peak of 59.09°C, maintaining a **+22.91°C safety headroom** below the 82.0°C thermal throttle threshold.

### 4.3 Checkpoint Token Accounting & Manifest Discrepancy Disclosure
The pretraining records establish two distinct serialized model checkpoints, as well as an unresolved discrepancy in the release manifest:
1. **Best Checkpoint (`best_model.pt`):** Captured at **Step 12,000** with **49,149,952 cumulative tokens**, achieving the global minimum validation loss of **1.9383** (Perplexity: **6.95**).
2. **Final Training Checkpoint (`final_model.pt`):** Concluded at **Step 12,208** with **50,001,920 cumulative tokens** ($49,149,952 + [208 \text{ steps} \times 4096 \text{ tokens/step}]$) and validation loss of **1.9406** (Perplexity: **6.96**).
3. **Historical Manifest Estimate Reconciliation:** Early `MODEL_MANIFEST.json` and Milestone 9 summary drafts previously recorded a cumulative token count of **50,004,608 tokens**. The resulting difference of **2,688 tokens** ($50,004,608 - 50,001,920$) was a documentation estimate introduced during preliminary release reporting; no physical training batch produced this remainder. The true physical checkpoint token counts—**49,149,952** (`best_model.pt`) and **50,001,920** (`final_model.pt`)—are now reflected consistently in `MODEL_MANIFEST.json`, `README.md`, and `NEXORA_v1.0.0_RELEASE_NOTES.md`.

---

## 5. Evaluation Results & Benchmarks

### 5.1 Pretraining Convergence Metrics

| Evaluation Metric | Step 0 (Init) | Step 2,500 | Step 7,000 | Step 10,000 | Step 12,000 (Best Val Checkpoint) | Step 12,208 (Final Campaign Step) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Cumulative Tokens** | 0 | 10,237,952 | 28,672,000 | 40,960,000 | **49,149,952** | **50,001,920** |
| **Training Loss** | 7.6241 | 3.1142 | 2.2105 | 1.9840 | **1.7686** | **1.7886** |
| **Validation Loss** | 7.6189 | 3.1904 | 2.2530 | 2.0121 | **1.9383** | **1.9406** |
| **Validation Perplexity**| 2036.3 | 24.30 | 9.52 | 7.48 | **6.95** | **6.96** |

### 5.2 Physical Inference Performance (RTX 3050 6GB)
- **Autoregressive Generation Throughput:** **54.1 – 56.6 tokens/second** (Warm state, batch size 1).
- **Per-Token Generation Latency:** **17.68 – 18.49 milliseconds**.
- **Cold-Start Latency (First Token):** ~5,123 ms (includes PyTorch CUDA context binding and kernel autotuning).
- **Peak Inference VRAM Footprint:** **343.64 MB** (< 6% of total device VRAM; separate baseline/cleanup measurement: **344.82 MB**).

### 5.3 Host CPU Fallback Inference Performance
- **Device Target:** Intel Core i5-13450HX (Host CPU execution via `device: "cpu"`).
- **Throughput:** **2.9 tokens/second**.
- **VRAM Utilization:** **0.00 MB** (Host RAM allocation only).

---

## 6. Intended Uses & Out-of-Scope Uses

### 6.1 Intended Use Cases
1. **Edge & Consumer GPU Benchmarking:** Validating transformer execution speed, memory footprint, and thermal stability on low-VRAM (<= 6GB) consumer workstations.
2. **CUDA Kernel Research & Profiling:** Serving as an authentic computational workload for benchmarking native PyTorch SDPA alongside custom CUDA kernels (such as fused Bias+GELU and future experimental kernels).
3. **Academic & Systems Demonstration:** Demonstrating end-to-end full-stack integration between low-level CUDA C++ kernels, FastAPI services, and React 18 user interfaces.
4. **Offline Local Language Modeling:** Running local causal language generation without external API dependencies or cloud telemetry.

### 6.2 Out-of-Scope & Restricted Uses
1. **High-Stakes Decision Making:** **Strictly Prohibited.** The models must NOT be used for legal, financial, medical, diagnostic, military, or safety-critical automated decisions.
2. **Fact Retrieval / Factual Question Answering:** The models are small pre-trained foundation models trained on historical literature and cannot be relied upon for factual accuracy. Hallucinations are expected.
3. **Harmful Content Generation:** Must NOT be used to generate hate speech, harassment, cyberattack payloads, malware code, or sexually explicit content.
4. **Production Deployment of the 100M Pilot Checkpoint:** The 100M model is an untrained feasibility prototype and is completely unfit for any user-facing text generation.

---

## 7. Known Limitations, Risks & Mitigations

1. **Repetition & Hallucination:** Under greedy sampling or low temperatures ($T < 0.5$), the 86.8M model may enter cyclic repetition loops. *Mitigation:* Use temperature $T=0.7 - 0.8$ with nucleus sampling ($p=0.9$) and repetition penalties.
2. **Limited Context Window:** The 86.8M model is constrained to 256 tokens. Prompts exceeding this boundary are truncated.
3. **Archaic Tone:** Outputs often emulate early Modern English dramatic verse or 19th-century scientific prose reflecting the pretraining literature.
4. **Untrained Pilot Failure Mode:** The 100M pilot produces incoherent character sequences. The system explicitly exposes `is_partially_trained: true` to prevent user deception.

---

## 8. Checkpoint Verification & Cryptographic Hashes

To ensure bit-for-bit authenticity and detect corruption prior to loading weights into memory, consumers must verify SHA-256 checksums:

### 8.1 Production Foundation Checkpoint (`best_model.pt` — Peak Validation)
- **Artifact Role:** Best validation generalization checkpoint (minimum validation loss).
- **Global Step:** Step 12,000 (49,149,952 serialized tokens).
- **Relative Path:** `checkpoints/transformer/pretraining_50m_campaign/best_model.pt`
- **Expected Size:** `1,042,091,280 bytes` (993.82 MB)
- **Expected SHA-256:** `ABCD0FE7B305CD1CEF7809359CA7128F0AC94BED592A188F8432329CA1406AAC`
- **Verification Command (Windows PowerShell):**
  ```powershell
  Get-FileHash -Algorithm SHA256 checkpoints\transformer\pretraining_50m_campaign\best_model.pt
  ```

### 8.2 Final Pretraining Checkpoint (`final_model.pt` — Campaign Conclusion)
- **Artifact Role:** Final pretraining campaign completion checkpoint.
- **Global Step:** Step 12,208 (50,001,920 serialized tokens).
- **Relative Path:** `checkpoints/transformer/pretraining_50m_campaign/final_model.pt`
- **Expected Size:** `1,042,091,878 bytes` (993.82 MB)
- **Expected SHA-256:** `CA6FE2A51D1B973F0C3E0FDA04FA43CE5A8CA1E95F51ED9D99CC424C234E45BD`
- **Verification Command (Windows PowerShell):**
  ```powershell
  Get-FileHash -Algorithm SHA256 checkpoints\transformer\pretraining_50m_campaign\final_model.pt
  ```

### 8.3 Exploratory Pilot Checkpoint (`NANOMIMIC GPT-100M Pilot`)
- **Artifact Role:** Exploratory 15-step architectural initialization prototype (partially trained).
- **Distribution Status:** **Internal Engineering Benchmark Fixture (Withheld from Public Distribution)**. Retained locally for development validation; excluded from public release assets, download packages, and external model hubs.
- **Relative Path:** `checkpoints/transformer/flagship_100m_pilot/best_model.pt`
- **Expected Size:** `1,026,758,674 bytes` (979.19 MB)
- **Expected SHA-256:** `F8B0B9F9D4FB2E9CE482AEA9C619E2C588404CAA7E5691606E9340F381932F9F`
- **Verification Command (Windows PowerShell — Internal Developer Environments):**
  ```powershell
  Get-FileHash -Algorithm SHA256 checkpoints\transformer\flagship_100m_pilot\best_model.pt
  ```

---

## 9. Model Licensing & Distribution Policy Determination

> [!IMPORTANT]
> **LEGAL NOTICE: Model weights do NOT automatically inherit open-source software licenses.**  
> While the software source code of NANOMIMIC is licensed under the permissive MIT License, machine learning model weight checkpoints represent distinct computational artifacts. This section documents the official licensing determination authorized by the Project Owner.

```
====================================================================================================
                        MODEL WEIGHTS & SOFTWARE DUAL-REGIME LICENSING STRUCTURE
====================================================================================================
  PROJECT SOFTWARE SOURCE CODE:      MIT License (Copyright (c) 2026 Contributors)
  NANOMIMIC GPT-86.8M MODEL WEIGHTS:    Creative Commons Attribution 4.0 International (CC-BY-4.0)
  NANOMIMIC GPT-100M PILOT CHECKPOINT:  Internal Engineering Material (Withheld from Public Distribution)
  PRETRAINING DATASET RIGHTS:        100% Public Domain & IETF Open Standards (Unencumbered)
  THIRD-PARTY IP IN WEIGHTS:         0% (Trained from scratch; zero teacher model distillation)
  LICENSE SELECTION:                 CC-BY-4.0 (Approved by Project Owner)
  INTENDED DISTRIBUTION:             Public (External Model Hubs / Release Assets)
  FINAL RELEASE AUTHORIZATION:       AUTHORIZED BY PROJECT OWNER (November 24, 2026)
====================================================================================================
```

### 9.1 Software vs. Weights Separation
1. **Software Source Code:** Governed by the root `LICENSE` file under the permissive **MIT License**. Applies to all human-written code in `backend/`, `frontend/`, `custom_kernels/`, `engine/`, `include/`, and `tests/`.
2. **Model Weights (NANOMIMIC GPT-86.8M):** Governed by **Creative Commons Attribution 4.0 International (CC-BY-4.0)**. Checkpoint parameter tensors (`best_model.pt`) and custom BPE tokenizer vocabulary (`bpe_vocab.json`) are licensed under CC-BY-4.0, which explicitly covers copyright and *Sui Generis Database Rights* (EU Directive 96/9/EC).
3. **Internal Engineering Fixture (NANOMIMIC GPT-100M Pilot):** Classified strictly as internal engineering material and permanently withheld from public distribution.

### 9.2 NANOMIMIC GPT-86.8M CC-BY-4.0 Attribution & Terms

Downstream distributors of `best_model.pt`, quantized formats (`.gguf`, `.onnx`, `.safetensors`), fine-tuned weights, or applications integrating the model weights must provide attribution as specified below:

#### Attribution Notice
```text
NANOMIMIC GPT-86.8M Model Weights (c) 2026 by CUDA GPU Acceleration Engine Contributors
is licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0).
To view a copy of this license, visit: https://creativecommons.org/licenses/by/4.0/
or read the full legal text at: https://creativecommons.org/licenses/by/4.0/legalcode.txt

Original Model Repository: https://github.com/lethalchrist07/CUDA-GPU-Acceleration-Engine
Original Checkpoint SHA-256: ABCD0FE7B305CD1CEF7809359CA7128F0AC94BED592A188F8432329CA1406AAC
Pretraining Corpus: 36 Classical Literature, Historical Science & Open RFC Works (100% Public Domain)
```

#### Academic Citation (BibTeX)
```bibtex
@misc{nexora_gpt_86m_2026,
  title={NANOMIMIC GPT-86.8M: An Ampere-Optimized Pretrained Decoder Transformer for Edge GPU Computing},
  author={CUDA GPU Acceleration Engine Contributors},
  year={2026},
  publisher={GitHub / Hugging Face},
  howpublished={\url{https://github.com/lethalchrist07/CUDA-GPU-Acceleration-Engine}},
  note={Licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0)}
}
```

#### Hugging Face Model Card YAML Metadata
When hosting weights on Hugging Face Model Hub, the model repository `README.md` must declare:
```yaml
---
language:
- en
license: cc-by-4.0
tags:
- pytorch
- cuda
- transformer
- causal-lm
- ampere-sm86
pipeline_tag: text-generation
model_name: NANOMIMIC GPT-86.8M
datasets:
- custom-public-domain-literature-rfc
inference: true
---
```

### 9.3 Project Owner Determination Record

In accordance with explicit Project Owner authorization:

```
[X] OPTION 1: Creative Commons Attribution 4.0 International (CC-BY-4.0) — APPROVED (LICENSE SELECTION ONLY)
    Applies to NANOMIMIC GPT-86.8M model weights (best_model.pt).
    Allows unrestricted commercial and academic use, modification, and redistribution with attribution.

[ ] OPTION 2: OpenRAIL-M (Responsible AI License) — NOT SELECTED
[ ] OPTION 3: Explicit MIT License Extension — NOT SELECTED
[ ] OPTION 4: Non-Commercial Research Only (CC-BY-NC-4.0) — NOT SELECTED

Operational Directives & Release Governance Boundary:
1. License Selected: CC-BY-4.0 is approved as the governing license framework for NANOMIMIC GPT-86.8M (best_model.pt).
2. Intended Distribution: Public distribution is the intended target for NANOMIMIC GPT-86.8M upon release.
3. Final Release Authorization: AUTHORIZED. On November 24, 2026, the Project Owner formally granted final release authorization for the public distribution of NANOMIMIC GPT-86.8M (best_model.pt) under CC-BY-4.0.
4. NANOMIMIC GPT-100M Pilot is classified as INTERNAL ENGINEERING MATERIAL and permanently WITHHELD from public release.
5. Root software source code remains governed exclusively by the MIT License.
6. Sole contributor declaration formally executed, approved, and adopted by Project Owner.
```

*Policy Disclaimer: This document records the operational licensing and distribution policies established by the Project Owner. It documents technical provenance and open-source licensing designations, and does not claim independent third-party legal certification.*

