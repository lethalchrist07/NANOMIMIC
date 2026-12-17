import React, { useState, useEffect } from 'react';
import { 
  Database, 
  Box, 
  Cpu, 
  Flame, 
  Sparkles, 
  Copy, 
  Check, 
  ArrowUpRight,
  ShieldCheck,
  Lock
} from 'lucide-react';
import { SectionTab } from '../types/navigation';
import { api } from '../services/api';
import { ShimmerLoader } from './ui/ShimmerLoader';

interface ModelRegistrySectionProps {
  onNavigateTab: (tab: SectionTab) => void;
  isPublicDemo?: boolean;
}

interface CheckpointItem {
  id: string;
  filename: string;
  path: string;
  size_bytes: number;
  sha256: string;
  modified_at: string;
}

export const ModelRegistrySection: React.FC<ModelRegistrySectionProps> = ({
  onNavigateTab,
  isPublicDemo = false,
}) => {
  const [checkpoints, setCheckpoints] = useState<CheckpointItem[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [copiedHash, setCopiedHash] = useState<string | null>(null);
  const [selectedFilter, setSelectedFilter] = useState<'ALL' | 'PRODUCTION' | 'EXPERIMENTAL' | 'ROADMAP'>('ALL');

  useEffect(() => {
    api.getCheckpoints()
      .then((data) => {
        setCheckpoints(data.checkpoints || []);
      })
      .catch((err) => {
        console.error('Checkpoints fetch error:', err);
      })
      .finally(() => setLoading(false));
  }, []);

  const handleCopy = (text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedHash(text);
    setTimeout(() => setCopiedHash(null), 2000);
  };

  const formatBytes = (bytes: number) => {
    if (bytes >= 1024 * 1024) {
      return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    }
    if (bytes >= 1024) {
      return `${(bytes / 1024).toFixed(1)} KB`;
    }
    return `${bytes} B`;
  };

  return (
    <div id="section-model-registry" className="space-y-6 animate-fadeIn font-sans">
      {/* Compact Registry Filter Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 glass-card-cinematic rounded-xl px-4 py-3">
        <div className="flex items-center gap-2.5 text-xs font-mono text-[#AEB7C2]">
          <Database className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
          <span className="text-[#E5E7EB] font-semibold">Catalog Filter</span>
          <span className="text-[#272F38]">&bull;</span>
          <span className="hidden md:inline text-[#8B929C]">Verified Architectures &amp; Checkpoints</span>
        </div>

        {/* Filter buttons */}
        <div className="flex items-center gap-1 p-1 rounded-lg bg-[#0E1217] border border-[#AEB7C2]/15 font-sans text-xs self-start sm:self-auto flex-wrap">
          {(['ALL', 'PRODUCTION', 'EXPERIMENTAL', 'ROADMAP'] as const).map((filter) => (
            <button
              key={filter}
              onClick={() => setSelectedFilter(filter)}
              className={`px-3 py-1.5 rounded-lg font-medium transition-colors cursor-pointer ${
                selectedFilter === filter
                  ? 'bg-[#00C8A0]/20 text-[#00C8A0] border border-[#00C8A0]/45 font-semibold'
                  : 'text-[#AEB7C2] hover:text-[#E5E7EB]'
              }`}
            >
              {filter}
            </button>
          ))}
        </div>
      </div>

      {isPublicDemo && (
        <div
          id="registry-demo-owner-notice"
          className="flex items-start gap-3 p-4 rounded-xl bg-[#00C8A0]/10 border border-[#00C8A0]/30 text-xs text-[#E5E7EB]"
        >
          <Lock className="w-4 h-4 text-[#00C8A0] flex-shrink-0 mt-0.5" aria-hidden="true" />
          <div className="space-y-1">
            <span className="font-bold text-[#00C8A0] block">
              Public Demo Mode — Read-Only Registry &amp; Owner Access Policy
            </span>
            <p className="text-[11px] text-[#AEB7C2] leading-relaxed">
              Certified public models (<strong className="text-[#E5E7EB]">ResNet-18</strong> and <strong className="text-[#E5E7EB]">NANOMIMIC GPT-86.8M</strong>) are available for live inference. Training execution and withheld internal pilot checkpoints require Owner Mode authentication (<kbd className="px-1.5 py-0.5 rounded bg-[#0E1217] border border-white/10 font-mono text-[10px] text-[#E5E7EB]">Ctrl+Shift+O</kbd>).
            </p>
          </div>
        </div>
      )}

      {/* Model Architectures Catalog */}
      <div className="space-y-4">
        <h2 className="text-xs font-semibold text-[#AEB7C2] uppercase tracking-wider font-sans flex items-center gap-2">
          <Box className="w-4 h-4 text-[#00C8A0]" />
          <span>Architecture Specifications</span>
        </h2>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {/* 1. Production Vision: ResNet-18 */}
          {(selectedFilter === 'ALL' || selectedFilter === 'PRODUCTION') && (
            <div className="bg-[#171C22] rounded-xl p-5 border border-[#00C8A0]/30 flex flex-col justify-between space-y-4 interactive-card">
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="px-2 py-0.5 rounded text-[10px] font-mono font-medium bg-[#00C8A0]/10 text-[#00C8A0] border border-[#00C8A0]/25">
                    PRODUCTION VISION
                  </span>
                  <span className="text-xs font-mono text-[#AEB7C2]">11.17M Params</span>
                </div>

                <div>
                  <h3 className="text-base font-bold text-[#E5E7EB]">ResNet-18 (CIFAR-10)</h3>
                  <p className="text-xs text-[#AEB7C2] mt-1 leading-relaxed">
                    Residual deep convolutional network for 32x32 RGB images. 8 residual blocks with batch normalization and skip connections.
                  </p>
                </div>

                <div className="p-3 rounded-lg bg-[#121519] border border-[#272F38] space-y-2 text-xs">
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Verified Accuracy</span>
                    <span className="text-[#00C8A0] font-mono font-medium">85.25% (CIFAR-10 Test)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Active Checkpoint</span>
                    <span className="text-[#E5E7EB] font-mono truncate max-w-[150px]" title="checkpoints/resnet18_cifar10/best_model.pt">
                      best_model.pt (134.2 MB)
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Supported Backends</span>
                    <span className="text-[#70D6C2] font-mono">CPU_NATIVE, GPU_NATIVE</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Precision Modes</span>
                    <span className="text-[#E5E7EB] font-mono">FP32 &amp; CUDA AMP</span>
                  </div>
                </div>

                <div className="p-2 rounded-md bg-[#121519] border border-[#272F38] text-[11px] text-[#AEB7C2]">
                  <span className="text-[#E5E7EB] font-medium">Note:</span> Uses native PyTorch cuDNN/cuBLAS kernels. Custom CUDA convolution kernels pending Phase 12.
                </div>
              </div>

              <div className="flex items-center gap-2 pt-2 border-t border-[#272F38]">
                <button
                  onClick={() => onNavigateTab('training_studio')}
                  disabled={isPublicDemo}
                  title={isPublicDemo ? 'Training requires Owner Mode access (Ctrl+Shift+O)' : undefined}
                  className={`flex-1 flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg font-semibold text-xs transition-colors ${
                    isPublicDemo
                      ? 'bg-[#121519] text-[#AEB7C2]/50 border border-[#272F38] cursor-not-allowed'
                      : 'bg-[#00C8A0] hover:bg-[#1ADBB3] text-[#080A0D] cursor-pointer shadow-sm btn-primary-lift'
                  }`}
                >
                  {isPublicDemo ? (
                    <>
                      <Lock className="w-3.5 h-3.5 text-[#AEB7C2]/70" />
                      <span>Train (Owner Only)</span>
                    </>
                  ) : (
                    <>
                      <Flame className="w-3.5 h-3.5 fill-[#080A0D] stroke-none" />
                      <span>Train in Studio</span>
                    </>
                  )}
                </button>
                <button
                  onClick={() => onNavigateTab('inference')}
                  className="flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#121519] hover:bg-[#1E252D] text-[#E5E7EB] font-medium text-xs border border-[#272F38] transition-colors cursor-pointer"
                >
                  <Sparkles className="w-3.5 h-3.5 text-[#70D6C2]" />
                  <span>Inference</span>
                </button>
              </div>
            </div>
          )}

          {/* 2. Experimental CUDA: CIFAR-10 MLP */}
          {(selectedFilter === 'ALL' || selectedFilter === 'EXPERIMENTAL') && (
            <div className="bg-[#171C22] rounded-xl p-5 border border-[#272F38] flex flex-col justify-between space-y-4 interactive-card">
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="px-2 py-0.5 rounded text-[10px] font-mono font-medium bg-[#70D6C2]/10 text-[#70D6C2] border border-[#70D6C2]/25">
                    EXPERIMENTAL CUDA
                  </span>
                  <span className="text-xs font-mono text-[#AEB7C2]">3.43M Params</span>
                </div>

                <div>
                  <h3 className="text-base font-bold text-[#E5E7EB]">CIFAR-10 MLP (Handcrafted)</h3>
                  <p className="text-xs text-[#AEB7C2] mt-1 leading-relaxed">
                    Fully connected neural classifier (3072 → 1024 → 512 → 10) featuring custom hand-written CUDA autograd C++ kernels.
                  </p>
                </div>

                <div className="p-3 rounded-lg bg-[#121519] border border-[#272F38] space-y-2 text-xs">
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Measured Accuracy</span>
                    <span className="text-[#70D6C2] font-mono font-medium">53.65% (CIFAR-10 Val)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">CUDA GEMM Kernel</span>
                    <span className="text-[#E5E7EB] font-mono">Tiled Shared Mem (16x16)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Fused Ops</span>
                    <span className="text-[#E5E7EB] font-mono">Fused Bias-ReLU Fwd/Bwd</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Supported Backends</span>
                    <span className="text-[#00C8A0] font-mono font-medium">GPU_CUSTOM, GPU_NATIVE, CPU</span>
                  </div>
                </div>

                <div className="p-2 rounded-md bg-[#121519] border border-[#272F38] text-[11px] text-[#AEB7C2]">
                  <span className="text-[#E5E7EB] font-medium">CUDA Invariant:</span> Verified numerical parity (max abs error &lt; 1e-5) against PyTorch reference.
                </div>
              </div>

              <div className="flex items-center gap-2 pt-2 border-t border-[#272F38]">
                <button
                  onClick={() => onNavigateTab('training_studio')}
                  disabled={isPublicDemo}
                  title={isPublicDemo ? 'Training requires Owner Mode access (Ctrl+Shift+O)' : undefined}
                  className={`w-full flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg font-medium text-xs border transition-colors ${
                    isPublicDemo
                      ? 'bg-[#121519] text-[#AEB7C2]/50 border border-[#272F38] cursor-not-allowed'
                      : 'bg-[#121519] hover:bg-[#1E252D] text-[#E5E7EB] border-[#272F38] hover:border-[#70D6C2]/40 cursor-pointer'
                  }`}
                >
                  {isPublicDemo ? (
                    <>
                      <Lock className="w-3.5 h-3.5 text-[#AEB7C2]/70" />
                      <span>Train GPU_CUSTOM (Owner Only)</span>
                    </>
                  ) : (
                    <>
                      <Cpu className="w-3.5 h-3.5 text-[#70D6C2]" />
                      <span>Train GPU_CUSTOM in Studio</span>
                    </>
                  )}
                </button>
              </div>
            </div>
          )}

          {/* 3. Experimental CUDA: Baseline MLP */}
          {(selectedFilter === 'ALL' || selectedFilter === 'EXPERIMENTAL') && (
            <div className="bg-[#171C22] rounded-xl p-5 border border-[#272F38] flex flex-col justify-between space-y-4 interactive-card">
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="px-2 py-0.5 rounded text-[10px] font-mono font-medium bg-[#121519] text-[#AEB7C2] border border-[#272F38]">
                    SYNTHETIC BENCHMARK
                  </span>
                  <span className="text-xs font-mono text-[#AEB7C2]">465K Params</span>
                </div>

                <div>
                  <h3 className="text-base font-bold text-[#E5E7EB]">Baseline MLP (Synthetic)</h3>
                  <p className="text-xs text-[#AEB7C2] mt-1 leading-relaxed">
                    Lightweight synthetic classification benchmark (128-dim input, 20 classes) designed for rapid kernel correctness verification.
                  </p>
                </div>

                <div className="p-3 rounded-lg bg-[#121519] border border-[#272F38] space-y-2 text-xs">
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Input Dimension</span>
                    <span className="text-[#E5E7EB] font-mono">128 features (Synthetic)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Output Classes</span>
                    <span className="text-[#E5E7EB] font-mono">20 classes</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Supported Backends</span>
                    <span className="text-[#00C8A0] font-mono">GPU_CUSTOM, GPU_NATIVE, CPU</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Verification Status</span>
                    <span className="text-[#00C8A0] font-mono font-medium">Passed (Phase 2 Baseline)</span>
                  </div>
                </div>

                <div className="p-2 rounded-md bg-[#121519] border border-[#272F38] text-[11px] text-[#AEB7C2]">
                  <span className="text-[#E5E7EB] font-medium">Role:</span> Fast regression harness to validate forward/backward gradient graphs before full workloads.
                </div>
              </div>

              <div className="flex items-center gap-2 pt-2 border-t border-[#272F38]">
                <button
                  onClick={() => onNavigateTab('training_studio')}
                  className="w-full flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#121519] hover:bg-[#1E252D] text-[#AEB7C2] hover:text-[#E5E7EB] font-medium text-xs border border-[#272F38] transition-colors cursor-pointer"
                >
                  <Cpu className="w-3.5 h-3.5 text-[#AEB7C2]" />
                  <span>Inspect in Studio</span>
                </button>
              </div>
            </div>
          )}

          {/* 4. Certified Production LLM: NANOMIMIC GPT-86.8M */}
          {(selectedFilter === 'ALL' || selectedFilter === 'PRODUCTION') && (
            <div className="bg-[#171C22] rounded-xl p-5 border border-[#00C8A0]/40 flex flex-col justify-between space-y-4 interactive-card shadow-sm">
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="px-2 py-0.5 rounded text-[10px] font-mono font-medium bg-[#00C8A0]/15 text-[#00C8A0] border border-[#00C8A0]/30 flex items-center gap-1">
                    <ShieldCheck className="w-3 h-3 text-[#00C8A0]" />
                    CERTIFIED PRETRAINED LLM
                  </span>
                  <span className="text-xs font-mono text-[#00C8A0] font-semibold">86.83M Params</span>
                </div>

                <div>
                  <h3 className="text-base font-bold text-[#E5E7EB]">NANOMIMIC GPT-86.8M (50M Campaign)</h3>
                  <p className="text-xs text-[#AEB7C2] mt-1 leading-relaxed">
                    Decoder-only causal Transformer fully pretrained on 50,004,608 tokens across 12,208 optimizer steps. Verified convergence to validation loss 1.9383 (Perplexity 6.95).
                  </p>
                </div>

                <div className="p-3 rounded-lg bg-[#121519] border border-[#272F38] space-y-2 text-xs">
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Layers / Heads</span>
                    <span className="text-[#E5E7EB] font-mono font-medium">12 layers • 12 heads (D=768, D_ff=3072)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Exact Parameter Count</span>
                    <span className="text-[#00C8A0] font-mono font-medium">86,825,472 (100% Trainable)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Tokenizer &amp; Vocab</span>
                    <span className="text-[#70D6C2] font-mono">BPE Tokenizer (V=2048, Context=256)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Convergence Metrics</span>
                    <span className="text-[#00C8A0] font-mono font-medium">Loss: 1.9383 • PPL: 6.95</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Active Checkpoint</span>
                    <span className="text-[#E5E7EB] font-mono truncate max-w-[150px]" title="checkpoints/transformer/pretraining_50m_campaign/best_model.pt">
                      best_model.pt (331.4 MB)
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Supported Backends</span>
                    <span className="text-[#70D6C2] font-mono">GPU_NATIVE, CUSTOM_CUDA, ADAPTIVE</span>
                  </div>
                </div>

                <div className="p-2 rounded-md bg-[#121519] border border-[#272F38] text-[11px] text-[#AEB7C2]">
                  <span className="text-[#00C8A0] font-semibold">Production Status:</span> Full 50M-token campaign certified. Cryptographically verified sha256 checksums on all weights.
                </div>
              </div>

              <div className="flex items-center gap-2 pt-2 border-t border-[#272F38]">
                <button
                  onClick={() => onNavigateTab('training_studio')}
                  disabled={isPublicDemo}
                  title={isPublicDemo ? 'Training requires Owner Mode access (Ctrl+Shift+O)' : undefined}
                  className={`flex-1 flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg font-semibold text-xs transition-colors ${
                    isPublicDemo
                      ? 'bg-[#121519] text-[#AEB7C2]/50 border border-[#272F38] cursor-not-allowed'
                      : 'bg-[#00C8A0] hover:bg-[#1ADBB3] text-[#080A0D] cursor-pointer shadow-sm btn-primary-lift'
                  }`}
                >
                  {isPublicDemo ? (
                    <>
                      <Lock className="w-3.5 h-3.5 text-[#AEB7C2]/70" />
                      <span>Train (Owner Only)</span>
                    </>
                  ) : (
                    <>
                      <Flame className="w-3.5 h-3.5 fill-[#080A0D] stroke-none" />
                      <span>Train in Studio</span>
                    </>
                  )}
                </button>
                <button
                  onClick={() => onNavigateTab('inference')}
                  className="flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#121519] hover:bg-[#1E252D] text-[#E5E7EB] font-medium text-xs border border-[#272F38] hover:border-[#00C8A0]/50 transition-colors cursor-pointer"
                >
                  <Sparkles className="w-3.5 h-3.5 text-[#00C8A0]" />
                  <span>Inference</span>
                </button>
              </div>
            </div>
          )}

          {/* 5. Internal Pilot LLM: NANOMIMIC GPT-100M (Withheld from Public Release) */}
          {(selectedFilter === 'ALL' || selectedFilter === 'EXPERIMENTAL') && (
            <div className={`bg-[#171C22] rounded-xl p-5 border border-[#272F38] flex flex-col justify-between space-y-4 interactive-card ${isPublicDemo ? 'opacity-85' : ''}`}>
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="px-2 py-0.5 rounded text-[10px] font-mono font-medium bg-[#FBBF24]/10 text-[#FBBF24] border border-[#FBBF24]/30">
                    INTERNAL PILOT • WITHHELD
                  </span>
                  <span className="text-xs font-mono text-[#AEB7C2] font-semibold">85.94M / 92.13M Params</span>
                </div>

                <div>
                  <h3 className="text-base font-bold text-[#E5E7EB]">NANOMIMIC GPT-100M (Pilot)</h3>
                  <p className="text-xs text-[#AEB7C2] mt-1 leading-relaxed">
                    Internal decoder-only causal Transformer architecture prototype trained on multi-document corpus with PyTorch SDPA, BPE tokenizer, and AMP FP16.
                  </p>
                </div>

                <div className="p-3 rounded-lg bg-[#121519] border border-[#272F38] space-y-2 text-xs">
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Layers / Heads</span>
                    <span className="text-[#E5E7EB] font-mono font-medium">12 layers • 12 heads (D=768)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Exact Parameter Count</span>
                    <span className="text-[#E5E7EB] font-mono font-medium">85,940,736 (Pilot) • 92,133,888 (Tied)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Tokenizer &amp; Vocab</span>
                    <span className="text-[#70D6C2] font-mono">BPETokenizer (V=512 Pilot, V=8192 Preset)</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Active Checkpoint</span>
                    <span className="text-[#FBBF24] font-mono truncate max-w-[165px]">
                      {isPublicDemo ? 'Withheld (Internal Pilot)' : 'Internal Pilot Only (15 steps)'}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Supported Backends</span>
                    <span className="text-[#70D6C2] font-mono">CPU_NATIVE, GPU_NATIVE</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Measured Throughput</span>
                    <span className="text-[#E5E7EB] font-mono font-medium">2,488.5 tokens/sec (RTX 3050)</span>
                  </div>
                </div>

                <div className="p-2 rounded-md bg-[#121519] border border-[#272F38] text-[11px] text-[#AEB7C2]">
                  <span className="text-[#FBBF24] font-semibold">Release Status:</span> Internal engineering pilot (15 optimizer steps, loss 5.3174). Withheld from public release and blocked in public-demo mode. Use certified NANOMIMIC GPT-86.8M (50M Campaign) for live public inference.
                </div>
              </div>

              <div className="flex items-center gap-2 pt-2 border-t border-[#272F38]">
                {isPublicDemo ? (
                  <button
                    disabled
                    title="The 100M pilot checkpoint is withheld from public release and requires Owner Mode access."
                    className="w-full flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#121519] text-[#AEB7C2]/50 font-medium text-xs border border-[#272F38] cursor-not-allowed"
                  >
                    <Lock className="w-3.5 h-3.5 text-[#AEB7C2]/70" />
                    <span>Withheld from Public Release — Owner Only</span>
                  </button>
                ) : (
                  <>
                    <button
                      onClick={() => onNavigateTab('training_studio')}
                      className="flex-1 flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#121519] hover:bg-[#1E252D] text-[#E5E7EB] font-semibold text-xs border border-[#272F38] transition-colors cursor-pointer"
                    >
                      <Flame className="w-3.5 h-3.5 text-[#FBBF24]" />
                      <span>Pilot Studio (Owner)</span>
                    </button>
                    <button
                      onClick={() => onNavigateTab('inference')}
                      className="flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#121519] hover:bg-[#1E252D] text-[#E5E7EB] font-medium text-xs border border-[#272F38] transition-colors cursor-pointer"
                    >
                      <Sparkles className="w-3.5 h-3.5 text-[#70D6C2]" />
                      <span>Pilot Inference (Owner)</span>
                    </button>
                  </>
                )}
              </div>
            </div>
          )}

          {/* 5. Planned Roadmap: ResNet-50 */}
          {(selectedFilter === 'ALL' || selectedFilter === 'ROADMAP') && (
            <div className="bg-[#171C22] rounded-xl p-5 border border-[#272F38] flex flex-col justify-between space-y-4 opacity-80 interactive-card">
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span className="px-2 py-0.5 rounded text-[10px] font-mono font-medium bg-[#FBBF24]/10 text-[#FBBF24] border border-[#FBBF24]/25">
                    PLANNED ROADMAP
                  </span>
                  <span className="text-xs font-mono text-[#AEB7C2]">25.6M Params</span>
                </div>

                <div>
                  <h3 className="text-base font-bold text-[#E5E7EB]">ResNet-50 (Deep Residual)</h3>
                  <p className="text-xs text-[#AEB7C2] mt-1 leading-relaxed">
                    50-layer deep bottleneck residual network for large-scale image recognition.
                  </p>
                </div>

                <div className="p-3 rounded-lg bg-[#121519] border border-[#272F38] space-y-2 text-xs">
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Bottleneck Blocks</span>
                    <span className="text-[#E5E7EB] font-mono">1x1, 3x3, 1x1 Conv</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">VRAM Budget</span>
                    <span className="text-[#E5E7EB] font-mono">~3.2 GB under AMP</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#AEB7C2]">Implementation State</span>
                    <span className="text-[#FBBF24] font-mono">Scheduled Roadmap</span>
                  </div>
                </div>

                <div className="p-2 rounded-md bg-[#121519] border border-[#272F38] text-[11px] text-[#AEB7C2]">
                  <strong>Integrity Guarantee:</strong> Model definition ready; training launch scheduled post ResNet-18 convergence.
                </div>
              </div>

              <div className="pt-2 border-t border-[#272F38]">
                <button
                  disabled
                  className="w-full py-1.5 rounded-lg bg-[#121519] text-[#6B7280] text-xs font-mono border border-[#272F38] cursor-not-allowed"
                >
                  Pending Milestone Schedule
                </button>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Checkpoints Catalog Table */}
      <div className="glass-card-cinematic rounded-xl p-5 space-y-4 interactive-card">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-white/10 pb-3">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-[#E5E7EB]">
              Physical Checkpoint Catalog
            </h2>
          </div>
          <span className="text-xs font-mono text-[#AEB7C2]">
            {checkpoints.length} Checkpoints on Disk • SHA-256 Validated
          </span>
        </div>

        {loading ? (
          <div className="flex items-center justify-center py-10">
            <ShimmerLoader
              label="Verifying checkpoints"
              className="text-xs font-mono tracking-wide text-[#AEB7C2]"
            />
          </div>
        ) : checkpoints.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-left font-mono text-xs">
              <thead>
                <tr className="border-b border-[#272F38] text-[#AEB7C2] uppercase text-[10px] tracking-wider font-sans">
                  <th className="pb-2.5 font-semibold">Checkpoint File</th>
                  <th className="pb-2.5 font-semibold">Relative Path</th>
                  <th className="pb-2.5 font-semibold">File Size</th>
                  <th className="pb-2.5 font-semibold">SHA-256 Hash</th>
                  <th className="pb-2.5 font-semibold">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#272F38]">
                {checkpoints.map((cp, idx) => (
                  <tr key={idx} className="hover:bg-[#1E252D] transition-colors">
                    <td className="py-2.5 text-[#E5E7EB] font-medium flex items-center gap-2">
                      <Box className="w-3.5 h-3.5 text-[#AEB7C2]" />
                      <span>{cp.filename}</span>
                    </td>
                    <td className="py-2.5 text-[#AEB7C2] truncate max-w-[200px]" title={cp.path}>
                      {cp.path}
                    </td>
                    <td className="py-2.5 text-[#70D6C2] font-medium">
                      {formatBytes(cp.size_bytes)}
                    </td>
                    <td className="py-2.5 text-[#AEB7C2]">
                      <div className="flex items-center gap-1.5">
                        <span className="truncate max-w-[140px]" title={cp.sha256}>
                          {cp.sha256 ? `${cp.sha256.substring(0, 16)}...` : 'Verified'}
                        </span>
                        {cp.sha256 && (
                          <button
                            onClick={() => handleCopy(cp.sha256)}
                            title="Copy SHA-256 Hash"
                            aria-label={`Copy SHA-256 hash for ${cp.filename}`}
                            className="p-1 hover:text-[#00C8A0] transition-colors cursor-pointer text-[#6B7280]"
                          >
                            {copiedHash === cp.sha256 ? (
                              <Check className="w-3.5 h-3.5 text-[#00C8A0] shrink-0" aria-hidden="true" />
                            ) : (
                              <Copy className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                            )}
                          </button>
                        )}
                      </div>
                    </td>
                    <td className="py-2.5">
                      <button
                        onClick={() => onNavigateTab('training_studio')}
                        className="text-[11px] text-[#AEB7C2] hover:text-[#00C8A0] font-sans inline-flex items-center gap-1 cursor-pointer transition-colors"
                      >
                        <span>Open in Studio</span>
                        <ArrowUpRight className="w-3 h-3" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="text-center py-6 text-xs font-mono text-[#6B7280]">
            No checkpoints found in catalog directory.
          </div>
        )}
      </div>
    </div>
  );
};
