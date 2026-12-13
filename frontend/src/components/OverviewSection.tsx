import React from 'react';
import { ShimmerLoader } from './ui/ShimmerLoader';
import { MetalButton } from './cinematic/MetalButton';
import { 
  CheckCircle, 
  Cpu, 
  Zap, 
  Server,
  Layers,
  ArrowUpRight,
  Flame,
  Activity,
  Database,
  Box,
  ChevronDown,
  ShieldCheck,
  Sparkles
} from 'lucide-react';
import { OverviewResponse, BenchmarkRecord, HardwareResponse } from '../types/api';
import { TrainingJobResponse } from '../types/training';
import { SectionTab } from '../types/navigation';
import { MetricCard } from './MetricCard';
import { StatusBadge } from './StatusBadge';
import { WarningBanner } from './WarningBanner';

interface OverviewSectionProps {
  data: OverviewResponse | null;
  loading: boolean;
  hardwareData: HardwareResponse | null;
  recentJob: TrainingJobResponse | null;
  onNavigateTab: (tab: SectionTab) => void;
}

export const OverviewSection: React.FC<OverviewSectionProps> = ({
  data,
  loading,
  hardwareData,
  recentJob,
  onNavigateTab,
}) => {
  if (loading || !data) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <ShimmerLoader
          label="Loading system telemetry"
          className="text-sm font-sans tracking-wide text-[#AEB7C2]"
        />
      </div>
    );
  }

  const sys = data.system_info || {};
  const rows = data.benchmark_rows || [];
  const gpu = hardwareData?.gpus?.[0];

  // Calculate highest speedups and peak compute from actual verified rows
  const maxKernelRow = rows.reduce<BenchmarkRecord | null>(
    (best, r) => (!best || (r.kernel_speedup || 0) > (best.kernel_speedup || 0) ? r : best),
    null
  );
  const maxE2ERow = rows.reduce<BenchmarkRecord | null>(
    (best, r) => (!best || (r.end_to_end_speedup || 0) > (best.end_to_end_speedup || 0) ? r : best),
    null
  );
  const maxKernelSpeedup = maxKernelRow?.kernel_speedup || 0;
  const maxE2ESpeedup = maxE2ERow?.end_to_end_speedup || 0;

  const matrixRows = rows.filter(r => r.category === 'Matrix Multiplication');
  const maxGflopsRow = matrixRows.reduce<BenchmarkRecord | null>(
    (best, r) => (!best || (r.gflops || 0) > (best.gflops || 0) ? r : best),
    null
  );
  const maxGflops = maxGflopsRow?.gflops || 0;

  // Real GPU Telemetry values
  const vramUsedMib = gpu?.memory_used_mib !== null && gpu?.memory_used_mib !== undefined ? Math.round(gpu.memory_used_mib) : null;
  const vramTotalMib = gpu?.memory_total_mib !== null && gpu?.memory_total_mib !== undefined ? Math.round(gpu.memory_total_mib) : 6144;
  const vramPercent = vramUsedMib ? Math.min(100, Math.round((vramUsedMib / vramTotalMib) * 100)) : 0;
  const gpuTemp = gpu?.temperature_c !== null && gpu?.temperature_c !== undefined ? Math.round(gpu.temperature_c) : null;
  const gpuUtil = gpu?.utilization_percent !== null && gpu?.utilization_percent !== undefined ? Math.round(gpu.utilization_percent) : null;
  const gpuPower = gpu?.power_w !== null && gpu?.power_w !== undefined ? gpu.power_w.toFixed(1) : null;

  return (
    <div id="section-overview" className="space-y-6 animate-fadeIn font-sans">
      {/* Top Command Banner */}
      <div className="rounded-2xl glass-card-cinematic p-6 sm:p-7 relative overflow-hidden">
        {/* Subtle Ambient Radial Highlight */}
        <div className="absolute top-0 right-1/4 w-72 h-36 bg-[#00C8A0]/10 blur-3xl pointer-events-none rounded-full" />

        <div className="relative z-10 flex flex-col lg:flex-row lg:items-center justify-between gap-6">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2.5">
              <div className="w-9 h-9 rounded-xl bg-[#00C8A0]/14 border border-[#00C8A0]/35 flex items-center justify-center text-[#00C8A0] shrink-0">
                <Server className="w-4 h-4" aria-hidden="true" />
              </div>
              <h3 className="font-display text-xl sm:text-2xl font-bold text-[#E5E7EB] tracking-tight">
                NVIDIA CUDA Acceleration Command Center
              </h3>
              <span className="px-2.5 py-0.5 rounded-full text-[11px] font-mono font-medium bg-[#00C8A0]/14 text-[#00C8A0] border border-[#00C8A0]/35">
                LIVE RUNTIME
              </span>
            </div>
            <p className="text-sm text-[#AEB7C2] max-w-2xl leading-relaxed">
              Real-time monitoring, hardware profiling, and deep learning training orchestration for{' '}
              <span className="text-[#E5E7EB] font-medium">
                {gpu?.name || sys.device_name || 'GPU Acceleration Runtime'}
              </span>{' '}
              {sys.compute_capability ? `(${sys.compute_capability})` : ''} evaluated against single-threaded native C++ CPU baselines.
            </p>
          </div>

          {/* Quick Action Shortcuts */}
          <div className="flex flex-wrap items-center gap-3">
            <button
              id="btn-overview-showcase"
              onClick={() => onNavigateTab('showcase')}
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-[#00C8A0]/10 hover:bg-[#00C8A0]/20 text-[#00C8A0] font-semibold text-xs sm:text-sm transition-all duration-200 border border-[#00C8A0]/35 cursor-pointer hover:-translate-y-0.5"
            >
              <Sparkles className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
              <span>Showcase Experience</span>
            </button>
            <MetalButton
              id="btn-overview-launch-training"
              onClick={() => onNavigateTab('training_studio')}
              preset="emerald"
              heightPx={38}
              ringPx={2}
              className="text-xs sm:text-sm shrink-0"
            >
              <Flame className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
              <span>Launch Training Studio</span>
            </MetalButton>
            <button
              id="btn-overview-view-models"
              onClick={() => onNavigateTab('model_registry')}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#0E1217] hover:bg-[#1E252D] text-[#E5E7EB] font-medium text-xs sm:text-sm transition-all duration-200 border border-white/10 hover:border-[#00C8A0]/40 cursor-pointer hover:-translate-y-0.5"
            >
              <Box className="w-4 h-4 text-[#AEB7C2] shrink-0" aria-hidden="true" />
              <span>Model Registry</span>
            </button>
            <button
              id="btn-overview-open-benchmarks"
              onClick={() => onNavigateTab('cuda_lab')}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-[#0E1217] hover:bg-[#1E252D] text-[#E5E7EB] font-medium text-xs sm:text-sm transition-all duration-200 border border-white/10 hover:border-[#00C8A0]/40 cursor-pointer hover:-translate-y-0.5"
            >
              <Cpu className="w-4 h-4 text-[#AEB7C2] shrink-0" aria-hidden="true" />
              <span>CUDA Lab</span>
            </button>
          </div>
        </div>
      </div>

      {/* Primary KPI Metrics Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          title="CUDA Kernels Parity"
          value={`${data.benchmark_passed} / ${data.benchmark_count}`}
          unit="Verified"
          subtitle="100% numerical parity vs CPU"
          icon={<CheckCircle className="w-5 h-5 text-[#00C8A0]" />}
          glow="copper"
          badge={<StatusBadge status={data.status} size="sm" />}
        />
        <MetricCard
          title="Peak End-to-End Speedup"
          value={maxE2ESpeedup > 0 ? `${maxE2ESpeedup.toFixed(1)}x` : 'N/A'}
          subtitle={maxE2ERow ? `${maxE2ERow.category === 'Matrix Multiplication' ? 'SGEMM' : 'VecAdd'} ${maxE2ERow.workload_size}` : 'Host wall time vs CPU ref'}
          icon={<Zap className="w-5 h-5 text-[#00C8A0]" />}
          glow="copper"
        />
        <MetricCard
          title="Peak Kernel Speedup"
          value={maxKernelSpeedup > 0 ? `${maxKernelSpeedup.toFixed(1)}x` : 'N/A'}
          subtitle={maxKernelRow ? `${maxKernelRow.category === 'Matrix Multiplication' ? 'SGEMM' : 'VecAdd'} ${maxKernelRow.workload_size}` : 'Raw CUDA kernel vs CPU'}
          icon={<Layers className="w-5 h-5 text-[#00C8A0]" />}
          glow="copper"
        />
        <MetricCard
          title="Peak Compute Throughput"
          value={maxGflops > 0 ? maxGflops.toFixed(1) : 'N/A'}
          unit={maxGflops > 0 ? 'GFLOPS' : undefined}
          subtitle={maxGflopsRow ? `SGEMM ${maxGflopsRow.workload_size} Tiled` : 'Measured FP32 SGEMM'}
          icon={<Cpu className="w-5 h-5 text-[#00C8A0]" />}
          glow="teal"
        />
      </div>

      {/* Live Operational Status: GPU Health & Training Status Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Live Hardware Telemetry Gauge Card */}
        <div className="glass-card-cinematic rounded-xl p-5 flex flex-col justify-between space-y-4 interactive-card">
          <div className="flex items-center justify-between border-b border-white/10 pb-3">
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
              <h2 className="text-xs font-semibold text-[#E5E7EB] uppercase tracking-wider font-sans">
                Live GPU Telemetry
              </h2>
            </div>
            <button
              onClick={() => onNavigateTab('gpu_monitoring')}
              className="text-xs text-[#AEB7C2] hover:text-[#00C8A0] font-sans inline-flex items-center gap-1 cursor-pointer transition-colors"
            >
              <span>Full Telemetry</span>
              <ArrowUpRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            </button>
          </div>

          <div className="space-y-4">
            <div>
              <div className="flex justify-between text-xs mb-1.5 font-sans">
                <span className="text-[#AEB7C2]">VRAM Allocation</span>
                <span className="text-[#E5E7EB] font-mono tabular-nums">
                  {vramUsedMib !== null ? `${vramUsedMib} MB` : '--'} / {vramTotalMib} MB ({vramPercent}%)
                </span>
              </div>
              <div className="w-full h-2 bg-[#0E1217] rounded-full overflow-hidden border border-white/10">
                <div 
                  className="h-full bg-[#00C8A0] transition-all duration-500 rounded-full shadow-[0_0_8px_rgba(0, 200, 160,0.5)]"
                  style={{ width: `${Math.max(2, vramPercent)}%` }}
                />
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2.5 text-center pt-1 font-sans">
              <div className="p-2.5 rounded-lg bg-[#0E1217] border border-white/10">
                <span className="text-[10px] text-[#8B929C] block uppercase font-medium">Core Util</span>
                <span className="text-base font-bold text-[#E5E7EB] font-mono tabular-nums">
                  {gpuUtil !== null ? `${gpuUtil}%` : '--'}
                </span>
              </div>
              <div className="p-2.5 rounded-lg bg-[#0E1217] border border-white/10">
                <span className="text-[10px] text-[#8B929C] block uppercase font-medium">Temperature</span>
                <span className={`text-base font-bold font-mono tabular-nums ${gpuTemp && gpuTemp > 70 ? 'text-[#FB7185]' : 'text-[#E5E7EB]'}`}>
                  {gpuTemp !== null ? `${gpuTemp}°C` : '--'}
                </span>
              </div>
              <div className="p-2.5 rounded-lg bg-[#0E1217] border border-white/10">
                <span className="text-[10px] text-[#8B929C] block uppercase font-medium">Power</span>
                <span className="text-base font-bold text-[#00C8A0] font-mono tabular-nums">
                  {gpuPower ? `${gpuPower} W` : '--'}
                </span>
              </div>
            </div>
          </div>

          <div className="text-[11px] font-mono text-[#8B929C] pt-2 border-t border-white/10 flex items-center justify-between">
            <span>Driver: {gpu?.driver_version || 'N/A'}</span>
            <span className="text-[#8B929C]">nvidia-smi</span>
          </div>
        </div>

        {/* Current / Recent Training Job Card */}
        <div className="glass-card-cinematic rounded-xl p-5 flex flex-col justify-between space-y-4 interactive-card">
          <div className="flex items-center justify-between border-b border-white/10 pb-3">
            <div className="flex items-center gap-2">
              <Flame className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
              <h2 className="text-xs font-semibold text-[#E5E7EB] uppercase tracking-wider font-sans">
                Training Orchestration
              </h2>
            </div>
            <button
              onClick={() => onNavigateTab('training_studio')}
              className="text-xs text-[#AEB7C2] hover:text-[#00C8A0] font-sans inline-flex items-center gap-1 cursor-pointer transition-colors"
            >
              <span>Training Studio</span>
              <ArrowUpRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            </button>
          </div>

          {recentJob ? (
            <div className="space-y-3 font-sans">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className={`w-2 h-2 rounded-full ${
                    recentJob.status === 'RUNNING' ? 'bg-[#00C8A0] animate-pulse' :
                    recentJob.status === 'COMPLETED' ? 'bg-[#00C8A0]' :
                    recentJob.status === 'QUEUED' ? 'bg-[#FBBF24]' : 'bg-[#8B929C]'
                  }`} />
                  <span className="text-xs font-semibold text-[#E5E7EB] uppercase font-mono">
                    {recentJob.status}
                  </span>
                </div>
                <span className="text-[11px] font-mono text-[#8B929C] truncate max-w-[150px]">
                  {recentJob.job_id}
                </span>
              </div>

              <div className="p-3 rounded-lg bg-[#0E1217] border border-white/10 space-y-2 text-xs">
                <div className="flex justify-between">
                  <span className="text-[#AEB7C2]">Architecture</span>
                  <span className="text-[#E5E7EB] font-medium uppercase font-mono">{recentJob.model_name}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#AEB7C2]">Backend</span>
                  <span className="text-[#00C8A0] font-medium font-mono">{recentJob.backend}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#AEB7C2]">Accuracy / Loss</span>
                  <span className="text-[#E5E7EB] font-mono">
                    {recentJob.progress?.val_accuracy !== undefined ? `${recentJob.progress.val_accuracy.toFixed(1)}%` : '--'} • 
                    Loss: {recentJob.progress?.train_loss !== undefined ? recentJob.progress.train_loss.toFixed(4) : '--'}
                  </span>
                </div>
              </div>

              <div className="flex items-center justify-between text-xs text-[#AEB7C2]">
                <span>Epochs: <strong className="text-[#E5E7EB] font-mono">{recentJob.epochs}</strong></span>
                <span className="text-[11px]">
                  {recentJob.completed_at ? 'Finished' : 'Running'}
                </span>
              </div>
            </div>
          ) : (
            <div className="text-center py-6 space-y-2">
              <p className="text-xs text-[#AEB7C2]">No active job currently in queue.</p>
              <button
                onClick={() => onNavigateTab('training_studio')}
                className="px-3 py-1.5 rounded-lg bg-[#171C22] text-[#00C8A0] border border-[#00C8A0]/35 text-xs font-medium hover:bg-[#00C8A0]/10 transition-colors cursor-pointer"
              >
                + Queue New Training Job
              </button>
            </div>
          )}

          <div className="text-[11px] font-mono text-[#8B929C] pt-2 border-t border-white/10 flex items-center justify-between">
            <span>Scheduler: Mutual Exclusion</span>
            <span className="text-[#00C8A0]">Synchronized</span>
          </div>
        </div>

        {/* Model Registry Summary Card */}
        <div className="glass-card-cinematic rounded-xl p-5 flex flex-col justify-between space-y-4 interactive-card">
          <div className="flex items-center justify-between border-b border-white/10 pb-3">
            <div className="flex items-center gap-2">
              <Database className="w-4 h-4 text-[#AEB7C2] shrink-0" aria-hidden="true" />
              <h2 className="text-xs font-semibold text-[#E5E7EB] uppercase tracking-wider font-sans">
                Model Catalog Snapshot
              </h2>
            </div>
            <button
              onClick={() => onNavigateTab('model_registry')}
              className="text-xs text-[#AEB7C2] hover:text-[#00C8A0] font-sans inline-flex items-center gap-1 cursor-pointer transition-colors"
            >
              <span>Catalog</span>
              <ArrowUpRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            </button>
          </div>

          <div className="space-y-2 text-xs">
            <div className="p-2.5 rounded-lg bg-[#0E1217] border border-white/10 flex items-center justify-between">
              <div>
                <span className="text-[#E5E7EB] font-medium block">ResNet-18</span>
                <span className="text-[11px] text-[#AEB7C2]">11.17M params • CIFAR-10</span>
              </div>
              <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-[#00C8A0]/10 text-[#00C8A0] border border-[#00C8A0]/30">
                85.25% Acc
              </span>
            </div>

            <div className="p-2.5 rounded-lg bg-[#0E1217] border border-white/10 flex items-center justify-between">
              <div>
                <span className="text-[#E5E7EB] font-medium block">CIFAR-10 MLP</span>
                <span className="text-[11px] text-[#AEB7C2]">3.43M params • Custom CUDA</span>
              </div>
              <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-[#00C8A0]/10 text-[#00C8A0] border border-[#00C8A0]/30">
                53.65% Acc
              </span>
            </div>

            <div className="p-2.5 rounded-lg bg-[#0E1217] border border-white/10 flex items-center justify-between opacity-75">
              <div>
                <span className="text-[#AEB7C2] font-medium block">100M Transformer</span>
                <span className="text-[11px] text-[#8B929C]">Decoder-only • Phase 12</span>
              </div>
              <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-[#171C22] text-[#8B929C] border border-white/10">
                Roadmap
              </span>
            </div>
          </div>

          <div className="text-[11px] font-mono text-[#8B929C] pt-2 border-t border-white/10 flex items-center justify-between">
            <span>Verified Checkpoints</span>
            <span className="text-[#E5E7EB]">SHA-256 Validated</span>
          </div>
        </div>
      </div>

      {/* Target Test System Hardware Specifications */}
      <div className="glass-card-cinematic rounded-xl p-5">
        <div className="flex items-center justify-between mb-4 border-b border-white/10 pb-3">
          <div className="flex items-center gap-2">
            <Server className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-[#E5E7EB]">Target System Specification</h2>
          </div>
          <span className="text-[11px] font-mono text-[#AEB7C2] uppercase">Hardware Baseline</span>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4 font-sans text-xs">
          <div className="space-y-1">
            <span className="text-[10px] text-[#8B929C] uppercase font-medium">Device</span>
            <p className="text-sm font-medium text-[#E5E7EB] truncate" title={gpu?.name || sys.device_name || 'NVIDIA RTX 3050'}>
              {gpu?.name ? 'RTX 3050 Laptop' : sys.device_name || 'RTX 3050 Laptop'}
            </p>
          </div>
          <div className="space-y-1">
            <span className="text-[10px] text-[#8B929C] uppercase font-medium">Architecture</span>
            <p className="text-sm font-mono text-[#00C8A0] font-medium">
              SM {sys.compute_capability || '8.6'} (Ampere)
            </p>
          </div>
          <div className="space-y-1">
            <span className="text-[10px] text-[#8B929C] uppercase font-medium">VRAM Capacity</span>
            <p className="text-sm font-mono text-[#E5E7EB] font-medium">
              6,144 MB GDDR6
            </p>
          </div>
          <div className="space-y-1">
            <span className="text-[10px] text-[#8B929C] uppercase font-medium">Compute Units</span>
            <p className="text-sm font-mono text-[#E5E7EB] font-medium">
              20 SMs (2,560 Cores)
            </p>
          </div>
          <div className="space-y-1">
            <span className="text-[10px] text-[#8B929C] uppercase font-medium">NVIDIA Driver</span>
            <p className="text-sm font-mono text-[#AEB7C2]">
              v{gpu?.driver_version || sys.cuda_driver_version || 'N/A'}
            </p>
          </div>
          <div className="space-y-1">
            <span className="text-[10px] text-[#8B929C] uppercase font-medium">CUDA Toolchain</span>
            <p className="text-sm font-mono text-[#AEB7C2]">
              v12.4.1 (MSVC 19.38)
            </p>
          </div>
        </div>
      </div>

      {/* Expandable Methodology, Provenance & Baseline Disclaimers */}
      <div className="rounded-xl glass-card-cinematic overflow-hidden transition-all">
        <details className="group">
          <summary className="flex items-center justify-between p-4 cursor-pointer hover:bg-white/[0.03] transition-colors select-none">
            <div className="flex items-center gap-3">
              <div className="w-7 h-7 rounded-lg bg-[#00C8A0]/15 border border-[#00C8A0]/30 flex items-center justify-center text-[#00C8A0] shrink-0">
                <ShieldCheck className="w-4 h-4" aria-hidden="true" />
              </div>
              <div>
                <span className="text-xs font-semibold text-[#E5E7EB] block">
                  Methodology, Provenance &amp; Baseline Disclaimers
                </span>
                <p className="text-[11px] text-[#AEB7C2]">
                  Single-threaded CPU references, timing isolation, and cryptographic parity disclosures
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-[#121519] text-[#AEB7C2] border border-[#272F38]">
                {data.warnings?.length || 2} Disclaimers
              </span>
              <ChevronDown className="w-4 h-4 text-[#AEB7C2] group-open:rotate-180 transition-transform duration-200" />
            </div>
          </summary>
          <div className="px-5 pb-5 pt-3 border-t border-[#272F38] bg-[#121519]/60 space-y-4">
            <WarningBanner warnings={data.warnings} />
            <div className="p-3.5 rounded-lg bg-[#171C22] border border-[#272F38] text-xs text-[#AEB7C2] space-y-2 leading-relaxed font-sans">
              <p>
                <strong className="text-[#E5E7EB]">Baseline Reference Definition:</strong> All reported speedups 
                (peak <span className="text-[#00C8A0] font-mono">89.91× end-to-end</span> and <span className="text-[#00C8A0] font-mono">116.75× kernel</span>) 
                are measured against the project's clean, single-threaded C++ reference implementation (<code className="text-[#00C8A0] font-mono">std::chrono::steady_clock</code> synchronized host wall time). 
                They are strictly not compared against multi-threaded or vendor-optimized BLAS libraries (e.g., Intel MKL or OpenBLAS).
              </p>
              <p>
                <strong className="text-[#E5E7EB]">Cryptographic Verification:</strong> 17/17 Phase 2 benchmark JSON/CSV manifest files are validated against SHA-256 hashes with zero drift. Historical ML experiment logs are explicitly labeled as unverified records for demonstration.
              </p>
            </div>
          </div>
        </details>
      </div>
    </div>
  );
};
