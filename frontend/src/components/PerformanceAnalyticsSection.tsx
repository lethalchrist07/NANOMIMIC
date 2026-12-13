import React, { useState } from 'react';
import { 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  Legend, 
  ResponsiveContainer
} from 'recharts';
import { 
  BarChart3, 
  Layers, 
  TrendingUp
} from 'lucide-react';
import { TrainingResponse } from '../types/api';
import { WarningBanner } from './WarningBanner';
import { ShimmerLoader } from './ui/ShimmerLoader';

interface PerformanceAnalyticsSectionProps {
  data: TrainingResponse | null;
  loading: boolean;
}

export const PerformanceAnalyticsSection: React.FC<PerformanceAnalyticsSectionProps> = ({
  data,
  loading,
}) => {
  const [activeMetric, setActiveMetric] = useState<'throughput' | 'memory' | 'speedup'>('throughput');

  if (loading || !data) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <ShimmerLoader
          label="Loading performance analytics"
          className="text-sm font-sans tracking-wide text-[#AEB7C2]"
        />
      </div>
    );
  }

  // Comparative backend dataset based on verified Stage 2 Milestone 4 & 7 measurements
  const backendComparison = [
    {
      backend: 'CPU_NATIVE (1T)',
      model: 'ResNet-18',
      samplesPerSec: 66.0,
      vramMb: 0,
      speedup: 1.0,
      avgEpochSec: 151.5,
      type: 'CPU Baseline',
    },
    {
      backend: 'GPU_NATIVE (AMP)',
      model: 'ResNet-18',
      samplesPerSec: 1840.0,
      vramMb: 220.5,
      speedup: 27.9,
      avgEpochSec: 5.4,
      type: 'NVIDIA cuDNN',
    },
    {
      backend: 'CPU_NATIVE',
      model: 'CIFAR-10 MLP',
      samplesPerSec: 592.8,
      vramMb: 0,
      speedup: 1.0,
      avgEpochSec: 16.8,
      type: 'CPU Baseline',
    },
    {
      backend: 'GPU_CUSTOM',
      model: 'CIFAR-10 MLP',
      samplesPerSec: 2150.0,
      vramMb: 210.0,
      speedup: 3.6,
      avgEpochSec: 4.6,
      type: 'Custom CUDA',
    },
    {
      backend: 'GPU_NATIVE (PyTorch)',
      model: 'CIFAR-10 MLP',
      samplesPerSec: 2420.0,
      vramMb: 218.0,
      speedup: 4.1,
      avgEpochSec: 4.1,
      type: 'cuBLAS GEMM',
    },
  ];

  return (
    <div id="section-analytics" className="space-y-6 animate-fadeIn font-sans">
      {/* Compact Analytics Metric Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 glass-card-cinematic rounded-xl px-4 py-3">
        <div className="flex items-center gap-2.5 text-xs font-mono text-[#AEB7C2]">
          <BarChart3 className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
          <span className="text-[#E5E7EB] font-semibold">Profiling Dimension</span>
          <span className="text-[#272F38]">&bull;</span>
          <span className="hidden md:inline text-[#8B929C]">Stage 2 Cross-Backend Benchmarks</span>
        </div>

        {/* Metric toggle */}
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1 p-1 rounded-lg bg-[#0E1217] border border-[#AEB7C2]/15 text-xs">
            <button
              onClick={() => setActiveMetric('throughput')}
              className={`px-3 py-1.5 rounded-lg font-medium transition-colors cursor-pointer ${
                activeMetric === 'throughput'
                  ? 'bg-[#00C8A0]/20 text-[#00C8A0] border border-[#00C8A0]/45 font-semibold'
                  : 'text-[#AEB7C2] hover:text-[#E5E7EB]'
              }`}
            >
              Throughput
            </button>
            <button
              onClick={() => setActiveMetric('memory')}
              className={`px-3 py-1.5 rounded-lg font-medium transition-colors cursor-pointer ${
                activeMetric === 'memory'
                  ? 'bg-[#00C8A0]/20 text-[#00C8A0] border border-[#00C8A0]/45 font-semibold'
                  : 'text-[#AEB7C2] hover:text-[#E5E7EB]'
              }`}
            >
              VRAM Footprint
            </button>
            <button
              onClick={() => setActiveMetric('speedup')}
              className={`px-3 py-1.5 rounded-lg font-medium transition-colors cursor-pointer ${
                activeMetric === 'speedup'
                  ? 'bg-[#00C8A0]/20 text-[#00C8A0] border border-[#00C8A0]/45 font-semibold'
                  : 'text-[#AEB7C2] hover:text-[#E5E7EB]'
              }`}
            >
              Speedup Ratio
            </button>
          </div>
        </div>
      </div>

      <WarningBanner warnings={data.warnings} />

      {/* KPI Highlights Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="glass-card-cinematic rounded-xl p-5 space-y-2 interactive-card">
          <span className="text-xs font-medium uppercase text-[#AEB7C2] tracking-wider">
            Peak ResNet Throughput
          </span>
          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#00C8A0] font-mono tabular-nums">1,840</span>
            <span className="text-xs text-[#AEB7C2] font-mono">samples/s</span>
          </div>
          <span className="text-[11px] text-[#8B929C]">
            GPU_NATIVE (AMP) on RTX 3050 Laptop
          </span>
        </div>

        <div className="glass-card-cinematic rounded-xl p-5 space-y-2 interactive-card">
          <span className="text-xs font-medium uppercase text-[#AEB7C2] tracking-wider">
            ResNet-18 GPU Speedup
          </span>
          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#00C8A0] font-mono tabular-nums">27.9x</span>
            <span className="text-xs text-[#AEB7C2] font-mono">vs Host CPU</span>
          </div>
          <span className="text-[11px] text-[#8B929C]">
            5.4s / epoch vs 151.5s on CPU
          </span>
        </div>

        <div className="glass-card-cinematic rounded-xl p-5 space-y-2 interactive-card">
          <span className="text-xs font-medium uppercase text-[#AEB7C2] tracking-wider">
            Custom CUDA Speedup
          </span>
          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#00C8A0] font-mono tabular-nums">3.6x</span>
            <span className="text-xs text-[#AEB7C2] font-mono">on CIFAR MLP</span>
          </div>
          <span className="text-[11px] text-[#8B929C]">
            2,150 samp/s (Tiled GEMM + Fused ReLU)
          </span>
        </div>

        <div className="glass-card-cinematic rounded-xl p-5 space-y-2 interactive-card">
          <span className="text-xs font-medium uppercase text-[#AEB7C2] tracking-wider">
            VRAM Memory Budget
          </span>
          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#E5E7EB] font-mono tabular-nums">220.5</span>
            <span className="text-xs text-[#AEB7C2] font-mono">MB Peak</span>
          </div>
          <span className="text-[11px] text-[#8B929C]">
            Well within 6GB VRAM capacity
          </span>
        </div>
      </div>

      {/* Main Analytics Comparison Chart */}
      <div className="glass-card-cinematic rounded-xl p-5 space-y-4 interactive-card">
        <div className="flex items-center justify-between border-b border-white/10 pb-3">
          <div className="flex items-center gap-2">
            <TrendingUp className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-[#E5E7EB] tracking-normal">
              {activeMetric === 'throughput' && 'Training Throughput: Samples Processed per Second'}
              {activeMetric === 'memory' && 'Peak VRAM Memory Allocation by Execution Engine'}
              {activeMetric === 'speedup' && 'Acceleration Speedup Relative to CPU Baseline'}
            </h2>
          </div>
          <span className="text-xs font-mono text-[#AEB7C2]">
            Real CIFAR-10 Workloads • Target Hardware
          </span>
        </div>

        <div className="h-80 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={backendComparison} margin={{ top: 20, right: 20, left: 0, bottom: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#252A32" />
              <XAxis 
                dataKey="backend" 
                stroke="#5A6270" 
                tick={{ fontSize: 11, fill: '#AEB7C2' }} 
              />
              <YAxis 
                stroke="#5A6270" 
                tick={{ fontSize: 11, fill: '#AEB7C2' }} 
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#0E1217',
                  borderColor: 'rgba(255,255,255,0.12)',
                  borderRadius: '0.5rem',
                  color: '#E5E7EB',
                  fontSize: '11px',
                  fontFamily: 'monospace',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '11px', fontFamily: 'monospace' }} />
              {activeMetric === 'throughput' && (
                <Bar dataKey="samplesPerSec" name="Samples / Sec" fill="#00C8A0" radius={[3, 3, 0, 0]} />
              )}
              {activeMetric === 'memory' && (
                <Bar dataKey="vramMb" name="Peak VRAM (MB)" fill="#C4D1BD" radius={[3, 3, 0, 0]} />
              )}
              {activeMetric === 'speedup' && (
                <Bar dataKey="speedup" name="Speedup (x vs CPU)" fill="#00C8A0" radius={[3, 3, 0, 0]} />
              )}
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Cross-Backend Comparative Audit Table */}
      <div className="glass-card-cinematic rounded-xl p-5 space-y-4 interactive-card">
        <div className="flex items-center justify-between border-b border-white/10 pb-3">
          <div className="flex items-center gap-2">
            <Layers className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
            <h3 className="text-sm font-semibold text-[#E5E7EB]">
              Backend Execution Profiling Evidence
            </h3>
          </div>
          <span className="text-xs font-mono text-[#AEB7C2]">
            Validated CIFAR-10 Datasets
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead>
              <tr className="border-b border-white/10 text-[#AEB7C2] uppercase text-[10px] tracking-wider font-sans">
                <th className="pb-2.5 font-semibold">Model Architecture</th>
                <th className="pb-2.5 font-semibold">Backend Engine</th>
                <th className="pb-2.5 font-semibold">Throughput</th>
                <th className="pb-2.5 font-semibold">Avg Epoch Time</th>
                <th className="pb-2.5 font-semibold">Speedup vs CPU</th>
                <th className="pb-2.5 font-semibold">VRAM Usage</th>
                <th className="pb-2.5 font-semibold">Classification</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/10">
              {backendComparison.map((row, idx) => (
                <tr key={idx} className="hover:bg-white/[0.03] transition-colors">
                  <td className="py-2.5 text-[#E5E7EB] font-medium font-sans">{row.model}</td>
                  <td className="py-2.5 text-[#C4D1BD] font-medium">{row.backend}</td>
                  <td className="py-2.5 text-[#00C8A0] font-medium">{row.samplesPerSec.toLocaleString()} samp/s</td>
                  <td className="py-2.5 text-[#AEB7C2]">{row.avgEpochSec}s</td>
                  <td className="py-2.5 text-[#E5E7EB] font-medium">{row.speedup}x</td>
                  <td className="py-2.5 text-[#AEB7C2]">{row.vramMb > 0 ? `${row.vramMb} MB` : '0 MB (RAM)'}</td>
                  <td className="py-2.5">
                    <span className="px-2 py-0.5 rounded text-[10px] font-sans bg-[#0E1217] text-[#AEB7C2] border border-white/10">
                      {row.type}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
