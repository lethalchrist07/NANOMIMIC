import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Flame,
  Layers,
  ShieldCheck,
  Sparkles,
  Zap,
} from 'lucide-react';
import { SectionTab } from '../../types/navigation';
import { HardwareResponse, OverviewResponse } from '../../types/api';
import { MetalButton } from './MetalButton';
import { NanomimicWordmark } from '../brand/NanomimicBrand';
import { KineticTextReveal } from './KineticTextReveal';
import { GpuVisualMode } from './GpuProcessorFallback';

interface GpuHeroStageProps {
  overviewData: OverviewResponse | null;
  hardwareData: HardwareResponse | null;
  gpuMode?: GpuVisualMode;
  onSwitchGpuMode?: (mode: GpuVisualMode) => void;
  onNavigateTab: (tab: SectionTab) => void;
}

interface OrbitCardSpec {
  tab: SectionTab;
  indexLabel: string;
  title: string;
  tag: string;
  statLabel: string;
  statValue: string;
  description: string;
  ctaLabel: string;
  icon: React.FC<{ className?: string; 'aria-hidden'?: boolean | 'true' | 'false' }>;
  accentBorder: string;
  glowGradient: string;
}

export const GpuHeroStage: React.FC<GpuHeroStageProps> = ({
  overviewData,
  hardwareData,
  gpuMode = 'cuda_core',
  onSwitchGpuMode,
  onNavigateTab,
}) => {
  const [activeCardIdx, setActiveCardIdx] = useState<number>(0);
  const [carouselPaused, setCarouselPaused] = useState<boolean>(false);
  const [compactViewport, setCompactViewport] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth < 768 : false
  );
  const [reducedMotion, setReducedMotion] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  });

  const marqueeDriftRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const onResize = () => setCompactViewport(window.innerWidth < 768);
    window.addEventListener('resize', onResize, { passive: true });

    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReducedMotion(mq.matches);
    const mqHandler = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener('change', mqHandler);

    return () => {
      window.removeEventListener('resize', onResize);
      mq.removeEventListener('change', mqHandler);
    };
  }, []);

  // Dynamically derive runtime metrics without hardcoding specific hardware architecture constants
  const sysInfo = overviewData?.system_info;
  const gpu = hardwareData?.gpus?.[0];
  const runtimeDeviceLabel =
    gpu?.name || sysInfo?.device_name || 'GPU Acceleration Runtime';
  const computeCapability = sysInfo?.compute_capability
    ? `SM ${sysInfo.compute_capability}`
    : null;
  const cudaVersion = sysInfo?.cuda_driver_version
    ? `CUDA v${sysInfo.cuda_driver_version}`
    : null;

  const peakKernelSpeedup = (overviewData?.benchmark_rows || []).reduce(
    (max, r) => Math.max(max, r.kernel_speedup || 0),
    0
  );
  const peakGflops = (overviewData?.benchmark_rows || []).reduce(
    (max, r) => Math.max(max, r.gflops || 0),
    0
  );
  const parityBadgeText =
    overviewData && overviewData.benchmark_count > 0
      ? `${overviewData.benchmark_passed}/${overviewData.benchmark_count} KERNELS VERIFIED`
      : 'SHA-256 INTEGRITY AUDIT';

  const utilPct =
    gpu?.utilization_percent !== null && gpu?.utilization_percent !== undefined
      ? `${Math.round(gpu.utilization_percent)}%`
      : '--%';
  const tempVal =
    gpu?.temperature_c !== null && gpu?.temperature_c !== undefined
      ? `${Math.round(gpu.temperature_c)}°C`
      : '--°C';

  const orbitCards: OrbitCardSpec[] = [
    {
      tab: 'cuda_lab',
      indexLabel: '01 / PRIORITY LAB',
      title: 'CUDA Performance Lab',
      tag: 'Bare-Metal C++',
      statLabel: 'Measured Kernel Speedup',
      statValue: peakKernelSpeedup > 0 ? `${peakKernelSpeedup.toFixed(2)}x` : 'SRAM Tiled',
      description:
        'Custom CUDA C++ kernels, 16×16 shared-memory GEMM, Tensor Core WMMA & Config A–D telemetry benchmarks.',
      ctaLabel: 'Open CUDA Lab',
      icon: Cpu,
      accentBorder: 'border-[#00C8A0]/55',
      glowGradient:
        'linear-gradient(180deg, rgba(23, 28, 34, 0.94) 0%, rgba(12, 16, 21, 0.97) 100%)',
    },
    {
      tab: 'training_studio',
      indexLabel: '02 / NEURAL TRAINING',
      title: 'AI Training Studio',
      tag: '3-Backend Engine',
      statLabel: 'Peak Compute Ceiling',
      statValue: peakGflops > 0 ? `${peakGflops.toFixed(1)} GFLOPS` : 'AMP FP16',
      description:
        'Orchestrate CIFAR-10 & custom CUDA MLP jobs across CPU_NATIVE, GPU_NATIVE FP16, and handcrafted GPU_CUSTOM kernels.',
      ctaLabel: 'Launch Studio',
      icon: Flame,
      accentBorder: 'border-[#AEB7C2]/50',
      glowGradient:
        'linear-gradient(180deg, rgba(23, 28, 34, 0.94) 0%, rgba(12, 16, 21, 0.97) 100%)',
    },
    {
      tab: 'inference',
      indexLabel: '03 / LIVE INFERENCE',
      title: 'Inference Playground',
      tag: 'Vision & LLM',
      statLabel: 'Runtime Evaluation',
      statValue: 'Real-Time ms',
      description:
        'Run real CIFAR-10 ResNet-18 classifications and generative causal Transformer decoding directly on GPU checkpoints.',
      ctaLabel: 'Run Inference',
      icon: Sparkles,
      accentBorder: 'border-[#00C8A0]/45',
      glowGradient:
        'linear-gradient(180deg, rgba(23, 28, 34, 0.94) 0%, rgba(12, 16, 21, 0.97) 100%)',
    },
    {
      tab: 'gpu_monitoring',
      indexLabel: '04 / NVML TELEMETRY',
      title: 'Live GPU Telemetry',
      tag: 'Hardware Probes',
      statLabel: 'Live Utilization / Temp',
      statValue: `${utilPct} · ${tempVal}`,
      description:
        'Continuous sub-second NVML hardware sampling for die temperature, VRAM footprint, SM load, and power draw.',
      ctaLabel: 'Inspect Hardware',
      icon: Activity,
      accentBorder: 'border-[#AEB7C2]/50',
      glowGradient:
        'linear-gradient(180deg, rgba(23, 28, 34, 0.94) 0%, rgba(12, 16, 21, 0.97) 100%)',
    },
  ];

  useEffect(() => {
    if (carouselPaused || reducedMotion) return;
    const timer = window.setInterval(() => {
      setActiveCardIdx((prev) => (prev + 1) % orbitCards.length);
    }, 5500);
    return () => window.clearInterval(timer);
  }, [carouselPaused, reducedMotion, orbitCards.length]);

  const stepCard = (dir: -1 | 1) => {
    setActiveCardIdx((prev) => (prev + dir + orbitCards.length) % orbitCards.length);
  };

  const getCyclicOffset = (idx: number): number => {
    const total = orbitCards.length;
    let diff = idx - activeCardIdx;
    if (diff > total / 2) diff -= total;
    if (diff < -total / 2) diff += total;
    return diff;
  };

  return (
    <section
      aria-label="NANOMIMIC GPU Acceleration Showcase"
      className="relative w-full rounded-[28px] sm:rounded-[34px] border border-[#AEB7C2]/15 bg-[#080A0D]/32 backdrop-blur-[2px] overflow-hidden pt-24 sm:pt-28 pb-8 sm:pb-10 px-4 sm:px-8 lg:px-10 flex flex-col justify-between min-h-[680px] shadow-[0_32px_90px_-24px_rgba(0,0,0,0.92)]"
    >
      {/* Subtle Obsidian Radial Scrim Behind Top Typography */}
      <div
        className="absolute inset-0 pointer-events-none z-[1] bg-[radial-gradient(ellipse_62%_56%_at_24%_22%,rgba(8,10,13,0.72)_0%,transparent_74%)]"
        aria-hidden="true"
      />

      {/* Restrained Giant Kinetic Marquee Backdrop */}
      <div
        ref={marqueeDriftRef}
        className="absolute top-[52%] sm:top-[50%] left-0 right-0 -translate-y-1/2 pointer-events-none z-[2] marquee-mask overflow-hidden select-none"
        aria-hidden="true"
      >
        <div className="animate-hero-marquee font-display text-[3.25rem] sm:text-[5.75rem] lg:text-[7.5rem] font-extrabold tracking-tight uppercase whitespace-nowrap leading-none text-[#E5E7EB]/[0.03]">
          <span className="px-6">CUDA C++ KERNELS</span>
          <span className="text-[#00C8A0]/25 px-4">&bull;</span>
          <span className="px-6">SPEED WITHOUT COMPROMISE</span>
          <span className="text-[#AEB7C2]/20 px-4">&bull;</span>
          <span className="px-6">TENSOR CORES</span>
          <span className="text-[#00C8A0]/25 px-4">&bull;</span>
          <span className="px-6">ZERO SYNTHETIC MOCKS</span>
          <span className="text-[#AEB7C2]/20 px-4">&bull;</span>
          <span className="px-6">CUDA C++ KERNELS</span>
          <span className="text-[#00C8A0]/25 px-4">&bull;</span>
          <span className="px-6">SPEED WITHOUT COMPROMISE</span>
          <span className="text-[#AEB7C2]/20 px-4">&bull;</span>
          <span className="px-6">TENSOR CORES</span>
          <span className="text-[#00C8A0]/25 px-4">&bull;</span>
          <span className="px-6">ZERO SYNTHETIC MOCKS</span>
          <span className="text-[#AEB7C2]/20 px-4">&bull;</span>
        </div>
      </div>

      {/* =========================================================================
          TOP EDITORIAL ROW: Wordmark, Runtime Pill, Primary Headline & CTAs
          ========================================================================= */}
      <div className="relative z-20 flex flex-col lg:flex-row lg:items-end justify-between gap-6">
        <div className="space-y-4 max-w-2xl">
          <div className="flex flex-wrap items-center gap-3">
            <NanomimicWordmark className="h-4 sm:h-5 w-auto shrink-0" />
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full glass-card-cinematic text-[11px] font-mono max-w-full min-w-0">
              <span className="w-2 h-2 rounded-full bg-[#00C8A0] animate-pulse shrink-0" />
              <span className="text-[#E5E7EB] font-medium truncate min-w-0">
                {runtimeDeviceLabel}
              </span>
              {computeCapability && (
                <>
                  <span className="text-[#272F38] shrink-0">&bull;</span>
                  <span className="text-[#00C8A0] font-semibold shrink-0">{computeCapability}</span>
                </>
              )}
              {cudaVersion && (
                <>
                  <span className="text-[#272F38] hidden sm:inline shrink-0">&bull;</span>
                  <span className="text-[#AEB7C2] hidden sm:inline shrink-0">{cudaVersion}</span>
                </>
              )}
            </div>
          </div>

          <h1 className="font-display text-4xl sm:text-5xl lg:text-[4rem] font-bold tracking-tight leading-[0.98] text-[#E5E7EB]">
            <KineticTextReveal
              text="Bare-Metal"
              className="inline-block mr-3"
              charClassName="text-gradient-hero"
              staggerMs={30}
            />
            <KineticTextReveal
              text="GPU Compute"
              className="inline-block"
              charClassName="text-gradient-nvidia"
              staggerMs={28}
              baseDelayMs={130}
            />
          </h1>

          <p className="text-sm sm:text-base text-[#AEB7C2] max-w-xl leading-relaxed font-sans">
            High-contrast CUDA C++ execution, three-backend neural training, live NVML telemetry, and
            cryptographically audited inference unified on one interactive canvas.
          </p>
        </div>

        {/* 3D Core Shader Mode Switcher (No Duplicate Navigation CTAs) */}
        <div className="flex flex-col items-start lg:items-end gap-2 shrink-0">
          <span className="text-[10px] font-mono uppercase tracking-[0.16em] text-[#8B929C] hidden lg:block">
            3D Core Visualization
          </span>
          <div
            className="inline-flex items-center p-1 rounded-full bg-[#0E1217]/90 border border-[#AEB7C2]/15 backdrop-blur-md"
            role="group"
            aria-label="3D GPU core visualization mode"
          >
            <button
              type="button"
              data-gpu-mode="cuda_core"
              onClick={() => onSwitchGpuMode?.('cuda_core')}
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-mono transition-all cursor-pointer ${
                gpuMode === 'cuda_core'
                  ? 'bg-[#171C22] text-[#E5E7EB] border border-[#AEB7C2]/45 shadow-sm'
                  : 'text-[#8B929C] hover:text-[#E5E7EB] border border-transparent'
              }`}
            >
              <Zap className="w-3.5 h-3.5 text-[#AEB7C2] shrink-0" aria-hidden="true" />
              <span>CUDA Core</span>
            </button>
            <button
              type="button"
              data-gpu-mode="tensor_core"
              onClick={() => onSwitchGpuMode?.('tensor_core')}
              className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full text-xs font-mono transition-all cursor-pointer ${
                gpuMode === 'tensor_core'
                  ? 'bg-[#00C8A0]/18 text-[#E5E7EB] border border-[#00C8A0]/50 shadow-sm'
                  : 'text-[#8B929C] hover:text-[#E5E7EB] border border-transparent'
              }`}
            >
              <Layers className="w-3.5 h-3.5 text-[#00C8A0] shrink-0" aria-hidden="true" />
              <span>Tensor Core</span>
            </button>
          </div>
        </div>
      </div>

      {/* =========================================================================
          CENTER STAGE: Clean 3D Perspective Orbiting Workspace Carousel
          ========================================================================= */}
      <div
        className="relative z-20 my-6 sm:my-8 flex flex-col items-center"
        onMouseEnter={() => setCarouselPaused(true)}
        onMouseLeave={() => setCarouselPaused(false)}
      >
        <div className="hero-3d-stage relative w-full h-[320px] sm:h-[346px] flex items-center justify-center overflow-x-clip py-4">
          {orbitCards.map((card, idx) => {
            const offset = getCyclicOffset(idx);
            const isCenter = offset === 0;
            const isHiddenBack = Math.abs(offset) > 1 || (compactViewport && !isCenter);
            const CardIcon = card.icon;

            const tx = offset * (compactViewport ? 220 : 315);
            const tz = isCenter ? 70 : -110;
            const ry = offset * (compactViewport ? -14 : -20);
            const sc = isCenter ? 1 : isHiddenBack ? 0.72 : 0.84;
            const op = isHiddenBack ? 0 : isCenter ? 1 : 0.34;

            return (
              <div
                key={card.tab}
                role="button"
                tabIndex={isHiddenBack ? -1 : 0}
                aria-label={`${card.title} showcase card`}
                onClick={() => {
                  if (isCenter) {
                    onNavigateTab(card.tab);
                  } else {
                    setActiveCardIdx(idx);
                  }
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    if (isCenter) onNavigateTab(card.tab);
                    else setActiveCardIdx(idx);
                  }
                }}
                style={{
                  transform: `translate3d(${tx}px, 0, ${tz}px) rotateY(${ry}deg) scale(${sc})`,
                  opacity: op,
                  zIndex: isCenter ? 30 : isHiddenBack ? 5 : 20,
                  background: card.glowGradient,
                  pointerEvents: isHiddenBack ? 'none' : 'auto',
                }}
                className={`hero-3d-card absolute w-[288px] sm:w-[344px] h-[270px] sm:h-[292px] rounded-[24px] p-5 sm:p-6 flex flex-col justify-between cursor-pointer backdrop-blur-xl ${
                  isCenter
                    ? `border ${card.accentBorder} shadow-[0_28px_70px_-14px_rgba(0,0,0,0.92),0_0_28px_-10px_rgba(0,200,160,0.22)]`
                    : 'border border-[#AEB7C2]/16 shadow-[0_20px_50px_-16px_rgba(0,0,0,0.88)] hover:border-[#AEB7C2]/35'
                }`}
              >
                {/* Card Header */}
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <div className="w-10 h-10 rounded-xl bg-[#0E1217] border border-[#AEB7C2]/25 flex items-center justify-center text-[#00C8A0] shrink-0">
                      <CardIcon className="w-5 h-5" aria-hidden="true" />
                    </div>
                    <div className="min-w-0">
                      <span className="block text-[10px] font-mono uppercase tracking-[0.16em] text-[#00C8A0]">
                        {card.indexLabel}
                      </span>
                      <span className="block text-xs font-mono text-[#AEB7C2] truncate">
                        {card.tag}
                      </span>
                    </div>
                  </div>
                  <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-[#0E1217] border border-[#AEB7C2]/18 text-[#E5E7EB] shrink-0">
                    #{idx + 1}
                  </span>
                </div>

                {/* Card Core Content */}
                <div className="space-y-2 my-auto py-2">
                  <h2 className="font-display text-xl sm:text-2xl font-bold text-[#E5E7EB] tracking-tight leading-tight">
                    {card.title}
                  </h2>
                  <p className="text-xs text-[#AEB7C2] leading-relaxed line-clamp-3">
                    {card.description}
                  </p>
                </div>

                {/* Card Stat & Action Footer */}
                <div className="pt-3 border-t border-[#AEB7C2]/14 flex items-center justify-between gap-2">
                  <div className="min-w-0">
                    <span className="block text-[10px] font-mono uppercase tracking-wider text-[#8B929C]">
                      {card.statLabel}
                    </span>
                    <span className="block text-sm font-bold font-mono text-[#E5E7EB] tabular-nums truncate">
                      {card.statValue}
                    </span>
                  </div>
                  <MetalButton
                    preset={isCenter ? 'emerald' : 'titanium'}
                    heightPx={34}
                    ringPx={2}
                    onClick={(e) => {
                      e.stopPropagation();
                      onNavigateTab(card.tab);
                    }}
                    className="text-xs shrink-0"
                  >
                    <span>{card.ctaLabel}</span>
                    <ArrowRight className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  </MetalButton>
                </div>
              </div>
            );
          })}
        </div>

        {/* Carousel Controls */}
        <div className="flex items-center gap-3 mt-1">
          <button
            type="button"
            onClick={() => stepCard(-1)}
            aria-label="Previous featured workspace"
            title="Previous featured workspace"
            className="w-9 h-9 rounded-full glass-card-cinematic flex items-center justify-center text-[#E5E7EB] hover:border-[#00C8A0]/55 hover:text-[#00C8A0] transition-colors cursor-pointer"
          >
            <ChevronLeft className="w-4 h-4" aria-hidden="true" />
          </button>

          <div className="flex items-center gap-1.5 px-2" role="tablist" aria-label="Featured workspaces">
            {orbitCards.map((card, idx) => (
              <button
                key={card.tab}
                type="button"
                role="tab"
                aria-selected={idx === activeCardIdx}
                aria-label={`Focus ${card.title}`}
                onClick={() => setActiveCardIdx(idx)}
                className={`h-2 rounded-full transition-all duration-300 cursor-pointer ${
                  idx === activeCardIdx
                    ? 'w-7 bg-[#00C8A0] shadow-[0_0_10px_rgba(0,200,160,0.65)]'
                    : 'w-2 bg-[#AEB7C2]/30 hover:bg-[#AEB7C2]/55'
                }`}
              />
            ))}
          </div>

          <button
            type="button"
            onClick={() => stepCard(1)}
            aria-label="Next featured workspace"
            title="Next featured workspace"
            className="w-9 h-9 rounded-full glass-card-cinematic flex items-center justify-center text-[#E5E7EB] hover:border-[#00C8A0]/55 hover:text-[#00C8A0] transition-colors cursor-pointer"
          >
            <ChevronRight className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* =========================================================================
          BOTTOM METADATA STRIP
          ========================================================================= */}
      <div className="relative z-20 pt-4 border-t border-[#AEB7C2]/14 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-3 font-mono text-[#AEB7C2]">
          <span className="inline-flex items-center gap-2 text-[#00C8A0] font-semibold">
            <ShieldCheck className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
            <span>{parityBadgeText}</span>
          </span>
          <span className="text-[#272F38]">&bull;</span>
          <span className="text-[#E5E7EB]">NANOMIMIC Titanium Engine</span>
        </div>

        <span className="font-mono text-[11px] text-[#8B929C]">
          Select any card above or use the top bar to open a workspace
        </span>
      </div>
    </section>
  );
};
