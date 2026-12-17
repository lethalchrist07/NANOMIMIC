import React, { Suspense, useState, useEffect, useCallback, useRef } from 'react';
import gsap from 'gsap';
import { SectionTab } from './types/navigation';
import { CommandBar } from './components/CommandBar';
import { OverviewSection } from './components/OverviewSection';
import { GpuMonitoringSection } from './components/GpuMonitoringSection';
import { TrainingStudio } from './components/training/TrainingStudio';
import { ModelRegistrySection } from './components/ModelRegistrySection';
import { CudaLabSection } from './components/CudaLabSection';
import { PerformanceAnalyticsSection } from './components/PerformanceAnalyticsSection';
import { InferencePlaygroundSection } from './components/InferencePlaygroundSection';
import { VerificationSection } from './components/VerificationSection';
import { GpuHeroStage } from './components/cinematic/GpuHeroStage';
import { ComputeCenterpiece } from './components/showcase/ComputeCenterpiece';
import { SectionShell } from './components/cinematic/SectionShell';
import { GpuProcessorFallback, GpuVisualMode } from './components/cinematic/GpuProcessorFallback';
import { api } from './services/api';
import { trainingApi } from './services/trainingApi';
import {
  OverviewResponse,
  BenchmarkResponse,
  TrainingResponse,
  InferenceResponse,
  HardwareResponse,
  VerificationResponse,
  HealthResponse,
} from './types/api';
import { TrainingJobResponse } from './types/training';
import {
  Activity,
  BarChart3,
  Box,
  Cpu,
  Flame,
  LayoutDashboard,
  Server,
  Shield,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { NanomimicEmblem } from './components/brand/NanomimicBrand';

const LazyGpuProcessorCanvas = React.lazy(() => import('./components/cinematic/GpuProcessorCanvas'));

const VALID_TABS: SectionTab[] = [
  'showcase',
  'overview',
  'gpu_monitoring',
  'training_studio',
  'model_registry',
  'cuda_lab',
  'analytics',
  'inference',
  'verification',
];

const getInitialTab = (): SectionTab => {
  if (typeof window === 'undefined') return 'showcase';
  const path = window.location.pathname.replace(/^\/+/, '').split('/')[0];
  const hash = window.location.hash.replace(/^#(?:anchor-)?/, '');
  if (VALID_TABS.includes(path as SectionTab)) return path as SectionTab;
  if (VALID_TABS.includes(hash as SectionTab)) return hash as SectionTab;
  return 'showcase';
};

export const App: React.FC = () => {
  const [activeTab, setActiveTabState] = useState<SectionTab>(getInitialTab);
  const [gpuMode, setGpuMode] = useState<GpuVisualMode>('cuda_core');
  const [sweepKey, setSweepKey] = useState<number>(0);
  const [reducedMotion, setReducedMotion] = useState<boolean>(() =>
    typeof window !== 'undefined'
      ? window.matchMedia('(prefers-reduced-motion: reduce)').matches
      : false
  );

  const scrollProgressRef = useRef<HTMLDivElement | null>(null);

  // Shared refs for the site-wide subtle revolving Titanium particle background
  const currentMouseRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const spinDegRef = useRef<number>(0);
  const blowUpRef = useRef<number>(0);
  const isSwitchingModeRef = useRef<boolean>(false);

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReducedMotion(mq.matches);
    const onMq = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener('change', onMq);
    return () => mq.removeEventListener('change', onMq);
  }, []);

  const switchGpuMode = useCallback(
    (targetMode: GpuVisualMode) => {
      if (targetMode === gpuMode || isSwitchingModeRef.current) return;
      if (reducedMotion) {
        setGpuMode(targetMode);
        return;
      }
      isSwitchingModeRef.current = true;
      const spinObj = { val: 0, burst: 0 };
      gsap.to(spinObj, {
        val: 220,
        burst: 0.11,
        duration: 0.5,
        ease: 'power2.in',
        onUpdate: () => {
          spinDegRef.current = spinObj.val;
          blowUpRef.current = spinObj.burst;
        },
        onComplete: () => {
          setGpuMode(targetMode);
          gsap.to(spinObj, {
            val: 440,
            burst: 0,
            duration: 1.15,
            ease: 'power3.out',
            onUpdate: () => {
              spinDegRef.current = spinObj.val;
              blowUpRef.current = spinObj.burst;
            },
            onComplete: () => {
              spinDegRef.current = 0;
              blowUpRef.current = 0;
              isSwitchingModeRef.current = false;
            },
          });
        },
      });
    },
    [gpuMode, reducedMotion]
  );

  // Dedicated Same-Tab Route Switch (Sweeps + Smoothly Transitions into Target Page at Top)
  const navigateToTab = useCallback((tab: SectionTab, updateHistory = true) => {
    setActiveTabState(tab);

    if (typeof window !== 'undefined') {
      const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      if (!reduced) {
        setSweepKey((k) => k + 1);
        // Subtle 3D orb swirl impulse on page switch
        const impulse = { deg: spinDegRef.current };
        gsap.to(impulse, {
          deg: impulse.deg + 45,
          duration: 0.65,
          ease: 'power2.out',
          onUpdate: () => {
            spinDegRef.current = impulse.deg;
          },
        });
      }

      window.scrollTo({ top: 0, left: 0, behavior: 'auto' });

      if (updateHistory) {
        const targetPath = tab === 'showcase' ? '/' : `/${tab}`;
        if (window.location.pathname !== targetPath) {
          window.history.pushState({ tab }, '', targetPath);
        }
      }
    }
  }, []);

  // Sync page view on browser back/forward buttons
  useEffect(() => {
    const handlePopState = () => {
      const path = window.location.pathname.replace(/^\/+/, '').split('/')[0];
      if (path && VALID_TABS.includes(path as SectionTab)) {
        navigateToTab(path as SectionTab, false);
      } else if (!path) {
        navigateToTab('showcase', false);
      }
    };
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, [navigateToTab]);

  // Lightweight hairline scroll progress indicator for the active page
  useEffect(() => {
    const onScroll = () => {
      const bar = scrollProgressRef.current;
      if (!bar) return;
      const docHeight = document.documentElement.scrollHeight - window.innerHeight;
      const progress = docHeight > 0 ? Math.min(1, Math.max(0, window.scrollY / docHeight)) : 0;
      bar.style.transform = `scaleX(${progress})`;
    };
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
    return () => window.removeEventListener('scroll', onScroll);
  }, [activeTab]);

  // Health
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<boolean>(false);

  // Section Data
  const [overviewData, setOverviewData] = useState<OverviewResponse | null>(null);
  const [overviewLoading, setOverviewLoading] = useState<boolean>(true);

  const [benchmarksData, setBenchmarksData] = useState<BenchmarkResponse | null>(null);
  const [benchmarksLoading, setBenchmarksLoading] = useState<boolean>(true);

  const [trainingData, setTrainingData] = useState<TrainingResponse | null>(null);
  const [trainingLoading, setTrainingLoading] = useState<boolean>(true);

  const [inferenceData, setInferenceData] = useState<InferenceResponse | null>(null);
  const [inferenceLoading, setInferenceLoading] = useState<boolean>(true);

  const [hardwareData, setHardwareData] = useState<HardwareResponse | null>(null);
  const [hardwareLoading, setHardwareLoading] = useState<boolean>(true);
  const [autoRefreshHardware, setAutoRefreshHardware] = useState<boolean>(true);
  const [isRefreshingHardware, setIsRefreshingHardware] = useState<boolean>(false);

  const [verificationData, setVerificationData] = useState<VerificationResponse | null>(null);
  const [verificationLoading, setVerificationLoading] = useState<boolean>(true);

  const [recentJob, setRecentJob] = useState<TrainingJobResponse | null>(null);

  const checkHealth = useCallback(async () => {
    try {
      const h = await api.getHealth();
      setHealth(h);
      setHealthError(false);
      if (h.mode === 'owner') {
        await api.getOwnerSession().catch(() => {});
      }
    } catch (err: any) {
      if (err?.isNetworkError || (err?.status && [502, 503, 504].includes(err.status))) {
        setHealthError(true);
      } else {
        console.warn('Health check non-fatal response:', err?.message || err);
      }
    }
  }, []);

  const fetchHardware = useCallback(async () => {
    setIsRefreshingHardware(true);
    try {
      const data = await api.getHardware();
      setHardwareData(data);
    } catch (err) {
      console.error('Failed to fetch hardware telemetry:', err);
    } finally {
      setHardwareLoading(false);
      setIsRefreshingHardware(false);
    }
  }, []);

  const fetchLatestJob = useCallback(async () => {
    try {
      const res = await trainingApi.listJobs({ limit: 1 });
      if (res.jobs && res.jobs.length > 0) {
        setRecentJob(res.jobs[0]);
      }
    } catch (err) {
      console.error('Failed to fetch latest job:', err);
    }
  }, []);

  useEffect(() => {
    checkHealth();

    api.getOverview()
      .then(setOverviewData)
      .catch(console.error)
      .finally(() => setOverviewLoading(false));

    api.getBenchmarks()
      .then(setBenchmarksData)
      .catch(console.error)
      .finally(() => setBenchmarksLoading(false));

    api.getTraining()
      .then(setTrainingData)
      .catch(console.error)
      .finally(() => setTrainingLoading(false));

    api.getInference()
      .then(setInferenceData)
      .catch(console.error)
      .finally(() => setInferenceLoading(false));

    fetchHardware();
    fetchLatestJob();

    api.getVerification()
      .then(setVerificationData)
      .catch(console.error)
      .finally(() => setVerificationLoading(false));
  }, [checkHealth, fetchHardware, fetchLatestJob]);

  useEffect(() => {
    if (!autoRefreshHardware) return;

    const interval = setInterval(() => {
      fetchHardware();
      checkHealth();
      fetchLatestJob();
    }, 3000);

    return () => clearInterval(interval);
  }, [autoRefreshHardware, fetchHardware, checkHealth, fetchLatestJob]);

  // Keyboard navigation shortcuts [0, s, 1 - 8]
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return;

      const keyMap: Record<string, SectionTab> = {
        '0': 'showcase',
        's': 'showcase',
        'S': 'showcase',
        '1': 'overview',
        '2': 'gpu_monitoring',
        '3': 'training_studio',
        '4': 'model_registry',
        '5': 'cuda_lab',
        '6': 'analytics',
        '7': 'inference',
        '8': 'verification',
      };

      if (keyMap[e.key]) {
        navigateToTab(keyMap[e.key]);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [navigateToTab]);

  const gpuName =
    hardwareData?.gpus?.[0]?.name ||
    overviewData?.system_info?.device_name ||
    'GPU Acceleration Runtime';
  const computeCapability = overviewData?.system_info?.compute_capability
    ? `SM ${overviewData.system_info.compute_capability}`
    : 'CUDA Compute Engine';
  const isPublicDemo = health?.mode === 'public-demo';
  const isHealthLoading = !health && !healthError;

  return (
    <div className="min-h-screen overflow-x-clip bg-[#080A0D] text-[#E5E7EB] flex flex-col font-sans selection:bg-[#00C8A0] selection:text-[#080A0D] relative">
      {/* Site-Wide Subtle Revolving Titanium Particle Canvas (Fixed Across Every Page View) */}
      <div
        id="site-wide-titanium-bg"
        className="fixed inset-0 z-0 pointer-events-none select-none"
        aria-hidden="true"
      >
        <Suspense fallback={<GpuProcessorFallback mode={gpuMode} className="opacity-35" />}>
          <LazyGpuProcessorCanvas
            mode={gpuMode}
            mouseRef={currentMouseRef}
            spinDegRef={spinDegRef}
            blowUpRef={blowUpRef}
            reducedMotion={reducedMotion}
          />
        </Suspense>
      </div>

      {/* Top Scroll Progress Indicator */}
      <div
        ref={scrollProgressRef}
        className="fixed top-0 left-0 right-0 h-[2px] z-50 scroll-progress-bar pointer-events-none"
        style={{ transform: 'scaleX(0)' }}
        aria-hidden="true"
      />

      {/* Distinct Same-Tab Page Switch Sweep Beam */}
      {sweepKey > 0 && !reducedMotion && (
        <div
          key={sweepKey}
          className="fixed top-0 left-0 right-0 h-[3px] z-50 pointer-events-none overflow-hidden"
          aria-hidden="true"
        >
          <div className="w-[42%] h-full section-sweep-beam" />
        </div>
      )}

      {/* Centered Floating Glass Pill Navbar */}
      <CommandBar
        activeTab={activeTab}
        onSelectTab={(tab) => navigateToTab(tab)}
        health={health}
        healthError={healthError}
        hardwareData={hardwareData}
        onRefreshHardware={fetchHardware}
        isRefreshing={isRefreshingHardware}
        onRefreshHealth={checkHealth}
      />

      {/* Dedicated Single-Page View Per Route (Opens Cleanly in the Same Tab) */}
      <main className="relative z-10 flex-1 w-full max-w-[1380px] mx-auto px-3 sm:px-6 lg:px-8 pt-4 pb-12">
        {activeTab === 'showcase' && (
          <div id="anchor-showcase" data-section-tab="showcase" className="page-view-enter">
            <GpuHeroStage
              overviewData={overviewData}
              hardwareData={hardwareData}
              gpuMode={gpuMode}
              onSwitchGpuMode={switchGpuMode}
              onNavigateTab={(tab) => navigateToTab(tab)}
            />
          </div>
        )}

        {activeTab === 'cuda_lab' && (
          <SectionShell
            key="cuda_lab"
            tab="cuda_lab"
            kicker="01 / PRIORITY WORKSPACE"
            badgeText="Bare-Metal CUDA C++"
            title="CUDA Performance Laboratory"
            subtitle="Measured kernel benchmarks, 16×16 SRAM tiling pipeline, Tensor Core WMMA & Config A–D telemetry."
            icon={Cpu}
            onBackHome={() => navigateToTab('showcase')}
          >
            <CudaLabSection
              data={benchmarksData}
              loading={benchmarksLoading}
              isPublicDemo={isPublicDemo}
              siliconPipeline={
                <ComputeCenterpiece onExploreEngine={() => navigateToTab('training_studio')} />
              }
            />
          </SectionShell>
        )}

        {activeTab === 'training_studio' && (
          <SectionShell
            key="training_studio"
            tab="training_studio"
            kicker="02 / NEURAL TRAINING"
            badgeText="Three-Backend Pipeline"
            title="AI Training Studio"
            subtitle="Configure and launch PyTorch CPU, AMP FP16 GPU Native, and custom CUDA C++ training jobs."
            icon={Flame}
            onBackHome={() => navigateToTab('showcase')}
          >
            <TrainingStudio
              isPublicDemo={isPublicDemo}
              isHealthLoading={isHealthLoading}
            />
          </SectionShell>
        )}

        {activeTab === 'inference' && (
          <SectionShell
            key="inference"
            tab="inference"
            kicker="03 / LIVE INFERENCE"
            badgeText="Vision & Causal LLM"
            title="Inference Playground"
            subtitle="Evaluate trained CIFAR-10 ResNet-18 checkpoints and causal Transformer token decoding."
            icon={Sparkles}
            onBackHome={() => navigateToTab('showcase')}
          >
            <InferencePlaygroundSection
              data={inferenceData}
              loading={inferenceLoading}
              isPublicDemo={isPublicDemo}
            />
          </SectionShell>
        )}

        {activeTab === 'gpu_monitoring' && (
          <SectionShell
            key="gpu_monitoring"
            tab="gpu_monitoring"
            kicker="04 / HARDWARE PROBES"
            badgeText="NVML Real-Time"
            title="Live GPU Telemetry & Diagnostics"
            subtitle="Continuous NVML sampling of utilization, VRAM allocation, junction temperature, and power draw."
            icon={Activity}
            onBackHome={() => navigateToTab('showcase')}
          >
            <GpuMonitoringSection
              data={hardwareData}
              loading={hardwareLoading}
              onRefresh={fetchHardware}
              autoRefresh={autoRefreshHardware}
              onToggleAutoRefresh={() => setAutoRefreshHardware((prev) => !prev)}
            />
          </SectionShell>
        )}

        {activeTab === 'overview' && (
          <SectionShell
            key="overview"
            tab="overview"
            kicker="05 / SYSTEM SNAPSHOT"
            badgeText="Executive KPIs"
            title="System Overview & Architecture"
            subtitle="Unified benchmark KPIs, hardware topology metadata, and recent training job state."
            icon={LayoutDashboard}
            onBackHome={() => navigateToTab('showcase')}
          >
            <OverviewSection
              data={overviewData}
              loading={overviewLoading}
              hardwareData={hardwareData}
              recentJob={recentJob}
              onNavigateTab={(tab) => navigateToTab(tab)}
            />
          </SectionShell>
        )}

        {activeTab === 'model_registry' && (
          <SectionShell
            key="model_registry"
            tab="model_registry"
            kicker="06 / ARTIFACT STORE"
            badgeText="SHA-256 Checkpoints"
            title="Model Registry & Checkpoints"
            subtitle="Browse verified ResNet-18, custom CUDA MLP, and Transformer architectures with checksums."
            icon={Box}
            onBackHome={() => navigateToTab('showcase')}
          >
            <ModelRegistrySection
              onNavigateTab={(tab) => navigateToTab(tab)}
              isPublicDemo={isPublicDemo}
            />
          </SectionShell>
        )}

        {activeTab === 'analytics' && (
          <SectionShell
            key="analytics"
            tab="analytics"
            kicker="07 / PROFILING CURVES"
            badgeText="Cross-Backend Compare"
            title="Performance Analytics"
            subtitle="Throughput comparisons, VRAM footprint, and epoch convergence dynamics across backends."
            icon={BarChart3}
            onBackHome={() => navigateToTab('showcase')}
          >
            <PerformanceAnalyticsSection
              data={trainingData}
              loading={trainingLoading}
            />
          </SectionShell>
        )}

        {activeTab === 'verification' && (
          <SectionShell
            key="verification"
            tab="verification"
            kicker="08 / INTEGRITY AUDIT"
            badgeText="Deterministic Checksums"
            title="Verification & Phase Artifacts"
            subtitle="Cryptographic SHA-256 manifest validation and confined read-only artifact inspection."
            icon={ShieldCheck}
            onBackHome={() => navigateToTab('showcase')}
          >
            <VerificationSection
              data={verificationData}
              loading={verificationLoading}
            />
          </SectionShell>
        )}
      </main>

      {/* Footer */}
      <footer className="relative z-10 border-t border-[#AEB7C2]/12 py-5 bg-[#0B0E13]/90 backdrop-blur-md text-xs text-[#AEB7C2]">
        <div className="max-w-[1380px] mx-auto px-4 sm:px-6 lg:px-8 flex flex-col md:flex-row items-center justify-between gap-4">
          <div className="flex flex-wrap items-center justify-center md:justify-start gap-2.5 text-center md:text-left">
            <NanomimicEmblem className="w-5 h-5 shrink-0" />
            <Shield className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
            <span className="text-[#E5E7EB] font-medium">NANOMIMIC &bull; CUDA GPU Acceleration Engine</span>
            <span className="text-[#272F38]">&bull;</span>
            <span className="text-[#AEB7C2] truncate max-w-[260px] sm:max-w-none">
              {gpuName} ({computeCapability})
            </span>
            <span className="text-[#272F38] hidden sm:inline">&bull;</span>
            <span className="text-[#8B929C] text-[11px] block sm:inline">Not affiliated with NVIDIA Corporation</span>
          </div>

          <div className="flex flex-wrap items-center justify-center gap-3 text-[#AEB7C2] font-mono text-[11px]">
            <span className="flex items-center gap-1.5 text-[#E5E7EB]">
              <Server className="w-3.5 h-3.5 text-[#00C8A0] shrink-0" aria-hidden="true" />
              {isPublicDemo ? 'Render CPU Fallback Demo' : 'API: 127.0.0.1:8000'}
            </span>
            <span className="text-[#272F38]">&bull;</span>
            <span className="text-[#00C8A0] font-semibold uppercase tracking-wider">
              Read-Only Confined
            </span>
            <span className="text-[#272F38]">&bull;</span>
            <span className="text-[#8B929C]">
              SHA-256 Verified
            </span>
          </div>
        </div>
      </footer>
    </div>
  );
};

export default App;
