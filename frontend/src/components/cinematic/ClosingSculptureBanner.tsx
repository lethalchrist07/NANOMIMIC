import React from 'react';
import { ArrowRight, ArrowUp, Cpu, Flame } from 'lucide-react';
import { SectionTab } from '../../types/navigation';
import { useScrollReveal } from '../../hooks/useScrollReveal';

interface ClosingSculptureBannerProps {
  onNavigateTab: (tab: SectionTab) => void;
}

export const ClosingSculptureBanner: React.FC<ClosingSculptureBannerProps> = ({
  onNavigateTab,
}) => {
  const { ref, isVisible } = useScrollReveal({ threshold: 0.08 });

  return (
    <section
      ref={ref as React.RefObject<HTMLElement>}
      aria-label="Compute Beyond All Limits"
      className={`relative rounded-[28px] sm:rounded-[34px] border border-[#AEB7C2]/22 overflow-hidden transition-all duration-700 shadow-[0_32px_100px_-20px_rgba(0,0,0,0.95)] ${
        isVisible ? 'reveal-visible' : 'reveal-hidden'
      }`}
      style={{
        background:
          'radial-gradient(ellipse 90% 80% at 78% 45%, rgba(174, 183, 194, 0.16) 0%, rgba(0, 200, 160, 0.09) 34%, rgba(23, 28, 34, 0.94) 72%, #080A0D 100%)',
      }}
    >
      {/* Subtle Technical Grid */}
      <div className="absolute inset-0 bg-tech-grid opacity-30 pointer-events-none" aria-hidden="true" />

      {/* Sculptural Brushed Titanium & Gunmetal Ribbon SVG with Restrained Emerald Rim */}
      <div
        className="sculpture-sweep absolute -right-12 sm:-right-4 -top-12 sm:-bottom-12 w-[340px] sm:w-[480px] lg:w-[560px] pointer-events-none opacity-85"
        aria-hidden="true"
      >
        <svg viewBox="0 0 520 420" fill="none" className="w-full h-full">
          <defs>
            <linearGradient id="nanomimic-ribbon-a" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="#E5E7EB" stopOpacity="0.92" />
              <stop offset="34%" stopColor="#AEB7C2" stopOpacity="0.86" />
              <stop offset="70%" stopColor="#262E37" stopOpacity="0.95" />
              <stop offset="100%" stopColor="#080A0D" stopOpacity="0.98" />
            </linearGradient>
            <linearGradient id="nanomimic-ribbon-b" x1="100%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.82" />
              <stop offset="38%" stopColor="#00C8A0" stopOpacity="0.52" />
              <stop offset="100%" stopColor="#171C22" stopOpacity="0.96" />
            </linearGradient>
            <filter id="nanomimic-sculpture-glow" x="-20%" y="-20%" width="140%" height="140%">
              <feDropShadow dx="0" dy="18" stdDeviation="24" floodColor="#00C8A0" floodOpacity="0.20" />
            </filter>
          </defs>
          <path
            d="M470 40 C370 10, 290 95, 310 185 C330 270, 190 250, 145 340 C120 390, 220 415, 330 370 C445 325, 515 190, 495 95 Z"
            fill="url(#nanomimic-ribbon-a)"
            filter="url(#nanomimic-sculpture-glow)"
          />
          <path
            d="M420 20 C335 70, 395 190, 285 245 C195 290, 240 375, 360 355 C445 340, 490 245, 455 150 C432 88, 462 42, 420 20 Z"
            fill="url(#nanomimic-ribbon-b)"
            fillOpacity="0.72"
            stroke="#E5E7EB"
            strokeOpacity="0.40"
            strokeWidth="1.5"
          />
          <circle cx="318" cy="184" r="7" fill="#00C8A0" />
          <circle cx="242" cy="286" r="5" fill="#E5E7EB" />
        </svg>
      </div>

      {/* Editorial Foreground */}
      <div className="relative z-10 px-6 sm:px-10 lg:px-14 py-12 sm:py-16 lg:py-20 max-w-2xl space-y-6">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#171C22]/80 border border-[#AEB7C2]/30 text-[11px] font-mono uppercase tracking-[0.16em] text-[#AEB7C2]">
          <Cpu className="w-3.5 h-3.5 text-[#00C8A0] shrink-0" aria-hidden="true" />
          <span>Deterministic CUDA Engineering</span>
        </div>

        <h2 className="font-display text-3xl sm:text-5xl font-bold tracking-tight text-[#E5E7EB] leading-[1.03]">
          Compute beyond all limits.
        </h2>

        <p className="text-sm sm:text-base text-[#AEB7C2] leading-relaxed max-w-xl font-sans">
          Jump straight back to bare-metal CUDA kernels, launch three-backend training sweeps, or
          return to the top showcase to inspect live hardware telemetry.
        </p>

        <div className="flex flex-wrap items-center gap-3 pt-1">
          <button
            type="button"
            onClick={() => onNavigateTab('cuda_lab')}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[#00C8A0] hover:bg-[#1ADBB3] text-[#080A0D] font-semibold text-sm btn-primary-lift shadow-lg shadow-[#00C8A0]/20 cursor-pointer"
          >
            <Cpu className="w-4 h-4 shrink-0" aria-hidden="true" />
            <span>Back to CUDA Lab</span>
            <ArrowRight className="w-4 h-4 shrink-0" aria-hidden="true" />
          </button>

          <button
            type="button"
            onClick={() => onNavigateTab('training_studio')}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full bg-[#171C22] hover:bg-[#1E252D] border border-[#AEB7C2]/25 hover:border-[#00C8A0]/45 text-[#E5E7EB] font-medium text-sm transition-all cursor-pointer hover:-translate-y-0.5"
          >
            <Flame className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
            <span>Open Training Studio</span>
          </button>

          <button
            type="button"
            onClick={() => onNavigateTab('showcase')}
            aria-label="Scroll back to top"
            className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-full bg-[#0E1217]/90 hover:bg-[#171C22] text-[#AEB7C2] hover:text-[#E5E7EB] border border-[#AEB7C2]/15 font-mono text-xs transition-all cursor-pointer"
          >
            <ArrowUp className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>Top</span>
          </button>
        </div>
      </div>
    </section>
  );
};
