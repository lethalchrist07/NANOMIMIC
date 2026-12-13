import React from 'react';
import { ArrowLeft } from 'lucide-react';
import { SectionTab } from '../../types/navigation';

interface SectionShellProps {
  tab: SectionTab;
  kicker: string;
  title: string;
  subtitle?: string;
  icon: React.FC<{ className?: string; 'aria-hidden'?: boolean | 'true' | 'false' }>;
  badgeText?: string;
  onBackHome?: () => void;
  children: React.ReactNode;
}

export const SectionShell: React.FC<SectionShellProps> = ({
  tab,
  kicker,
  title,
  subtitle,
  icon: Icon,
  badgeText,
  onBackHome,
  children,
}) => {
  return (
    <section
      id={`anchor-${tab}`}
      data-section-tab={tab}
      className="relative pt-20 sm:pt-24 page-view-enter"
    >
      {/* Compact Executive Dedicated Page Header Bar */}
      <div className="section-header-bar mb-5 pb-3.5 border-b border-[#AEB7C2]/[0.14] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-9 h-9 rounded-xl bg-[#171C22]/90 border border-[#AEB7C2]/25 flex items-center justify-center text-[#00C8A0] shrink-0 shadow-[0_6px_18px_-4px_rgba(0,0,0,0.75)]">
            <Icon className="w-4 h-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="text-[10px] font-mono uppercase tracking-[0.18em] text-[#8B929C] font-semibold">
                {kicker}
              </span>
            </div>
            <h1 className="font-display text-xl sm:text-2xl font-bold tracking-tight text-[#E5E7EB] leading-snug">
              {title}
            </h1>
            {subtitle && (
              <p className="text-xs text-[#8B929C] truncate max-w-2xl hidden md:block">
                {subtitle}
              </p>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2 self-start sm:self-center shrink-0">
          {badgeText && (
            <span className="px-2.5 py-1 rounded-full text-[10px] font-mono uppercase tracking-wider bg-[#171C22]/90 text-[#AEB7C2] border border-[#AEB7C2]/20">
              {badgeText}
            </span>
          )}
          {onBackHome && (
            <button
              type="button"
              id="btn-back-to-home"
              onClick={onBackHome}
              title="Return to NANOMIMIC Home Showcase [Shortcut: 0]"
              className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-mono bg-[#171C22]/90 hover:bg-[#1E252D] text-[#AEB7C2] hover:text-[#E5E7EB] border border-[#AEB7C2]/20 hover:border-[#00C8A0]/45 transition-all cursor-pointer"
            >
              <ArrowLeft className="w-3.5 h-3.5 text-[#00C8A0] shrink-0" aria-hidden="true" />
              <span>Home</span>
            </button>
          )}
        </div>
      </div>

      {/* Dedicated Page Content */}
      <div className="relative">{children}</div>
    </section>
  );
};
