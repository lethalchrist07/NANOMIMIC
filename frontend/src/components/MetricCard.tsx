import React from 'react';
import { usePointerSpotlight } from '../hooks/usePointerSpotlight';

interface MetricCardProps {
  title: string;
  value: string | number;
  unit?: string;
  subtitle?: string;
  icon?: React.ReactNode;
  glow?: 'nvidia' | 'copper' | 'teal' | 'amber' | 'emerald' | 'cyan' | 'purple' | 'none';
  badge?: React.ReactNode;
}

export const MetricCard: React.FC<MetricCardProps> = ({
  title,
  value,
  unit,
  subtitle,
  icon,
  glow = 'none',
  badge,
}) => {
  const { ref, onMouseMove } = usePointerSpotlight<HTMLDivElement>();

  const accentBorder = {
    nvidia: 'border-t-[#00C8A0]',
    copper: 'border-t-[#00C8A0]',
    teal: 'border-t-[#10B981]',
    amber: 'border-t-[#FBBF24]',
    emerald: 'border-t-[#00C8A0]',
    cyan: 'border-t-[#10B981]',
    purple: 'border-t-[#00C8A0]',
    none: 'border-t-white/15',
  }[glow];

  return (
    <div
      ref={ref}
      onMouseMove={onMouseMove}
      className={`glass-card-cinematic spotlight-surface rounded-xl p-5 border-t-2 ${accentBorder} interactive-card relative overflow-hidden flex flex-col justify-between`}
    >
      <div className="relative z-10">
        <div className="flex items-center justify-between mb-3 gap-2">
          <span className="text-xs font-medium text-[#AEB7C2] font-sans tracking-normal">{title}</span>
          {icon && (
            <div className="w-8 h-8 rounded-lg bg-[#00C8A0]/12 border border-[#00C8A0]/25 flex items-center justify-center text-[#00C8A0] shrink-0 transition-transform duration-200" aria-hidden="true">
              {icon}
            </div>
          )}
        </div>
        <div className="flex items-baseline gap-2 mb-1.5">
          <span className="text-2xl sm:text-3xl font-bold tracking-tight text-[#E5E7EB] font-mono tabular-nums">
            {value}
          </span>
          {unit && <span className="text-xs font-normal text-[#AEB7C2] font-mono">{unit}</span>}
        </div>
      </div>
      <div className="relative z-10 flex items-center justify-between mt-2 pt-2 border-t border-white/10">
        {subtitle && <p className="text-xs text-[#8B929C] font-sans truncate max-w-[85%]">{subtitle}</p>}
        {badge}
      </div>
    </div>
  );
};
