import React from 'react';
import { AlertTriangle, Info } from 'lucide-react';

interface WarningBannerProps {
  warnings: string[];
  type?: 'warning' | 'info';
}

export const WarningBanner: React.FC<WarningBannerProps> = ({ warnings, type = 'warning' }) => {
  if (!warnings || warnings.length === 0) return null;

  const isWarning = type === 'warning';

  return (
    <div className={`rounded-xl border p-4 mb-6 transition-all glass-card-cinematic ${
      isWarning 
        ? 'border-[#FBBF24]/30 text-[#E5E7EB]' 
        : 'border-[#00C8A0]/30 text-[#E5E7EB]'
    }`}>
      <div className="flex items-start gap-3">
        {isWarning ? (
          <AlertTriangle className="w-5 h-5 text-[#FBBF24] shrink-0 mt-0.5" aria-hidden="true" />
        ) : (
          <Info className="w-5 h-5 text-[#00C8A0] shrink-0 mt-0.5" aria-hidden="true" />
        )}
        <div className="space-y-1">
          <h4 className="text-sm font-medium text-[#E5E7EB] font-sans">
            {isWarning ? 'Measurement Disclaimers & Provenance Notes' : 'System Information'}
          </h4>
          <ul className="text-xs text-[#AEB7C2] font-sans space-y-1 list-disc list-inside">
            {warnings.map((w, idx) => (
              <li key={idx} className="leading-relaxed">{w}</li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
};
