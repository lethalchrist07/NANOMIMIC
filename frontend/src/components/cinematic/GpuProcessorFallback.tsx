import React from 'react';

export type GpuVisualMode = 'cuda_core' | 'tensor_core';

interface GpuProcessorFallbackProps {
  mode: GpuVisualMode;
  className?: string;
}

/**
 * Lightweight hardware-agnostic SVG fallback rendered during lazy WebGL chunk load,
 * under WebGL unavailability, or if WebGL context is lost.
 */
export const GpuProcessorFallback: React.FC<GpuProcessorFallbackProps> = ({
  mode,
  className = '',
}) => {
  const isTensor = mode === 'tensor_core';
  const primary = isTensor ? '#00C8A0' : '#AEB7C2';
  const secondary = isTensor ? '#AEB7C2' : '#00C8A0';

  return (
    <div
      className={`w-full h-full flex items-center justify-center pointer-events-none select-none ${className}`}
      aria-hidden="true"
    >
      <svg
        viewBox="0 0 360 360"
        className="w-[72%] h-[72%] max-w-[460px] max-h-[460px] drop-shadow-[0_24px_48px_rgba(0,0,0,0.8)]"
        style={{ transform: 'rotate(22deg)' }}
        fill="none"
      >
        <defs>
          <radialGradient id="gpu-fallback-core" cx="50%" cy="45%" r="55%">
            <stop offset="0%" stopColor={primary} stopOpacity="0.68" />
            <stop offset="48%" stopColor="#171C22" stopOpacity="0.96" />
            <stop offset="100%" stopColor="#080A0D" stopOpacity="1" />
          </radialGradient>
          <linearGradient id="gpu-fallback-frame" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#262E37" />
            <stop offset="50%" stopColor="#14191F" />
            <stop offset="100%" stopColor="#1E252D" />
          </linearGradient>
        </defs>

        {/* Outer Substrate */}
        <rect
          x="44"
          y="44"
          width="272"
          height="272"
          rx="26"
          fill="url(#gpu-fallback-frame)"
          stroke={primary}
          strokeOpacity="0.38"
          strokeWidth="2"
        />
        {/* Peripheral Contact Pads */}
        {Array.from({ length: 10 }).map((_, idx) => {
          const offset = 74 + idx * 22;
          return (
            <g key={idx} fill={primary} fillOpacity="0.45">
              <rect x={offset} y="32" width="10" height="8" rx="2" />
              <rect x={offset} y="320" width="10" height="8" rx="2" />
              <rect x="32" y={offset} width="8" height="10" rx="2" />
              <rect x="320" y={offset} width="8" height="10" rx="2" />
            </g>
          );
        })}

        {/* Inner Anodized Shroud */}
        <rect
          x="74"
          y="74"
          width="212"
          height="212"
          rx="18"
          fill="#0c0e12"
          stroke="rgba(255,255,255,0.12)"
          strokeWidth="1.5"
        />

        {/* Metallic Liquid Core */}
        <circle
          cx="180"
          cy="180"
          r="76"
          fill="url(#gpu-fallback-core)"
          stroke={secondary}
          strokeWidth="2"
          strokeOpacity="0.7"
        />

        {/* Mode Geometry Overlay */}
        {isTensor ? (
          <g stroke={primary} strokeWidth="1.4" strokeOpacity="0.85">
            {[-28, 0, 28].map((dx) =>
              [-28, 0, 28].map((dy) => (
                <polygon
                  key={`${dx}-${dy}`}
                  points={`${180 + dx},${180 + dy - 10} ${180 + dx + 10},${180 + dy} ${180 + dx},${180 + dy + 10} ${180 + dx - 10},${180 + dy}`}
                  fill={primary}
                  fillOpacity="0.16"
                />
              ))
            )}
          </g>
        ) : (
          <g fill={primary} fillOpacity="0.22" stroke={primary} strokeOpacity="0.75" strokeWidth="1.2">
            {[-36, -12, 12, 36].map((dx) =>
              [-36, -12, 12, 36].map((dy) => (
                <rect key={`${dx}-${dy}`} x={180 + dx - 7} y={180 + dy - 7} width="14" height="14" rx="2.5" />
              ))
            )}
          </g>
        )}

        {/* Corner Mounting Bosses */}
        {[
          [62, 62],
          [298, 62],
          [62, 298],
          [298, 298],
        ].map(([cx, cy], idx) => (
          <circle
            key={idx}
            cx={cx}
            cy={cy}
            r="6"
            fill="#1f242c"
            stroke="rgba(255,255,255,0.22)"
            strokeWidth="1.5"
          />
        ))}
      </svg>
    </div>
  );
};
