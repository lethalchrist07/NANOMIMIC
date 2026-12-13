import React from 'react';

export type ShimmerVariant = 'sweep' | 'flow' | 'pulse';

interface ShimmerLoaderProps {
  /** Short, context-specific loading label, e.g. "Loading GPU telemetry". */
  label: string;
  /** Band sweep (default), tiled colour flow, or whole-text pulse. */
  variant?: ShimmerVariant;
  /** Extra classes for size, font and colour. */
  className?: string;
  /** Freeze the animation (e.g. once a loading state has finished). */
  paused?: boolean;
  as?: 'span' | 'div' | 'p';
  /** Time from the start of one sweep to the next, in milliseconds. */
  cycleMs?: number;
  /** Opacity outside the band, 0 to 1. */
  dim?: number;
  /** Band width as a share of the text width, 0 to 1. */
  band?: number;
  /** Pause between sweeps as a share of one sweep. */
  rest?: number;
}

type ShimmerStyle = React.CSSProperties & {
  '--shimmer-cycle'?: string;
  '--shimmer-dim'?: number;
  '--shimmer-band'?: number;
  '--shimmer-rest'?: number;
};

/**
 * Text with a band of light that sweeps across it, used for loading states.
 * Colours come from the surrounding text colour; the label replaces the
 * old spinner + "Loading..." copy with something specific to the section.
 */
export const ShimmerLoader: React.FC<ShimmerLoaderProps> = ({
  label,
  variant = 'sweep',
  className = '',
  paused = false,
  as: Tag = 'span',
  cycleMs = 2400,
  dim = 0.55,
  band = 0.5,
  rest = 0.35,
}) => {
  const style: ShimmerStyle = {
    '--shimmer-cycle': `${cycleMs}ms`,
    '--shimmer-dim': dim,
    '--shimmer-band': band,
    '--shimmer-rest': rest,
  };

  return (
    <Tag
      role="status"
      aria-live="polite"
      aria-busy={!paused}
      data-style={variant === 'sweep' ? undefined : variant}
      data-paused={paused ? '' : undefined}
      className={`shimmer ${className}`.trim()}
      style={style}
    >
      {label}
    </Tag>
  );
};
