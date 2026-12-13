import React, { useEffect, useState } from 'react';

interface KineticTextRevealProps {
  text: string;
  className?: string;
  charClassName?: string;
  mode?: 'char' | 'word';
  staggerMs?: number;
  baseDelayMs?: number;
  as?: 'span' | 'h1' | 'h2' | 'h3';
}

/**
 * Staggered per-letter / per-word kinetic reveal animation with accessible aria-label
 * and automatic instant-render fallback under prefers-reduced-motion.
 */
export const KineticTextReveal: React.FC<KineticTextRevealProps> = ({
  text,
  className = '',
  charClassName = '',
  mode = 'char',
  staggerMs = 24,
  baseDelayMs = 0,
  as: Tag = 'span',
}) => {
  const [reducedMotion, setReducedMotion] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  });

  useEffect(() => {
    if (typeof window === 'undefined') return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  if (reducedMotion) {
    return <Tag className={`${className} ${charClassName}`.trim()}>{text}</Tag>;
  }

  const tokens = mode === 'word' ? text.split(/(\s+)/) : Array.from(text);

  return (
    <Tag className={className} aria-label={text}>
      {tokens.map((token, idx) => {
        if (/^\s+$/.test(token)) {
          return (
            <span key={`ws-${idx}`} aria-hidden="true">
              {token === ' ' ? '\u00A0' : token}
            </span>
          );
        }
        return (
          <span
            key={`tok-${idx}`}
            aria-hidden="true"
            className={`kinetic-char ${charClassName}`}
            style={{
              animationDelay: `${baseDelayMs + idx * staggerMs}ms`,
            }}
          >
            {token}
          </span>
        );
      })}
    </Tag>
  );
};
