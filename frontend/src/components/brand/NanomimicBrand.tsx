import React from 'react';

interface BrandProps {
  className?: string;
}

/**
 * Renders the verbatim NANOMIMIC geometric wordmark (/brand/nanomimic-wordmark.svg)
 * through a tight viewBox window matching its exact glyph bounds (782.25 x 88.64)
 * styled in brushed Titanium Silver without altering the original SVG bytes.
 */
export const NanomimicWordmark: React.FC<BrandProps> = ({ className = 'h-4 w-auto' }) => (
  <svg
    viewBox="118 337 788 94"
    preserveAspectRatio="xMidYMid meet"
    role="img"
    aria-label="NANOMIMIC"
    className={className}
    style={{ filter: 'grayscale(1) brightness(1.42) contrast(1.06)' }}
  >
    <image
      href="/brand/nanomimic-wordmark.svg"
      x="0"
      y="0"
      width="1024"
      height="768"
    />
  </svg>
);

/**
 * Octagonal Obsidian, Titanium Silver & Emerald geometric monogram matching index.html favicon.
 */
export const NanomimicEmblem: React.FC<BrandProps> = ({ className = 'w-6 h-6' }) => (
  <svg
    viewBox="0 0 32 32"
    fill="none"
    aria-hidden="true"
    className={className}
  >
    <polygon
      points="8,2 24,2 30,8 30,24 24,30 8,30 2,24 2,8"
      fill="#080A0D"
      stroke="#AEB7C2"
      strokeWidth="1.75"
    />
    <path d="M7 22V10h3l5 7.5V10h2.8v12h-3l-5-7.5V22H7z" fill="#E5E7EB" />
    <path d="M16.5 22l5.2-12h3.3l-5.2 12h-3.3z" fill="#00C8A0" />
    <path d="M19.5 14h2.8l2.7 8h-2.8l-2.7-8z" fill="#AEB7C2" />
  </svg>
);
