import React, { useEffect, useRef } from 'react';
import { attachMetalButton } from './metalEngine';

export type MetalButtonPreset = 'titanium' | 'emerald' | 'mercury';

export interface MetalButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  preset?: MetalButtonPreset;
  solid?: boolean;
  heightPx?: number;
  ringPx?: number;
}

const PRESET_VARS: Record<MetalButtonPreset, React.CSSProperties> = {
  titanium: {
    '--metal-button-sky': '#E5E7EB',
    '--metal-button-ground': '#8B929C',
    '--metal-button-bands': 1,
    '--metal-button-flow': 0.35,
    '--metal-button-split': 0,
    '--metal-button-relief': 1.05,
    '--metal-button-speed': 1,
    '--metal-button-glow': 0.42,
  } as React.CSSProperties,
  emerald: {
    '--metal-button-sky': '#D8FFF4',
    '--metal-button-ground': '#00C8A0',
    '--metal-button-bands': 1.05,
    '--metal-button-flow': 0.38,
    '--metal-button-split': 0,
    '--metal-button-relief': 1.15,
    '--metal-button-speed': 1.1,
    '--metal-button-glow': 0.55,
  } as React.CSSProperties,
  mercury: {
    '--metal-button-sky': '#F3F4F6',
    '--metal-button-ground': '#AEB7C2',
    '--metal-button-bands': 1.15,
    '--metal-button-flow': 0.55,
    '--metal-button-speed': 1.35,
    '--metal-button-relief': 1.2,
    '--metal-button-glow': 0.5,
  } as React.CSSProperties,
};

export const MetalButton: React.FC<MetalButtonProps> = ({
  preset = 'titanium',
  solid = false,
  heightPx,
  ringPx,
  className = '',
  style,
  children,
  type = 'button',
  ...rest
}) => {
  const btnRef = useRef<HTMLButtonElement | null>(null);
  const controllerRef = useRef<{ refresh: () => void; destroy: () => void } | null>(null);

  useEffect(() => {
    const el = btnRef.current;
    if (!el) return;
    const ctrl = attachMetalButton(el);
    controllerRef.current = ctrl;
    return () => {
      ctrl.destroy();
      controllerRef.current = null;
    };
  }, []);

  useEffect(() => {
    controllerRef.current?.refresh();
  }, [preset, solid, heightPx, ringPx, rest.disabled]);

  const mergedStyle: React.CSSProperties = {
    ...PRESET_VARS[preset],
    ...(heightPx ? ({ '--metal-button-height': `${heightPx}px` } as React.CSSProperties) : {}),
    ...(ringPx ? ({ '--metal-button-ring': `${ringPx}px` } as React.CSSProperties) : {}),
    ...style,
  };

  return (
    <button
      ref={btnRef}
      type={type}
      data-fill={solid ? 'solid' : undefined}
      style={mergedStyle}
      className={`metal-button ${className}`}
      {...rest}
    >
      <canvas className="metal-button__metal" aria-hidden="true" />
      <span className="metal-button__label inline-flex items-center justify-center gap-2">
        {children}
      </span>
    </button>
  );
};
