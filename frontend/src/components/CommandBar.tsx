import React, { useState, useEffect } from 'react';
import {
  Activity,
  BarChart3,
  Box,
  Cpu,
  Flame,
  Key,
  LayoutDashboard,
  Menu,
  RotateCw,
  Server,
  ShieldCheck,
  Sparkles,
  Thermometer,
  X,
  XCircle,
} from 'lucide-react';
import { SectionTab } from '../types/navigation';
import { HealthResponse, HardwareResponse } from '../types/api';
import { api } from '../services/api';
import { NanomimicEmblem } from './brand/NanomimicBrand';

interface CommandBarProps {
  activeTab: SectionTab;
  onSelectTab: (tab: SectionTab) => void;
  health: HealthResponse | null;
  healthError: boolean;
  hardwareData: HardwareResponse | null;
  onRefreshHardware: () => void;
  isRefreshing?: boolean;
  onRefreshHealth?: () => void;
}

interface PillNavItem {
  id: SectionTab;
  shortLabel: string;
  fullLabel: string;
  shortcut: string;
  icon: React.FC<{ className?: string; 'aria-hidden'?: boolean | 'true' | 'false' }>;
}

const PRIORITY_NAV_ITEMS: PillNavItem[] = [
  { id: 'cuda_lab', shortLabel: 'Lab', fullLabel: 'CUDA Performance Lab', shortcut: '5', icon: Cpu },
  { id: 'training_studio', shortLabel: 'Training', fullLabel: 'AI Training Studio', shortcut: '3', icon: Flame },
  { id: 'inference', shortLabel: 'Inference', fullLabel: 'Inference Playground', shortcut: '7', icon: Sparkles },
  { id: 'gpu_monitoring', shortLabel: 'Telemetry', fullLabel: 'GPU Telemetry', shortcut: '2', icon: Activity },
  { id: 'overview', shortLabel: 'Overview', fullLabel: 'System Overview', shortcut: '1', icon: LayoutDashboard },
  { id: 'model_registry', shortLabel: 'Models', fullLabel: 'Model Registry', shortcut: '4', icon: Box },
  { id: 'analytics', shortLabel: 'Analytics', fullLabel: 'Performance Analytics', shortcut: '6', icon: BarChart3 },
  { id: 'verification', shortLabel: 'Audit', fullLabel: 'Verification & Artifacts', shortcut: '8', icon: ShieldCheck },
];

export const CommandBar: React.FC<CommandBarProps> = ({
  activeTab,
  onSelectTab,
  health,
  healthError,
  hardwareData,
  onRefreshHardware,
  isRefreshing = false,
  onRefreshHealth,
}) => {
  const [showOwnerModal, setShowOwnerModal] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [ownerKeyInput, setOwnerKeyInput] = useState('');
  const [authMsg, setAuthMsg] = useState<string | null>(null);
  const [authError, setAuthError] = useState<string | null>(null);
  const [authSubmitting, setAuthSubmitting] = useState(false);

  // Keyboard shortcut: Ctrl+Shift+O to toggle Owner Mode authentication dialog
  useEffect(() => {
    const handleKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.shiftKey && (e.key === 'O' || e.key === 'o')) {
        e.preventDefault();
        setShowOwnerModal((prev) => !prev);
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, []);

  const handleSaveKey = async () => {
    if (!ownerKeyInput.trim()) {
      setAuthError('Please enter your Owner Secret Key.');
      return;
    }
    setAuthSubmitting(true);
    setAuthError(null);
    setAuthMsg(null);
    try {
      await api.loginOwnerSession(ownerKeyInput);
      setOwnerKeyInput('');
      setAuthMsg('Owner session established.');
      onRefreshHealth?.();
      setTimeout(() => {
        setAuthMsg(null);
        setShowOwnerModal(false);
      }, 700);
    } catch (err: any) {
      setAuthError(err?.message || 'Authentication failed.');
    } finally {
      setAuthSubmitting(false);
    }
  };

  const handleClearKey = async () => {
    setAuthSubmitting(true);
    setAuthError(null);
    setAuthMsg(null);
    try {
      await api.logoutOwnerSession();
    } catch {
      // Even if network fails, clear local input state
    } finally {
      setOwnerKeyInput('');
      setAuthSubmitting(false);
      setAuthMsg('Session locked. Public demo restored.');
      onRefreshHealth?.();
      setTimeout(() => {
        setAuthMsg(null);
        setShowOwnerModal(false);
      }, 700);
    }
  };

  const handleNavClick = (tab: SectionTab) => {
    setMobileMenuOpen(false);
    onSelectTab(tab);
  };

  const gpu = hardwareData?.gpus?.[0];
  const util =
    gpu?.utilization_percent !== null && gpu?.utilization_percent !== undefined
      ? Math.round(gpu.utilization_percent)
      : null;
  const temp =
    gpu?.temperature_c !== null && gpu?.temperature_c !== undefined
      ? Math.round(gpu.temperature_c)
      : null;

  return (
    <>
      {/* Centered Floating Gunmetal & Titanium Pill Navigation Bar */}
      <header
        id="top-command-bar"
        className="fixed top-3.5 left-1/2 -translate-x-1/2 z-40 w-[calc(100%-1.25rem)] max-w-[1340px]"
      >
        <div className="glass-nav-cinematic rounded-full px-2.5 sm:px-3.5 py-1.5 flex items-center justify-between gap-2">
          {/* Left: Brand Anchor Button */}
          <button
            type="button"
            onClick={() => handleNavClick('showcase')}
            title="Scroll to NANOMIMIC Showcase [Shortcut: 0]"
            aria-label="Scroll to top NANOMIMIC showcase"
            className={`flex items-center gap-2 pl-1.5 pr-2.5 py-1 rounded-full transition-all cursor-pointer shrink-0 ${
              activeTab === 'showcase'
                ? 'bg-[#171C22] border border-[#AEB7C2]/40 text-[#E5E7EB]'
                : 'hover:bg-[#171C22]/70 border border-transparent text-[#E5E7EB]'
            }`}
          >
            <span className="w-7 h-7 rounded-full bg-[#080A0D] border border-[#AEB7C2]/35 flex items-center justify-center shadow-[0_0_14px_rgba(0,200,160,0.18)] shrink-0">
              <NanomimicEmblem className="w-4 h-4" />
            </span>
            <span className="font-display font-bold tracking-wider text-xs sm:text-sm text-[#E5E7EB] hidden sm:inline">
              NANOMIMIC
            </span>
          </button>

          {/* Center: Priority Single-Page Section Anchor Pills */}
          <nav
            aria-label="Primary section navigation"
            className="hidden lg:flex items-center gap-1 min-w-0 overflow-x-auto"
          >
            {PRIORITY_NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  id={`nav-pill-${item.id}`}
                  type="button"
                  onClick={() => handleNavClick(item.id)}
                  title={`${item.fullLabel} [Shortcut: ${item.shortcut}]`}
                  aria-current={isActive ? 'location' : undefined}
                  className={`inline-flex items-center gap-1.5 px-2.5 xl:px-3 py-1.5 rounded-full text-xs font-medium whitespace-nowrap transition-all duration-200 cursor-pointer shrink-0 ${
                    isActive
                      ? 'bg-[#00C8A0]/14 text-[#E5E7EB] border border-[#00C8A0]/45 shadow-[0_0_16px_rgba(0,200,160,0.18)]'
                      : 'text-[#AEB7C2] hover:text-[#E5E7EB] hover:bg-[#171C22]/80 border border-transparent'
                  }`}
                >
                  <Icon
                    className={`w-3.5 h-3.5 shrink-0 ${isActive ? 'text-[#00C8A0]' : 'text-[#8B929C]'}`}
                    aria-hidden="true"
                  />
                  <span>{item.shortLabel}</span>
                </button>
              );
            })}
          </nav>

          {/* Right: Live GPU Pill + Backend Owner Status + Telemetry Refresh + Primary CTA + Mobile Toggle */}
          <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
            {/* Compact Live Telemetry Pill */}
            {gpu ? (
              <button
                type="button"
                onClick={() => handleNavClick('gpu_monitoring')}
                title="Jump to Live GPU Telemetry"
                className="hidden 2xl:flex items-center gap-2 px-2.5 py-1 rounded-full bg-[#171C22]/90 hover:bg-[#1E252D] border border-[#AEB7C2]/18 text-[11px] font-mono transition-colors cursor-pointer"
              >
                <Thermometer
                  className={`w-3.5 h-3.5 shrink-0 ${temp && temp > 70 ? 'text-[#FB7185]' : 'text-[#00C8A0]'}`}
                  aria-hidden="true"
                />
                <span className="text-[#E5E7EB]">{temp !== null ? `${temp}°C` : '--'}</span>
                <span className="text-[#272F38]">&bull;</span>
                <Activity className="w-3.5 h-3.5 text-[#00C8A0] shrink-0" aria-hidden="true" />
                <span className="text-[#E5E7EB]">{util !== null ? `${util}%` : '--'}</span>
              </button>
            ) : (
              <div className="hidden 2xl:flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#171C22]/90 border border-[#AEB7C2]/18 text-[11px] font-mono text-[#FBBF24]">
                <Server className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                <span>CPU</span>
              </div>
            )}

            {/* Backend Status / Owner Auth Pill */}
            <button
              id="backend-status-pill"
              type="button"
              onClick={() => setShowOwnerModal(true)}
              title={
                health?.mode === 'owner'
                  ? 'Owner Mode Active. Click to manage key.'
                  : health?.mode === 'public-demo'
                    ? 'Public Demo Mode. Click or press Ctrl+Shift+O to authenticate as Owner.'
                    : 'Server Active. Click to manage Owner authentication.'
              }
              className="flex items-center gap-1.5 px-2.5 sm:px-3 py-1.5 rounded-full bg-[#171C22]/90 hover:bg-[#1E252D] border border-[#AEB7C2]/18 hover:border-[#00C8A0]/45 text-[11px] font-mono transition-colors cursor-pointer"
            >
              {healthError ? (
                <span className="flex items-center gap-1.5 text-[#FB7185]">
                  <XCircle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                  <span className="hidden sm:inline font-medium">Offline</span>
                </span>
              ) : health ? (
                <span className="flex items-center gap-1.5">
                  <span className="relative flex h-2 w-2 shrink-0">
                    <span className="animate-ping absolute inline-flex h-full w-full rounded-full opacity-75 bg-[#00C8A0]" />
                    <span className="relative inline-flex rounded-full h-2 w-2 bg-[#00C8A0]" />
                  </span>
                  {health.mode === 'owner' ? (
                    <span className="flex items-center gap-1 text-[10px] text-[#E5E7EB] font-semibold tracking-wider">
                      <ShieldCheck className="w-3.5 h-3.5 text-[#00C8A0] shrink-0" aria-hidden="true" />
                      <span>OWNER</span>
                    </span>
                  ) : health.mode === 'public-demo' ? (
                    <span className="text-[10px] text-[#AEB7C2] font-semibold tracking-wider">DEMO</span>
                  ) : (
                    <span className="text-[10px] text-[#00C8A0] font-semibold tracking-wider">ONLINE</span>
                  )}
                </span>
              ) : (
                <span className="text-[#FBBF24] text-[10px]">...</span>
              )}
            </button>

            {/* Telemetry Refresh Button */}
            <button
              id="btn-command-refresh-telemetry"
              type="button"
              onClick={onRefreshHardware}
              disabled={isRefreshing}
              title="Query live NVIDIA GPU telemetry via NVML subprocess"
              aria-label="Refresh GPU telemetry"
              className="p-2 rounded-full bg-[#171C22]/90 hover:bg-[#1E252D] text-[#AEB7C2] hover:text-[#E5E7EB] border border-[#AEB7C2]/18 hover:border-[#00C8A0]/45 transition-all duration-200 cursor-pointer disabled:opacity-50 shrink-0"
            >
              <RotateCw
                className={`w-3.5 h-3.5 text-[#00C8A0] ${isRefreshing ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
            </button>

            {/* Mobile Menu Toggle (< lg) */}
            <button
              id="btn-mobile-nav-toggle"
              type="button"
              onClick={() => setMobileMenuOpen((prev) => !prev)}
              aria-label={mobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
              aria-expanded={mobileMenuOpen}
              title="Browse all sections"
              className="lg:hidden p-2 rounded-full bg-[#171C22]/90 hover:bg-[#1E252D] text-[#E5E7EB] border border-[#AEB7C2]/20 transition-colors cursor-pointer shrink-0"
            >
              {mobileMenuOpen ? (
                <X className="w-4 h-4" aria-hidden="true" />
              ) : (
                <Menu className="w-4 h-4" aria-hidden="true" />
              )}
            </button>
          </div>
        </div>

        {/* Mobile Floating Glass Drawer */}
        {mobileMenuOpen && (
          <div
            id="mobile-nav-drawer"
            className="lg:hidden mt-2 rounded-2xl glass-nav-cinematic p-3 space-y-2 animate-fadeIn shadow-2xl"
          >
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => handleNavClick('showcase')}
                className={`flex items-center gap-2 px-3 py-2 rounded-xl text-xs font-medium transition-colors cursor-pointer ${
                  activeTab === 'showcase'
                    ? 'bg-[#00C8A0]/14 text-[#E5E7EB] border border-[#00C8A0]/45'
                    : 'bg-[#171C22]/80 text-[#AEB7C2] hover:text-[#E5E7EB] border border-[#AEB7C2]/10'
                }`}
              >
                <NanomimicEmblem className="w-4 h-4 shrink-0" />
                <span className="truncate">Hero Showcase</span>
              </button>
              {PRIORITY_NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const isActive = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleNavClick(item.id)}
                    className={`flex items-center gap-2 px-3 py-2 rounded-xl text-xs font-medium transition-colors cursor-pointer ${
                      isActive
                        ? 'bg-[#00C8A0]/14 text-[#E5E7EB] border border-[#00C8A0]/45'
                        : 'bg-[#171C22]/80 text-[#AEB7C2] hover:text-[#E5E7EB] border border-[#AEB7C2]/10'
                    }`}
                  >
                    <Icon
                      className={`w-3.5 h-3.5 shrink-0 ${isActive ? 'text-[#00C8A0]' : 'text-[#8B929C]'}`}
                      aria-hidden="true"
                    />
                    <span className="truncate">{item.shortLabel}</span>
                  </button>
                );
              })}
            </div>
            {gpu && (
              <div className="pt-2 border-t border-[#AEB7C2]/12 flex items-center justify-between text-[11px] font-mono text-[#AEB7C2] px-1">
                <span className="truncate">{gpu.name}</span>
                <span className="text-[#00C8A0] shrink-0">
                  {temp !== null ? `${temp}°C` : '--'} &bull; {util !== null ? `${util}%` : '--'}
                </span>
              </div>
            )}
          </div>
        )}
      </header>

      {/* Owner Mode Authentication Modal */}
      {showOwnerModal && (
        <div
          id="owner-auth-modal"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-md p-4 animate-fadeIn"
        >
          <div className="w-full max-w-md glass-card-cinematic rounded-2xl shadow-2xl p-6 relative font-sans">
            <button
              type="button"
              onClick={() => setShowOwnerModal(false)}
              aria-label="Close modal"
              title="Close modal"
              className="absolute top-4 right-4 p-1.5 text-[#AEB7C2] hover:text-[#E5E7EB] rounded-lg hover:bg-white/10 transition-colors cursor-pointer"
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>

            <div className="flex items-center gap-3 mb-4">
              <div className="p-2.5 rounded-xl bg-[#171C22] text-[#00C8A0] border border-[#AEB7C2]/25 shrink-0">
                <Key className="w-5 h-5" aria-hidden="true" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-[#E5E7EB]">Owner Mode Authentication</h3>
                <p className="text-xs text-[#AEB7C2]">Access full remote GPU training &amp; model execution</p>
              </div>
            </div>

            <div className="my-4 p-3 rounded-xl bg-[#080A0D] border border-[#AEB7C2]/14 text-xs font-mono space-y-1.5">
              <div className="flex justify-between items-center text-[#AEB7C2]">
                <span>Server Mode:</span>
                <span className="font-semibold text-[#E5E7EB]">{health?.mode || 'unknown'}</span>
              </div>
              <div className="flex justify-between items-center text-[#AEB7C2]">
                <span>Authorization:</span>
                <span className={`font-semibold ${health?.mode === 'owner' ? 'text-[#00C8A0]' : 'text-[#FBBF24]'}`}>
                  {health?.mode === 'owner' ? 'Authorized Owner' : 'Public Demo (Restricted)'}
                </span>
              </div>
            </div>

            <div className="space-y-3">
              <div>
                <label className="block text-xs font-medium text-[#AEB7C2] mb-1">
                  Owner Secret Key (Server HttpOnly Session)
                </label>
                <input
                  type="password"
                  value={ownerKeyInput}
                  onChange={(e) => setOwnerKeyInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !authSubmitting) handleSaveKey();
                  }}
                  placeholder="Enter CUDA_ENGINE_OWNER_KEY..."
                  className="w-full px-3 py-2 rounded-lg bg-[#080A0D] border border-[#AEB7C2]/18 text-[#E5E7EB] placeholder-[#8B929C] text-xs font-mono focus:outline-none focus:border-[#00C8A0]"
                />
              </div>

              {authError && (
                <div className="text-xs font-mono text-[#FB7185] py-1">
                  {authError}
                </div>
              )}

              {authMsg && (
                <div className="text-xs font-mono text-[#00C8A0] py-1">
                  {authMsg}
                </div>
              )}

              <div className="flex items-center justify-between gap-2 pt-2">
                <button
                  type="button"
                  disabled={authSubmitting}
                  onClick={handleClearKey}
                  className="px-3 py-1.5 rounded-lg border border-[#FB7185]/40 text-[#FB7185] hover:bg-[#FB7185]/10 text-xs font-medium transition-colors cursor-pointer disabled:opacity-50"
                >
                  Clear / Lock
                </button>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setShowOwnerModal(false)}
                    className="px-3 py-1.5 rounded-lg border border-[#AEB7C2]/20 text-[#AEB7C2] hover:text-[#E5E7EB] hover:bg-[#171C22] text-xs font-medium transition-colors cursor-pointer"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    disabled={authSubmitting}
                    onClick={handleSaveKey}
                    className="px-4 py-1.5 rounded-lg bg-[#00C8A0] hover:bg-[#1ADBB3] text-[#080A0D] text-xs font-semibold transition-colors cursor-pointer disabled:opacity-50 shadow-sm shadow-[#00C8A0]/20"
                  >
                    {authSubmitting ? 'Authenticating...' : 'Authenticate'}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  );
};
