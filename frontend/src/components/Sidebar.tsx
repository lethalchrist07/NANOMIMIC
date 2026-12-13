import React from 'react';
import { 
  Zap, 
  Activity, 
  Flame, 
  Database, 
  Cpu, 
  BarChart3, 
  Sparkles, 
  ShieldCheck, 
  ChevronLeft, 
  ChevronRight,
  Server
} from 'lucide-react';
import { SectionTab } from '../types/navigation';
import { HealthResponse } from '../types/api';
import { NanomimicEmblem, NanomimicWordmark } from './brand/NanomimicBrand';

interface SidebarProps {
  activeTab: SectionTab;
  onSelectTab: (tab: SectionTab) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  health: HealthResponse | null;
  healthError: boolean;
  gpuName?: string;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeTab,
  onSelectTab,
  collapsed,
  onToggleCollapse,
  health,
  healthError,
  gpuName = 'RTX 3050 Laptop (6GB)',
}) => {
  const showcaseItem = { 
    id: 'showcase' as SectionTab, 
    label: 'Product Showcase', 
    icon: Sparkles, 
    num: 0, 
    badge: 'Experience' 
  };

  const navItems: { id: SectionTab; label: string; icon: React.ComponentType<{ className?: string }>; num: number; badge?: string }[] = [
    { id: 'overview', label: 'Overview / Command', icon: Zap, num: 1 },
    { id: 'gpu_monitoring', label: 'GPU Monitoring', icon: Activity, num: 2, badge: 'Live' },
    { id: 'training_studio', label: 'AI Training Studio', icon: Flame, num: 3, badge: 'ResNet' },
    { id: 'model_registry', label: 'Model Registry', icon: Database, num: 4 },
    { id: 'cuda_lab', label: 'CUDA Performance Lab', icon: Cpu, num: 5 },
    { id: 'analytics', label: 'Performance Analytics', icon: BarChart3, num: 6 },
    { id: 'inference', label: 'Inference Playground', icon: Sparkles, num: 7 },
    { id: 'verification', label: 'Verification & Artifacts', icon: ShieldCheck, num: 8, badge: '17/17' },
  ];

  return (
    <aside
      id="app-sidebar"
      className={`fixed inset-y-0 left-0 z-40 flex flex-col glass-nav-cinematic border-r border-white/10 transition-all duration-300 ease-in-out select-none ${
        collapsed ? 'w-20' : 'w-72'
      }`}
    >
      {/* Top Branding Section */}
      <div className={`flex items-center h-16 border-b border-white/10 bg-black/20 ${
        collapsed ? 'justify-center gap-1 px-2' : 'justify-between px-4'
      }`}>
        <div className="flex items-center gap-3 overflow-hidden min-w-0">
          <div className={`rounded-lg bg-[#171C22] flex items-center justify-center shrink-0 border border-[#00C8A0]/30 shadow-[0_0_16px_rgba(0, 200, 160,0.12)] ${
            collapsed ? 'w-8 h-8' : 'w-9 h-9'
          }`}>
            <NanomimicEmblem className={collapsed ? 'w-5 h-5' : 'w-6 h-6'} />
          </div>
          {!collapsed && (
            <div className="flex flex-col min-w-0 animate-fadeIn">
              <div className="flex items-center gap-2">
                <NanomimicWordmark className="h-3.5 w-auto shrink-0" />
                <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-[#00C8A0]/10 text-[#00C8A0] font-medium border border-[#00C8A0]/25">
                  {health?.version ? `v${health.version}` : 'v1.2.0'}
                </span>
              </div>
              <span className="text-[11px] font-mono text-[#AEB7C2] truncate mt-0.5">
                Ampere SM 8.6 • 6GB
              </span>
            </div>
          )}
        </div>

        <button
          onClick={onToggleCollapse}
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          className="p-1 rounded-md text-[#AEB7C2] hover:text-[#E5E7EB] hover:bg-white/10 border border-transparent hover:border-white/15 transition-all cursor-pointer shrink-0"
        >
          {collapsed ? <ChevronRight className="w-4 h-4" aria-hidden="true" /> : <ChevronLeft className="w-4 h-4" aria-hidden="true" />}
        </button>
      </div>

      {/* Navigation List */}
      <div className="flex-1 overflow-y-auto px-3 py-4 space-y-1 scrollbar-thin">
        {/* Showcase / Experience Item */}
        <div className="mb-3">
          <button
            id={`nav-item-${showcaseItem.id}`}
            onClick={() => onSelectTab(showcaseItem.id)}
            title={collapsed ? showcaseItem.label : undefined}
            className={`w-full group relative flex items-center gap-3 px-3 py-2.5 rounded-xl text-xs font-medium font-sans transition-all duration-200 cursor-pointer text-left ${
              activeTab === showcaseItem.id
                ? 'bg-gradient-to-r from-[#00C8A0]/20 via-[#00C8A0]/10 to-transparent text-[#E5E7EB] font-semibold border border-[#00C8A0]/40 shadow-sm shadow-[#00C8A0]/10'
                : 'text-[#AEB7C2] hover:text-[#E5E7EB] hover:bg-[#1E252D] border border-[#272F38]/50 hover:border-[#00C8A0]/30'
            }`}
          >
            {activeTab === showcaseItem.id && (
              <span className="absolute left-0 top-2 bottom-2 w-1 bg-[#00C8A0] rounded-r shadow-[0_0_8px_rgba(0, 200, 160,0.5)] transition-all" />
            )}
            <Sparkles
              aria-hidden="true"
              className={`w-4 h-4 shrink-0 transition-transform duration-200 group-hover:scale-110 ${
                activeTab === showcaseItem.id
                  ? 'text-[#00C8A0]'
                  : 'text-[#00C8A0] group-hover:text-[#00C8A0]'
              }`}
            />
            {!collapsed && (
              <div className="flex items-center justify-between w-full min-w-0">
                <span className="truncate font-semibold tracking-tight">{showcaseItem.label}</span>
                <div className="flex items-center gap-1.5 shrink-0 ml-2">
                  <span className="text-[10px] font-mono uppercase px-1.5 py-0.5 rounded bg-[#00C8A0]/15 text-[#00C8A0] font-medium border border-[#00C8A0]/25">
                    {showcaseItem.badge}
                  </span>
                  <span className="text-[10px] font-mono text-[#8B929C] group-hover:text-[#AEB7C2]">
                    [0]
                  </span>
                </div>
              </div>
            )}
          </button>
        </div>

        {!collapsed && (
          <div className="px-3 pt-2 pb-1.5 text-[10px] font-mono uppercase font-semibold text-[#8B929C] tracking-wider border-t border-[#272F38]">
            Engineering Workspace
          </div>
        )}

        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;

          return (
            <button
              key={item.id}
              id={`nav-item-${item.id}`}
              onClick={() => onSelectTab(item.id)}
              title={collapsed ? item.label : undefined}
              className={`w-full group relative flex items-center gap-3 px-3 py-2 rounded-lg text-xs font-medium font-sans transition-all duration-200 cursor-pointer text-left ${
                isActive
                  ? 'bg-[#00C8A0]/10 text-[#E5E7EB] font-semibold border border-[#00C8A0]/30 shadow-[0_0_12px_rgba(0, 200, 160,0.06)]'
                  : 'text-[#AEB7C2] hover:text-[#E5E7EB] hover:bg-[#1E252D] border border-transparent'
              }`}
            >
              {/* Active left indicator line */}
              {isActive && (
                <span className="absolute left-0 top-1.5 bottom-1.5 w-1 bg-[#00C8A0] rounded-r shadow-[0_0_8px_rgba(0, 200, 160,0.5)] transition-all" />
              )}

              <Icon
                aria-hidden="true"
                className={`w-4 h-4 shrink-0 transition-transform duration-200 group-hover:scale-110 ${
                  isActive
                    ? 'text-[#00C8A0]'
                    : 'text-[#AEB7C2] group-hover:text-[#E5E7EB]'
                }`}
              />

              {!collapsed && (
                <div className="flex items-center justify-between w-full min-w-0">
                  <span className="truncate">{item.label}</span>
                  <div className="flex items-center gap-1.5 shrink-0 ml-2">
                    {item.badge && (
                      <span className={`text-[10px] font-mono uppercase px-1.5 py-0.5 rounded ${
                        isActive 
                          ? 'bg-[#00C8A0]/15 text-[#00C8A0] font-medium' 
                          : 'bg-[#1E252D] text-[#AEB7C2] border border-[#272F38]'
                      }`}>
                        {item.badge}
                      </span>
                    )}
                    <span className="text-[10px] font-mono text-[#8B929C] group-hover:text-[#AEB7C2]">
                      [{item.num}]
                    </span>
                  </div>
                </div>
              )}
            </button>
          );
        })}
      </div>

      {/* Hardware & Backend Status Footer */}
      <div className="p-3 border-t border-white/10 bg-black/20 space-y-2">
        {!collapsed ? (
          <div className="p-2.5 rounded-lg bg-[#171C22]/90 border border-white/10 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-mono uppercase text-[#AEB7C2] font-medium tracking-wider">
                Target GPU
              </span>
              <span className="flex items-center gap-1.5 text-[10px] font-mono text-[#00C8A0]">
                <span className="w-1.5 h-1.5 rounded-full bg-[#00C8A0] shadow-[0_0_6px_rgba(0, 200, 160,0.6)]" />
                Active
              </span>
            </div>
            <p className="text-xs font-medium text-[#E5E7EB] truncate font-sans" title={gpuName}>
              {gpuName}
            </p>
            <div className="flex items-center justify-between pt-1.5 border-t border-white/10 text-[11px] font-mono">
              <span className="text-[#AEB7C2] flex items-center gap-1.5">
                <Server className="w-3.5 h-3.5 text-[#00C8A0] shrink-0" aria-hidden="true" />
                FastAPI
              </span>
              {healthError ? (
                <span className="text-[#FB7185] font-medium">Offline</span>
              ) : health ? (
                <span className="text-[#00C8A0] font-medium">Online</span>
              ) : (
                <span className="text-[#FBBF24]">Polling...</span>
              )}
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-2 py-1">
            <div
              title={`GPU: ${gpuName} • FastAPI ${healthError ? 'Offline' : health ? 'Online' : 'Polling'}`}
              className="w-8 h-8 rounded-md bg-[#171C22] border border-white/10 flex items-center justify-center text-[#00C8A0]"
            >
              <Server className="w-4 h-4 shrink-0" aria-hidden="true" />
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
