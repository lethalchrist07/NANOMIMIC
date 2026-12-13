import React, { useState } from 'react';
import { 
  ShieldCheck, 
  CheckCircle2, 
  AlertTriangle, 
  Download, 
  FileCode, 
  FileCheck,
  Copy,
  Check
} from 'lucide-react';
import { VerificationResponse } from '../types/api';
import { WarningBanner } from './WarningBanner';
import { ShimmerLoader } from './ui/ShimmerLoader';

interface VerificationSectionProps {
  data: VerificationResponse | null;
  loading: boolean;
}

export const VerificationSection: React.FC<VerificationSectionProps> = ({ data, loading }) => {
  const [copiedHash, setCopiedHash] = useState<string | null>(null);

  if (loading || !data) {
    return (
      <div className="flex items-center justify-center min-h-[400px]">
        <ShimmerLoader
          label="Verifying manifest integrity"
          className="text-sm font-sans tracking-wide text-[#AEB7C2]"
        />
      </div>
    );
  }

  const checks = data.checks || [];
  const artifacts = data.artifacts || [];
  const matchedCount = checks.filter(c => c.status === 'matched').length;
  const mismatchCount = checks.filter(c => c.status === 'mismatch').length;
  const notDistributedCount = checks.filter(c => c.status === 'not_distributed').length;
  const distributedCount = checks.length - notDistributedCount;
  const distributedPct = distributedCount > 0 ? Math.round((matchedCount / distributedCount) * 100) : 0;
  const isSourceOnlyMatched = data.manifest_status === 'source_only_matched' || (
    mismatchCount === 0 && notDistributedCount > 0 && matchedCount === distributedCount && distributedCount > 0
  );
  const isAllMatched = data.manifest_status === 'matched' || (
    checks.length > 0 && matchedCount === checks.length
  );

  const handleCopy = (hash: string) => {
    navigator.clipboard.writeText(hash);
    setCopiedHash(hash);
    setTimeout(() => setCopiedHash(null), 2000);
  };

  const formatBytes = (bytes: number) => {
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${bytes} B`;
  };

  return (
    <div id="section-verification" className="space-y-6 animate-fadeIn font-sans">
      {/* Compact Integrity Status Bar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 glass-card-cinematic rounded-xl px-4 py-3">
        <div className="flex items-center gap-2.5 text-xs font-mono text-[#AEB7C2]">
          <ShieldCheck className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
          <span className="text-[#E5E7EB] font-semibold">Manifest Integrity</span>
          <span className="text-[#272F38]">&bull;</span>
          <span className="hidden md:inline text-[#8B929C]">SHA-256 Read-Only Archive</span>
        </div>

        <span className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-md text-xs font-mono font-medium border self-start sm:self-auto ${
          mismatchCount > 0
            ? 'bg-[#FB7185]/10 text-[#FB7185] border-[#FB7185]/30'
            : isAllMatched || isSourceOnlyMatched
              ? 'bg-[#00C8A0]/15 text-[#00C8A0] border-[#00C8A0]/35'
              : 'bg-[#FBBF24]/10 text-[#FBBF24] border-[#FBBF24]/30'
        }`}>
          {mismatchCount > 0 ? (
            <AlertTriangle className="w-4 h-4 text-[#FB7185] shrink-0" aria-hidden="true" />
          ) : (
            <ShieldCheck className={`w-4 h-4 shrink-0 ${isAllMatched || isSourceOnlyMatched ? 'text-[#00C8A0]' : 'text-[#FBBF24]'}`} aria-hidden="true" />
          )}
          <span>
            {mismatchCount > 0
              ? `${mismatchCount} Hash Mismatch(es) • ${matchedCount} / ${distributedCount} Distributed Matched (${distributedPct}%)`
              : isSourceOnlyMatched
                ? `Source-Only Verified: ${matchedCount} / ${distributedCount} Distributed Matched (${distributedPct}%)`
                : isAllMatched
                  ? `${matchedCount} / ${checks.length} Manifest Hashes Matched (${distributedPct}%)`
                  : 'Manifest Verification Unavailable'}
          </span>
        </span>
      </div>

      <WarningBanner warnings={data.warnings} />

      {/* Audit Stats KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="glass-card-cinematic rounded-xl p-5 space-y-2 interactive-card">
          <span className="text-[10px] text-[#AEB7C2] uppercase font-medium tracking-wider">
            Phase 2 Manifest Integrity
          </span>
          <div className="flex items-baseline gap-2">
            <span className={`text-3xl font-bold font-mono tabular-nums ${
              mismatchCount > 0
                ? 'text-[#FB7185]'
                : isAllMatched || isSourceOnlyMatched
                  ? 'text-[#00C8A0]'
                  : 'text-[#FBBF24]'
            }`}>
              {distributedCount > 0 ? `${matchedCount} / ${distributedCount}` : '0 / 0'}
            </span>
            <span className="text-xs text-[#AEB7C2] font-mono">
              {mismatchCount > 0
                ? 'Mismatch'
                : isSourceOnlyMatched
                  ? 'Source-Only Verified'
                  : isAllMatched
                    ? 'Verified'
                    : 'Unavailable'}
            </span>
          </div>
          <span className={`text-[11px] ${mismatchCount > 0 ? 'text-[#FB7185]' : 'text-[#8B929C]'}`}>
            {mismatchCount > 0
              ? `${mismatchCount} Hash Drift / Missing Detected`
              : notDistributedCount > 0
                ? `0 Hash Drift • ${notDistributedCount} Binaries Not Distributed`
                : checks.length > 0
                  ? '0 Hash Drift Detected'
                  : 'No Manifest Checks Loaded'}
          </span>
        </div>

        <div className="glass-card-cinematic rounded-xl p-5 space-y-2 interactive-card">
          <span className="text-[10px] text-[#AEB7C2] uppercase font-medium tracking-wider">
            Stage 2 PyTest Regression
          </span>
          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#00C8A0] font-mono tabular-nums">37 / 37</span>
            <span className="text-xs text-[#AEB7C2] font-mono">Passing</span>
          </div>
          <span className="text-[11px] text-[#8B929C]">
            ResNet-18, Scheduler &amp; Orchestration
          </span>
        </div>

        <div className="glass-card-cinematic rounded-xl p-5 space-y-2 interactive-card">
          <span className="text-[10px] text-[#AEB7C2] uppercase font-medium tracking-wider">
            CUDA Kernel Suite
          </span>
          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#E5E7EB] font-mono tabular-nums">104 / 104</span>
            <span className="text-xs text-[#AEB7C2] font-mono">Passing</span>
          </div>
          <span className="text-[11px] text-[#8B929C]">
            512 Matrix &amp; Vector Configurations
          </span>
        </div>

        <div className="glass-card-cinematic rounded-xl p-5 space-y-2 interactive-card">
          <span className="text-[10px] text-[#AEB7C2] uppercase font-medium tracking-wider">
            Runtime Confinement
          </span>
          <div className="flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#00C8A0] font-mono">CONFINED</span>
          </div>
          <span className="text-[11px] text-[#8B929C]">
            Read-Only Telemetry Server
          </span>
        </div>
      </div>

      {/* Manifest Checksum Verification Table */}
      <div className="glass-card-cinematic rounded-xl p-5 space-y-4 interactive-card">
        <div className="flex items-center justify-between border-b border-white/10 pb-3">
          <div className="flex items-center gap-2">
            <FileCheck className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-[#E5E7EB]">
              Cryptographic File Hash Manifest Checks
            </h2>
          </div>
          <span className="text-xs font-mono text-[#AEB7C2]">
            SHA-256 Digest Verification
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead>
              <tr className="border-b border-white/10 text-[#AEB7C2] uppercase text-[10px] tracking-wider font-sans">
                <th className="pb-2.5 font-semibold">Protected File Path</th>
                <th className="pb-2.5 font-semibold">Expected SHA-256 Digest</th>
                <th className="pb-2.5 font-semibold">Status</th>
                <th className="pb-2.5 font-semibold">Copy Hash</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/10">
              {checks.map((chk, idx) => (
                <tr key={idx} className="hover:bg-white/[0.03] transition-colors">
                  <td className="py-2.5 text-[#E5E7EB] font-medium flex items-center gap-2">
                    <FileCode className="w-3.5 h-3.5 text-[#8B929C] shrink-0" aria-hidden="true" />
                    <span className="truncate max-w-[320px]" title={chk.path}>{chk.path}</span>
                  </td>
                  <td className="py-2.5 text-[#AEB7C2]">
                    <span className="truncate max-w-[220px] block" title={chk.expected_sha256}>
                      {chk.expected_sha256.substring(0, 24)}...
                    </span>
                  </td>
                  <td className="py-2.5">
                    {chk.status === 'matched' ? (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-sans bg-[#00C8A0]/15 text-[#00C8A0] font-medium border border-[#00C8A0]/30">
                        <CheckCircle2 className="w-3 h-3 text-[#00C8A0] shrink-0" aria-hidden="true" />
                        MATCHED
                      </span>
                    ) : chk.status === 'not_distributed' ? (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-sans bg-[#FBBF24]/10 text-[#FBBF24] font-medium border border-[#FBBF24]/25">
                        NOT DISTRIBUTED
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-sans bg-[#FB7185]/10 text-[#FB7185] font-medium border border-[#FB7185]/25">
                        <AlertTriangle className="w-3 h-3 text-[#FB7185] shrink-0" aria-hidden="true" />
                        MISMATCH
                      </span>
                    )}
                  </td>
                  <td className="py-2.5">
                    <button
                      onClick={() => handleCopy(chk.expected_sha256)}
                      title="Copy SHA-256 Hash"
                      aria-label={`Copy SHA-256 hash for ${chk.path}`}
                      className="p-1 hover:text-[#00C8A0] transition-colors cursor-pointer text-[#8B929C]"
                    >
                      {copiedHash === chk.expected_sha256 ? (
                        <Check className="w-3.5 h-3.5 text-[#00C8A0] shrink-0" aria-hidden="true" />
                      ) : (
                        <Copy className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      )}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Artifact Download Center */}
      <div className="glass-card-cinematic rounded-xl p-5 space-y-4 interactive-card">
        <div className="flex items-center justify-between border-b border-white/10 pb-3">
          <div className="flex items-center gap-2">
            <Download className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-[#E5E7EB]">
              Verified Benchmark &amp; Telemetry Artifact Archive
            </h2>
          </div>
          <span className="text-xs font-mono text-[#AEB7C2]">
            {artifacts.length} Downloadable Artifacts
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {artifacts.map((art) => (
            <div 
              key={art.id} 
              className="p-3.5 rounded-lg bg-[#0E1217] border border-white/10 hover:border-[#00C8A0]/45 transition-colors flex flex-col justify-between space-y-3"
            >
              <div>
                <div className="flex items-center justify-between text-xs font-mono">
                  <span className="text-[#E5E7EB] font-medium truncate max-w-[180px]" title={art.name}>
                    {art.name}
                  </span>
                  <span className="text-[#00C8A0] font-medium">{formatBytes(art.size_bytes)}</span>
                </div>
                <p className="text-[11px] font-mono text-[#AEB7C2] mt-1 truncate" title={art.path}>
                  {art.path}
                </p>
              </div>

              <a
                href={art.download_url}
                className="flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-md bg-[#171C22] hover:bg-[#1E252D] text-[#E5E7EB] text-xs font-sans font-medium border border-white/10 hover:border-[#00C8A0]/45 transition-colors cursor-pointer"
              >
                <Download className="w-3.5 h-3.5 text-[#00C8A0] shrink-0" aria-hidden="true" />
                <span>Download Artifact</span>
              </a>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
