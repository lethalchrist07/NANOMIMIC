import React, { useEffect, useState } from 'react';
import { CheckpointMetadata } from '../../types/training';
import { trainingApi } from '../../services/trainingApi';
import { 
  X, 
  HardDrive, 
  ShieldCheck, 
  Copy, 
  Check, 
  FileCheck, 
  AlertCircle
} from 'lucide-react';
import { ShimmerLoader } from '../ui/ShimmerLoader';

interface CheckpointInspectorProps {
  jobId: string;
  modelName?: string;
  onClose: () => void;
}

export const CheckpointInspector: React.FC<CheckpointInspectorProps> = ({
  jobId,
  modelName,
  onClose,
}) => {
  const [checkpoints, setCheckpoints] = useState<CheckpointMetadata[]>([]);
  const [responseModelName, setResponseModelName] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [copiedHash, setCopiedHash] = useState<string | null>(null);

  useEffect(() => {
    let isMounted = true;
    setLoading(true);
    setError(null);

    trainingApi
      .getJobCheckpoints(jobId)
      .then((res) => {
        if (isMounted) {
          setCheckpoints(res.checkpoints);
          setResponseModelName(res.model_name || null);
        }
      })
      .catch((err) => {
        if (isMounted) {
          setError(err.message || 'Failed to load checkpoints');
        }
      })
      .finally(() => {
        if (isMounted) {
          setLoading(false);
        }
      });

    return () => {
      isMounted = false;
    };
  }, [jobId]);

  const handleCopyHash = (hash: string) => {
    navigator.clipboard.writeText(hash);
    setCopiedHash(hash);
    setTimeout(() => setCopiedHash(null), 2000);
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-md animate-fadeIn">
      <div className="glass-card-cinematic w-full max-w-2xl rounded-2xl shadow-2xl overflow-hidden flex flex-col max-h-[85vh]">
        {/* Modal Header */}
        <div className="flex items-center justify-between p-5 border-b border-white/10 bg-[#0E1217]/90">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-lg bg-[#00C8A0]/15 text-[#00C8A0] border border-[#00C8A0]/30 shrink-0">
              <HardDrive className="w-5 h-5" aria-hidden="true" />
            </div>
            <div>
              <h3 className="text-base font-bold text-[#E5E7EB] tracking-tight font-sans">
                Model Checkpoint Inspector
              </h3>
              <p className="text-xs font-mono text-[#AEB7C2] mt-0.5">
                Job ID: {jobId}
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            aria-label="Close checkpoint inspector"
            title="Close modal"
            className="p-1.5 rounded-lg text-[#AEB7C2] hover:text-[#E5E7EB] hover:bg-white/10 transition-all cursor-pointer shrink-0"
          >
            <X className="w-5 h-5" aria-hidden="true" />
          </button>
        </div>

        {/* Modal Content */}
        <div className="p-5 space-y-4 overflow-y-auto flex-1">
          {/* Security & Quarantine Badge */}
          <div className="flex items-center gap-2 p-3 rounded-xl bg-[#00C8A0]/10 border border-[#00C8A0]/25 text-xs text-[#E5E7EB] font-sans">
            <ShieldCheck className="w-4 h-4 text-[#00C8A0] flex-shrink-0" />
            <span>
              <strong className="text-[#00C8A0]">Atomic Checkpoint Isolation:</strong> Serialized directly to isolated job subdirectory. Protected Phase 9 ResNet and Milestone 4 weights remain 100% unaltered.
            </span>
          </div>

          {loading ? (
            <div className="py-12 flex items-center justify-center">
              <ShimmerLoader
                label="Inspecting checkpoint metadata"
                className="text-xs font-mono tracking-wide text-[#AEB7C2]"
              />
            </div>
          ) : error ? (
            <div className="p-4 rounded-xl bg-[#171C22] border border-[#FB7185]/30 flex items-center gap-2 text-xs text-[#FB7185]">
              <AlertCircle className="w-4 h-4 text-[#FB7185] flex-shrink-0" />
              <span>{error}</span>
            </div>
          ) : checkpoints.length === 0 ? (
            <div className="py-10 text-center space-y-2">
              <FileCheck className="w-8 h-8 text-[#6B7280] mx-auto" />
              <p className="text-sm font-semibold text-[#E5E7EB] font-sans">No Checkpoints Saved</p>
              <p className="text-xs text-[#AEB7C2] font-sans">
                This job either did not produce a best_model.pt or was terminated before checkpointing.
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              {checkpoints.map((ckpt) => {
                const effectiveModelName = (ckpt.model_name || responseModelName || modelName || '').toLowerCase();
                const isTransformer =
                  ckpt.metric_label === 'Val Perplexity' ||
                  (ckpt.val_perplexity !== undefined && ckpt.val_perplexity !== null) ||
                  effectiveModelName.includes('transformer');
                const pplValue = ckpt.val_perplexity ?? ckpt.accuracy;
                return (
                <div
                  key={ckpt.id}
                  className="p-4 rounded-xl bg-[#121519] border border-[#272F38] space-y-3 hover:border-[#00C8A0]/30 transition-colors"
                >
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="px-2 py-0.5 rounded bg-[#00C8A0]/10 text-[#00C8A0] border border-[#00C8A0]/30 text-xs font-bold font-mono">
                        {isTransformer
                          ? `Step / Epoch ${ckpt.epoch}`
                          : `Epoch ${ckpt.epoch}`}
                      </span>
                      <span className="text-xs font-mono text-[#00C8A0] font-semibold">
                        {isTransformer
                          ? `Val Perplexity: ${pplValue > 0 ? pplValue.toFixed(2) : '--'}`
                          : `Accuracy: ${ckpt.accuracy.toFixed(2)}%`}
                      </span>
                    </div>
                    <span className="text-xs font-mono text-[#AEB7C2]">
                      {(ckpt.size_bytes / (1024 * 1024)).toFixed(2)} MB ({ckpt.size_bytes.toLocaleString()} bytes)
                    </span>
                  </div>

                  {/* Path */}
                  <div className="space-y-1">
                    <label className="text-[11px] font-sans text-[#AEB7C2] uppercase tracking-wider">
                      Filesystem Path (Host Isolated)
                    </label>
                    <div className="p-2 rounded-lg bg-[#080A0D] border border-[#272F38] text-xs font-mono text-[#AEB7C2] break-all select-all">
                      {ckpt.checkpoint_path}
                    </div>
                  </div>

                  {/* SHA-256 Checksum */}
                  <div className="space-y-1">
                    <div className="flex items-center justify-between">
                      <label className="text-[11px] font-sans text-[#AEB7C2] uppercase tracking-wider">
                        Cryptographic SHA-256 Digest
                      </label>
                      <button
                        onClick={() => handleCopyHash(ckpt.sha256)}
                        className="inline-flex items-center gap-1 text-[11px] font-mono text-[#00C8A0] hover:underline cursor-pointer"
                      >
                        {copiedHash === ckpt.sha256 ? (
                          <>
                            <Check className="w-3 h-3 text-[#00C8A0]" />
                            <span>Copied</span>
                          </>
                        ) : (
                          <>
                            <Copy className="w-3 h-3" />
                            <span>Copy Hash</span>
                          </>
                        )}
                      </button>
                    </div>
                    <div className="p-2 rounded-lg bg-[#080A0D] border border-[#272F38] text-[11px] font-mono text-[#AEB7C2] break-all select-all">
                      {ckpt.sha256}
                    </div>
                  </div>
                </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Modal Footer */}
        <div className="p-4 border-t border-[#272F38] bg-[#0E1217] flex justify-end">
          <button
            onClick={onClose}
            className="px-5 py-2 rounded-xl text-xs font-semibold font-sans bg-[#171C22] hover:bg-[#1E252D] text-[#E5E7EB] border border-[#272F38] transition-all cursor-pointer"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
};
