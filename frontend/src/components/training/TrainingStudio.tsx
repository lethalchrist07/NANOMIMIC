import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  ModelCapabilityInfo,
  TrainingJobResponse,
  TrainingJobCreateRequest,
  BackendType,
} from '../../types/training';
import { trainingApi } from '../../services/trainingApi';
import { ModelSelector } from './ModelSelector';
import { TrainingConfigForm } from './TrainingConfigForm';
import { ActiveJobMonitor } from './ActiveJobMonitor';
import { TrainingCharts } from './TrainingCharts';
import { TrainingHistoryTable } from './TrainingHistoryTable';
import { CheckpointInspector } from './CheckpointInspector';
import { ComparisonView } from './ComparisonView';
import { 
  Flame, 
  Play, 
  History, 
  GitCompare, 
  AlertCircle,
  Lock
} from 'lucide-react';

export type StudioTab = 'studio' | 'history' | 'comparison';

interface TrainingStudioProps {
  isPublicDemo?: boolean;
  isHealthLoading?: boolean;
}

export const TrainingStudio: React.FC<TrainingStudioProps> = ({
  isPublicDemo = false,
  isHealthLoading = false,
}) => {
  const [activeStudioTab, setActiveStudioTab] = useState<StudioTab>('studio');

  // Models
  const [models, setModels] = useState<ModelCapabilityInfo[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>('cifar10_mlp');
  const [selectedBackend, setSelectedBackend] = useState<BackendType>('GPU_CUSTOM');

  // Jobs & History
  const [jobs, setJobs] = useState<TrainingJobResponse[]>([]);
  const [jobsLoading, setJobsLoading] = useState<boolean>(true);
  const [activeJob, setActiveJob] = useState<TrainingJobResponse | null>(null);

  // Actions
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [isCancelling, setIsCancelling] = useState<boolean>(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [inspectingCheckpointJobId, setInspectingCheckpointJobId] = useState<string | null>(null);

  const pollingRef = useRef<NodeJS.Timeout | null>(null);

  // Fetch models
  const fetchModels = useCallback(async () => {
    try {
      const res = await trainingApi.getModels();
      setModels(res.models);
      if (res.models.length > 0) {
        setSelectedModelId(res.models[0].model_id);
        if (res.models[0].supported_backends.includes('GPU_CUSTOM')) {
          setSelectedBackend('GPU_CUSTOM');
        } else {
          setSelectedBackend(res.models[0].supported_backends[0] as BackendType);
        }
      }
    } catch (err: any) {
      console.error('Failed to load training models:', err);
    }
  }, []);

  // Fetch jobs
  const fetchJobs = useCallback(async () => {
    try {
      setJobsLoading(true);
      const res = await trainingApi.listJobs({ limit: 50 });
      setJobs(res.jobs);

      // If no active job is selected yet, default to the most recent running or completed job
      setActiveJob((prev) => {
        if (prev) {
          // Keep current active job up to date with fresh record
          const updated = res.jobs.find((j) => j.job_id === prev.job_id);
          return updated || prev;
        }
        return res.jobs[0] || null;
      });
    } catch (err: any) {
      console.error('Failed to load training jobs:', err);
    } finally {
      setJobsLoading(false);
    }
  }, []);

  // Initial load
  useEffect(() => {
    fetchModels();
    fetchJobs();
  }, [fetchModels, fetchJobs]);

  // Live polling for non-terminal active job
  useEffect(() => {
    if (pollingRef.current) {
      clearInterval(pollingRef.current);
      pollingRef.current = null;
    }

    if (
      activeJob &&
      ['QUEUED', 'RUNNING', 'CANCEL_REQUESTED'].includes(activeJob.status)
    ) {
      const activeJobId = activeJob.job_id;
      pollingRef.current = setInterval(async () => {
        try {
          const freshJob = await trainingApi.getJob(activeJobId);
          setActiveJob(freshJob);

          // Update in jobs list as well
          setJobs((prevJobs) =>
            prevJobs.map((j) => (j.job_id === freshJob.job_id ? freshJob : j))
          );

          // If reached terminal state, stop polling and refresh full list
          if (['COMPLETED', 'CANCELLED', 'FAILED', 'INTERRUPTED'].includes(freshJob.status)) {
            if (pollingRef.current) {
              clearInterval(pollingRef.current);
              pollingRef.current = null;
            }
            fetchJobs();
          }
        } catch (err) {
          console.error('Error polling active job:', err);
        }
      }, 1000);
    }

    return () => {
      if (pollingRef.current) {
        clearInterval(pollingRef.current);
        pollingRef.current = null;
      }
    };
  }, [activeJob?.status, activeJob?.job_id, fetchJobs]);

  // Handle Model Change
  const handleSelectModel = (modelId: string) => {
    setSelectedModelId(modelId);
    const m = models.find((mod) => mod.model_id === modelId);
    if (m && !m.supported_backends.includes(selectedBackend)) {
      setSelectedBackend(m.supported_backends[0] as BackendType);
    }
  };

  // Launch Training Job
  const handleLaunchJob = async (request: TrainingJobCreateRequest) => {
    if (isPublicDemo) {
      setSubmitError('Training execution is disabled in public-demo mode and requires Owner Mode access (Ctrl+Shift+O).');
      return;
    }
    setSubmitError(null);
    setIsSubmitting(true);
    try {
      const newJob = await trainingApi.createJob(request);
      setActiveJob(newJob);
      setJobs((prev) => [newJob, ...prev]);
      setActiveStudioTab('studio');
    } catch (err: any) {
      setSubmitError(err.message || 'Failed to submit training job');
    } finally {
      setIsSubmitting(false);
    }
  };

  // Cancel Job
  const handleCancelJob = async (jobId: string) => {
    if (isPublicDemo) return;
    setIsCancelling(true);
    try {
      await trainingApi.cancelJob(jobId);
      // Immediately reflect CANCEL_REQUESTED locally for snappy UX
      setActiveJob((prev) =>
        prev && prev.job_id === jobId ? { ...prev, status: 'CANCEL_REQUESTED' } : prev
      );
    } catch (err: any) {
      console.error('Failed to cancel job:', err);
    } finally {
      setIsCancelling(false);
    }
  };

  return (
    <div id="section-training-studio" className="space-y-6 animate-fadeIn">
      {/* Compact Studio Toolbar */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 glass-card-cinematic rounded-xl px-4 py-3">
        <div className="flex items-center gap-2.5 text-xs font-mono text-[#AEB7C2]">
          <Flame className="w-4 h-4 text-[#00C8A0] shrink-0" aria-hidden="true" />
          <span className="text-[#E5E7EB] font-semibold">Orchestration View</span>
          <span className="text-[#272F38]">&bull;</span>
          <span className="hidden md:inline text-[#8B929C]">PyTorch AMP FP16 &amp; Custom CUDA C++</span>
        </div>

        {/* Studio Sub-Navigation Tabs */}
        <div className="flex items-center gap-1 p-1 rounded-lg bg-[#0E1217] border border-[#AEB7C2]/15 self-start sm:self-auto font-sans text-xs flex-wrap">
          <button
            onClick={() => setActiveStudioTab('studio')}
            id="tab-studio-workspace"
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-medium transition-all cursor-pointer ${
              activeStudioTab === 'studio'
                ? 'bg-[#00C8A0]/20 text-[#00C8A0] border border-[#00C8A0]/45 font-semibold'
                : 'text-[#AEB7C2] hover:text-[#E5E7EB] hover:bg-white/5'
            }`}
          >
            <Play className="w-3.5 h-3.5 fill-current text-[#00C8A0] shrink-0" aria-hidden="true" />
            <span>Launch &amp; Monitor</span>
          </button>

          <button
            onClick={() => setActiveStudioTab('history')}
            id="tab-studio-history"
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-medium transition-all cursor-pointer ${
              activeStudioTab === 'history'
                ? 'bg-[#00C8A0]/20 text-[#00C8A0] border border-[#00C8A0]/45 font-semibold'
                : 'text-[#AEB7C2] hover:text-[#E5E7EB] hover:bg-white/5'
            }`}
          >
            <History className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>Job History ({jobs.length})</span>
          </button>

          <button
            onClick={() => setActiveStudioTab('comparison')}
            id="tab-studio-comparison"
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-medium transition-all cursor-pointer ${
              activeStudioTab === 'comparison'
                ? 'bg-[#00C8A0]/20 text-[#00C8A0] border border-[#00C8A0]/45 font-semibold'
                : 'text-[#AEB7C2] hover:text-[#E5E7EB] hover:bg-white/5'
            }`}
          >
            <GitCompare className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            <span>3-Backend Comparison</span>
          </button>
        </div>
      </div>

      {/* Public Demo Mode Notice */}
      {isPublicDemo && (
        <div
          id="training-demo-owner-notice"
          className="flex items-start gap-3 p-4 rounded-xl bg-[#00C8A0]/10 border border-[#00C8A0]/30 text-xs text-[#E5E7EB] animate-fadeIn"
        >
          <Lock className="w-5 h-5 text-[#00C8A0] flex-shrink-0 mt-0.5" aria-hidden="true" />
          <div className="space-y-1">
            <span className="font-bold text-[#00C8A0] font-sans block">
              Public Demo Mode — Training Requires Owner Access
            </span>
            <p className="text-[11px] text-[#AEB7C2] leading-relaxed font-sans">
              Launching training jobs, cancelling active runs, and querying adaptive training recommendations are disabled in public-demo mode to protect GPU resources. You can still inspect model capabilities and historical benchmarks in read-only mode. To unlock training, click the <strong className="text-[#E5E7EB]">DEMO</strong> status badge in the top bar or press <kbd className="px-1.5 py-0.5 rounded bg-[#0E1217] border border-white/10 font-mono text-[10px] text-[#E5E7EB]">Ctrl+Shift+O</kbd> to authenticate in Owner Mode.
            </p>
          </div>
        </div>
      )}

      {/* Error Alert Banner */}
      {submitError && (
        <div className="flex items-start gap-3 p-4 rounded-xl bg-[#171C22] border border-[#FB7185]/30 text-xs text-[#E5E7EB] animate-fadeIn">
          <AlertCircle className="w-5 h-5 text-[#FB7185] flex-shrink-0 mt-0.5" />
          <div className="space-y-1">
            <span className="font-bold text-[#FB7185] font-sans">Failed to Launch Training Job</span>
            <p className="font-mono text-[11px] text-[#FB7185]">{submitError}</p>
          </div>
        </div>
      )}

      {/* TAB 1: STUDIO WORKSPACE (Launch & Active Monitor) */}
      {activeStudioTab === 'studio' && (
        <div className="space-y-6">
          {/* 6-Step Workflow Stepper Banner */}
          <div className="p-3.5 rounded-xl bg-[#121519] border border-[#272F38] overflow-x-auto scrollbar-none">
            <div className="flex items-center min-w-[700px] justify-between text-xs font-sans">
              {(() => {
                const isJobRunning = activeJob && ['QUEUED', 'RUNNING', 'CANCEL_REQUESTED'].includes(activeJob.status);
                const isJobTerminal = activeJob && ['COMPLETED', 'FAILED', 'CANCELLED', 'INTERRUPTED'].includes(activeJob.status);
                return [
                  { step: 1, label: 'Choose Model', active: !activeJob, completed: Boolean(activeJob) },
                  { step: 2, label: 'Configure Training', active: !activeJob && Boolean(selectedModelId), completed: Boolean(activeJob) },
                  { step: 3, label: 'Review Config', active: false, completed: Boolean(activeJob) },
                  { step: 4, label: 'Launch', active: isSubmitting, completed: Boolean(activeJob) && !isSubmitting },
                  { step: 5, label: 'Monitor', active: isJobRunning, completed: isJobTerminal },
                  { step: 6, label: 'Inspect Results', active: isJobTerminal, completed: isJobTerminal && activeJob.status === 'COMPLETED' },
                ];
              })().map((item, idx, arr) => {
                const isHighlighted = item.active || (item.completed && item.step === 6);
                const isDone = item.completed && !item.active;
                return (
                  <React.Fragment key={item.step}>
                    <div className={`flex items-center gap-2 px-2.5 py-1 rounded-lg transition-all ${
                      isHighlighted
                        ? 'bg-[#00C8A0]/10 text-[#E5E7EB] font-semibold border border-[#00C8A0]/30'
                        : isDone
                        ? 'bg-[#00C8A0]/5 text-[#AEB7C2] border border-[#00C8A0]/20'
                        : 'text-[#6B7280] opacity-60'
                    }`}>
                      <span className={`w-5 h-5 rounded-full flex items-center justify-center text-[10px] font-mono font-bold ${
                        isHighlighted 
                          ? 'bg-[#00C8A0] text-[#080A0D]' 
                          : isDone 
                          ? 'bg-[#00C8A0]/20 text-[#00C8A0] border border-[#00C8A0]/40' 
                          : 'bg-[#171C22] text-[#AEB7C2] border border-[#272F38]'
                      }`}>
                        {isDone ? '✓' : item.step}
                      </span>
                      <span>{item.label}</span>
                    </div>
                    {idx < arr.length - 1 && (
                      <span className="text-[#272F38] px-1 font-mono">→</span>
                    )}
                  </React.Fragment>
                );
              })}
            </div>
          </div>

          {/* Model Selection & Configuration Forms (Primary Workspace) */}
          <div className="glass-card-cinematic p-5 sm:p-6 rounded-2xl space-y-6 interactive-card border border-[#AEB7C2]/18 shadow-[0_20px_50px_rgba(0,0,0,0.45)] relative overflow-hidden">
            <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-[#00C8A0]/60 to-transparent" />
            <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[#AEB7C2]/12">
              <div className="flex items-center gap-2.5">
                <span className="w-2 h-2 rounded-full bg-[#00C8A0] shadow-[0_0_8px_rgba(0,200,160,0.8)]" />
                <span className="text-xs font-mono uppercase tracking-[0.14em] text-[#E5E7EB] font-semibold">
                  Model &amp; Hyperparameter Configuration
                </span>
              </div>
              <div className="flex items-center gap-2 text-[11px] font-mono">
                <span className="px-2.5 py-1 rounded-full bg-[#13181F] border border-[#AEB7C2]/20 text-[#AEB7C2]">
                  {selectedModelId || 'Select Model'}
                </span>
                <span className="px-2.5 py-1 rounded-full bg-[#00C8A0]/12 border border-[#00C8A0]/35 text-[#00C8A0]">
                  {selectedBackend}
                </span>
              </div>
            </div>

            <ModelSelector
              models={models}
              selectedModelId={selectedModelId}
              onSelectModel={handleSelectModel}
              selectedBackend={selectedBackend}
              onSelectBackend={setSelectedBackend}
              disabled={isSubmitting || (activeJob?.status === 'RUNNING' && selectedBackend !== 'CPU_NATIVE')}
            />

            <TrainingConfigForm
              modelId={selectedModelId}
              backend={selectedBackend}
              onSubmit={handleLaunchJob}
              isSubmitting={isSubmitting}
              disabled={isSubmitting || isPublicDemo}
              isPublicDemo={isPublicDemo}
              isHealthLoading={isHealthLoading}
            />
          </div>

          {/* Active Job Live Monitor (If any active job) */}
          {activeJob && (
            <div className="space-y-4">
              <ActiveJobMonitor
                job={activeJob}
                onCancel={handleCancelJob}
                isCancelling={isCancelling}
                isPublicDemo={isPublicDemo}
                onViewCheckpoints={(jobId) => setInspectingCheckpointJobId(jobId)}
              />

              {/* Real-time Scientific Charts */}
              <TrainingCharts job={activeJob} />
            </div>
          )}
        </div>
      )}

      {/* TAB 2: TRAINING HISTORY */}
      {activeStudioTab === 'history' && (
        <TrainingHistoryTable
          jobs={jobs}
          selectedJobId={activeJob?.job_id}
          onSelectJob={(j) => {
            setActiveJob(j);
            setActiveStudioTab('studio');
          }}
          onRefresh={fetchJobs}
          isLoading={jobsLoading}
          onViewCheckpoints={(jobId) => setInspectingCheckpointJobId(jobId)}
        />
      )}

      {/* TAB 3: 3-BACKEND COMPARISON */}
      {activeStudioTab === 'comparison' && (
        <ComparisonView jobs={jobs} />
      )}

      {/* Checkpoint Inspector Modal */}
      {inspectingCheckpointJobId && (
        <CheckpointInspector
          jobId={inspectingCheckpointJobId}
          modelName={jobs.find((j) => j.job_id === inspectingCheckpointJobId)?.model_name}
          onClose={() => setInspectingCheckpointJobId(null)}
        />
      )}
    </div>
  );
};
