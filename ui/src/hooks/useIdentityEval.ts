// State + actions for the identity-eval feature on the Samples screen.
// Loads existing results once on mount, polls /status while a worker runs,
// and exposes the reference/selection/run/cancel/clear actions the panel
// and toolbar need. Sample overlays read `index` regardless of panel state.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Job } from '@prisma/client';
import { apiClient } from '@/utils/api';
import {
  buildIdentityIndex,
  mergeRefEntry,
  mergeSelection,
  rankDisagreements,
  resolveSamplePicks,
  subjectDisplayName,
  subjectName,
  type IdentityRefEntry,
  type IdentityRefs,
  type IdentityResults,
  type IdentitySampleResult,
  type IdentitySelection,
  type IdentitySource,
  type IdentitySubjectInfo,
} from '@/utils/identityEval';
import { sanitizeCategories, type CheckpointReport } from '@/utils/identityCheckpoint';
import usePersistentState from '@/hooks/usePersistentState';

export interface IdentityProgress {
  phase: string;
  done: number;
  total: number;
  running?: boolean;
  error?: string;
}

// Multi-subject proposal document (subjects.json, written by discovery)
export interface SubjectProposalFace {
  key: string;
  source: string;
  face_index: number;
  status: 'anchor' | 'proposed' | 'review' | 'confirmed';
  subject: number | null;
  reasons: string[];
  // per-model assignment evidence (subject/score/margin over the runner-up);
  // anchors carry no margin -- they defined the clusters
  per_model?: Record<string, { subject: number | null; score: number | null; margin: number | null }>;
}

export interface SubjectProposal {
  version: number;
  subjects: IdentitySubjectInfo[];
  faces: SubjectProposalFace[];
  counts: Record<string, number>;
  thresholds: Record<string, number>;
  notes: string[];
}

interface StatusResponse {
  running: boolean;
  state: { pid: number; started_at?: string; sources?: string[]; device_mode?: string; sample_count?: number } | null;
  progress: IdentityProgress | null;
  results: IdentityResults | null;
  models: Record<string, unknown> | null;
  selection: IdentitySelection | null;
  refs?: IdentityRefs | null;
  subject?: number | null;
}

export interface IdentityEvalApi {
  refs: IdentityRefs | null;
  selection: IdentitySelection | null;
  results: IdentityResults | null;
  // Phase 2e: results with subject-face picks applied (picked ambiguous
  // samples behave as evaluated; overlays/summaries/sorting read these)
  resolvedSamples: IdentitySampleResult[];
  index: Map<string, IdentitySampleResult>;
  disagreements: Map<string, boolean>;
  progress: IdentityProgress | null;
  running: boolean;
  loading: boolean;
  error: string | null;
  source: IdentitySource | 'both';
  setSource: (source: IdentitySource | 'both') => void;
  scoreSource: IdentitySource | 'combined';
  // multi-subject: proposal, confirmed subjects, active subject selector
  subjectsProposal: SubjectProposal | null;
  confirmedSubjects: { id: number; name?: string | null }[];
  subjectsConfirmed: boolean;
  subject: number | null;
  // display name of the active subject (subjects mode only) for chips and
  // pick-UI wording; null in single-subject jobs
  subjectLabel: string | null;
  setSubject: (subject: number | null) => void;
  confirmSubjects: (
    names: Record<number, string>,
    displayed?: { id: number; name?: string | null }[],
  ) => Promise<boolean>;
  assignFaceSubject: (faceKey: string, faceIndex: number, subjectId: number, source: 'training' | 'external') => Promise<void>;
  clearFaceSubject: (faceKey: string, faceIndex: number, source: 'training' | 'external') => Promise<void>;
  // every reference-entry write: merges the patch over the entry it edits
  saveRefEntry: (source: 'training' | 'external', key: string, patch: IdentityRefEntry) => Promise<void>;
  loadRefs: (refresh?: boolean) => Promise<void>;
  saveSelection: (update: {
    trainingRefs?: IdentitySelection['training_refs'];
    externalRefs?: IdentitySelection['external_refs'];
    samplePicks?: IdentitySelection['sample_picks'];
  }) => Promise<void>;
  addExternalFiles: (files: File[]) => Promise<void>;
  removeExternal: (names: string[]) => Promise<void>;
  startRun: (options: { samples: string[]; deviceMode: 'auto' | 'gpu' | 'cpu' }) => Promise<void>;
  cancel: () => Promise<void>;
  clear: (includeCache: boolean) => Promise<void>;
  report: CheckpointReport | null;
  reportLoading: boolean;
  loadReport: () => Promise<void>;
  saveCategories: (categories: Record<string, string>) => Promise<boolean>;
}

export default function useIdentityEval(job: Job): IdentityEvalApi {
  const jobId = job.id;
  const [refs, setRefs] = useState<IdentityRefs | null>(null);
  const [selection, setSelection] = useState<IdentitySelection | null>(null);
  const [results, setResults] = useState<IdentityResults | null>(null);
  const [progress, setProgress] = useState<IdentityProgress | null>(null);
  const [running, setRunning] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [source, setSource] = useState<IdentitySource | 'both'>('training');
  const [report, setReport] = useState<CheckpointReport | null>(null);
  const [reportLoading, setReportLoading] = useState(false);
  // the subject selection persists per job like the device mode does
  const [subject, setSubject] = usePersistentState<number | null>(`${jobId}:subject`, null);
  const [subjectsProposal, setSubjectsProposal] = useState<SubjectProposal | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const wasRunning = useRef(false);

  // multi-subject: confirmed subjects from the selection; the active subject
  // defaults to the first confirmed one until the user picks another. A
  // persisted id that is no longer confirmed falls back to the first one.
  const subjectsConfirmed = selection?.subjects?.confirmed === true;
  const confirmedSubjects = useMemo(
    () => (subjectsConfirmed ? selection?.subjects?.subjects ?? [] : []),
    [selection, subjectsConfirmed],
  );
  const activeSubject = subjectsConfirmed
    ? subject != null && confirmedSubjects.some(s => s.id === subject)
      ? subject
      : confirmedSubjects[0]?.id ?? null
    : null;
  // display name of the active subject for chips and pick-UI wording
  const subjectLabel = useMemo(
    () => (subjectsConfirmed ? subjectDisplayName(confirmedSubjects, activeSubject) : null),
    [subjectsConfirmed, activeSubject, confirmedSubjects],
  );

  const applyStatus = useCallback((data: StatusResponse) => {
    setRunning(data.running);
    setProgress(data.progress ?? null);
    if (data.results) setResults(data.results);
    if (data.selection) setSelection(data.selection);
    if (data.refs) setRefs(data.refs as IdentityRefs);
  }, []);

  // ``subjectOverride`` lets a caller that just changed the subject fetch for
  // the new one: the callback in scope still closes over the old state.
  const fetchStatus = useCallback(async (subjectOverride?: number | null) => {
    const subject = subjectOverride === undefined ? activeSubject : subjectOverride;
    try {
      const res = await apiClient.get<StatusResponse>(`/api/identity-eval/status`, {
        params: { jobId, subject: subject ?? undefined },
      });
      applyStatus(res.data);
    } catch (err) {
      console.error('identity-eval status failed:', err);
    }
  }, [applyStatus, jobId, activeSubject]);

  useEffect(() => {
    fetchStatus();
  }, [fetchStatus]);

  // poll while a worker is live (started here or elsewhere)
  useEffect(() => {
    if (!running) {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
      return;
    }
    pollRef.current = setInterval(fetchStatus, 2000);
    return () => {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, [running, fetchStatus]);

  const loadRefs = useCallback(
    async (refresh = false) => {
      setLoading(true);
      setError(null);
      try {
        const res = await apiClient.get<{ refs: IdentityRefs; selection: IdentitySelection; subjectsProposal?: SubjectProposal | null; error?: string }>(`/api/identity-eval/refs`, {
          params: { jobId, refresh: refresh ? 1 : undefined },
        });
        if (res.data.refs) setRefs(res.data.refs);
        if (res.data.selection) setSelection(res.data.selection);
        if (res.data.subjectsProposal !== undefined) setSubjectsProposal(res.data.subjectsProposal);
      } catch (err) {
        console.error('identity-eval refs failed:', err);
        setError('Failed to load references');
      } finally {
        setLoading(false);
      }
    },
    [jobId],
  );

  const addExternalFiles = useCallback(
    async (files: File[]) => {
      if (files.length === 0) return;
      setLoading(true);
      setError(null);
      try {
        const form = new FormData();
        form.append('jobId', jobId);
        for (const file of files) form.append('files', file);
        const res = await apiClient.post<{ refs: IdentityRefs; selection: IdentitySelection; error?: string }>(`/api/identity-eval/refs`, form);
        if (res.data.refs) setRefs(res.data.refs);
        if (res.data.selection) setSelection(res.data.selection);
      } catch (err) {
        console.error('identity-eval external add failed:', err);
        setError('Failed to add external references');
      } finally {
        setLoading(false);
      }
    },
    [jobId],
  );

  const removeExternal = useCallback(
    async (names: string[]) => {
      setLoading(true);
      try {
        const res = await apiClient.post<{ refs: IdentityRefs; selection: IdentitySelection }>(`/api/identity-eval/refs`, {
          jobId,
          removeExternal: names,
        });
        if (res.data.refs) setRefs(res.data.refs);
        if (res.data.selection) setSelection(res.data.selection);
      } catch (err) {
        console.error('identity-eval external remove failed:', err);
        setError('Failed to remove external references');
      } finally {
        setLoading(false);
      }
    },
    [jobId],
  );

  const startRun = useCallback(
    async ({ samples, deviceMode }: { samples: string[]; deviceMode: 'auto' | 'gpu' | 'cpu' }) => {
      setError(null);
      const sources = source === 'both' ? ['training', 'external'] : [source];
      try {
        const res = await apiClient.post<{ started?: boolean; alreadyRunning?: boolean; error?: string; state?: unknown }>(
          `/api/identity-eval/run`,
          { jobId, sources, deviceMode, samples },
        );
        if (res.data.error) {
          setError(res.data.error);
          return;
        }
        setRunning(true);
        fetchStatus();
      } catch (err) {
        console.error('identity-eval run failed:', err);
        setError('Failed to start evaluation');
      }
    },
    [jobId, source, fetchStatus],
  );

  const cancel = useCallback(async () => {
    try {
      await apiClient.post(`/api/identity-eval/cancel`, { jobId });
      setRunning(false);
      fetchStatus();
    } catch (err) {
      console.error('identity-eval cancel failed:', err);
      setError('Failed to cancel');
    }
  }, [jobId, fetchStatus]);

  const clear = useCallback(
    async (includeCache: boolean) => {
      try {
        await apiClient.post(`/api/identity-eval/clear`, { jobId, includeCache });
        setResults(null);
        setProgress(null);
        setReport(null);
      } catch (err) {
        console.error('identity-eval clear failed:', err);
        setError('Failed to clear results');
      }
    },
    [jobId],
  );

  // Checkpoint comparison report (Phase 2b): served from cache by the route,
  // recomputed by the compare worker when results or category tags changed.
  const loadReport = useCallback(async (subjectOverride?: number | null) => {
    const subject = subjectOverride === undefined ? activeSubject : subjectOverride;
    setReportLoading(true);
    try {
      const res = await apiClient.get<{ report: CheckpointReport | null; error?: string }>(`/api/identity-eval/compare`, {
        params: { jobId, subject: subject ?? undefined },
      });
      if (res.data.error) setError(res.data.error);
      setReport(res.data.report ?? null);
    } catch (err) {
      console.error('identity-eval compare failed:', err);
      setError('Failed to load checkpoint comparison');
    } finally {
      setReportLoading(false);
    }
  }, [jobId, activeSubject]);

  // Multi-subject: confirm the proposal (activates subjects mode) with
  // optional names. The next status/report fetch carries ?subject= and the
  // worker's next run scores per subject.
  //
  // `displayed` is the list the panel is showing: after an "Edit subjects"
  // re-discovery the proposal can shrink below the confirmed partition, and
  // the panel then keeps showing the confirmed subjects -- so confirming must
  // save that list, never the smaller proposal behind it. Returns true when
  // the save landed, so the caller keeps its editor open on failure.
  const confirmSubjects = useCallback(
    async (
      names: Record<number, string>,
      displayed?: { id: number; name?: string | null }[],
    ): Promise<boolean> => {
      // the input shows the proposal's name until you type over it, so a
      // cleared field would otherwise blank a name the proposal carried
      const subjects = (displayed ?? subjectsProposal?.subjects ?? []).map(s => ({
        id: s.id,
        name: (names[s.id] ?? s.name ?? subjectName(confirmedSubjects, s.id) ?? '').trim() || null,
      }));
      if (subjects.length === 0) {
        setError('No proposed subjects to confirm');
        return false;
      }
      try {
        await apiClient.post(`/api/identity-eval/refs`, {
          jobId,
          subjects: { confirmed: true, subjects },
        });
        setSelection(prev =>
          prev ? { ...prev, subjects: { confirmed: true, subjects } } : prev,
        );
        // keep the subject the user is looking at when the re-save still has
        // it: confirming again must not jump the whole panel to subject one
        const next = subjects.some(s => s.id === activeSubject) ? (activeSubject as number) : subjects[0].id;
        setSubject(next);
        // fetch for the confirmed subject now; the state update above is not
        // visible to these closures yet
        await fetchStatus(next);
        await loadReport(next);
        return true;
      } catch (err) {
        console.error('identity-eval subject confirm failed:', err);
        setError('Failed to confirm subjects');
        return false;
      }
    },
    [jobId, subjectsProposal, confirmedSubjects, activeSubject, setSubject, fetchStatus, loadReport],
  );

  const saveSelection = useCallback(
    async (update: {
      trainingRefs?: IdentitySelection['training_refs'];
      externalRefs?: IdentitySelection['external_refs'];
      samplePicks?: IdentitySelection['sample_picks'];
    }) => {
      setSelection(prev => (prev ? mergeSelection(prev, update) : prev));
      try {
        await apiClient.post(`/api/identity-eval/refs`, {
          jobId,
          trainingRefs: update.trainingRefs,
          externalRefs: update.externalRefs,
          samplePicks: update.samplePicks,
        });
        // Sample picks change the checkpoint report (pick resolution feeds
        // the stats/comparisons; twin marks feed the leakage rate) -- ref
        // exclusions do not (they affect the next run, not the stored one).
        // They also change the per-subject view the status route serves
        // (subjectView applies picks), so refetch it: in subjects mode the
        // pick UI reads the view's samples and would otherwise show the
        // pre-pick assignment until the next poll.
        if (update.samplePicks) {
          loadReport();
          fetchStatus();
        }
      } catch (err) {
        console.error('identity-eval selection save failed:', err);
        setError('Failed to save selection');
        fetchStatus();
      }
    },
    [jobId, fetchStatus, loadReport],
  );

  // Reference-entry writes go through here only. The refs route replaces an
  // entry wholesale per key, and an entry carries more than the field being
  // edited (a face pick, an image-level exclusion, the confirmed
  // face_subjects overrides) -- sending a fresh {excluded: true} object would
  // silently erase the overrides and revert the confirmed correction.
  const saveRefEntry = useCallback(
    async (source: 'training' | 'external', key: string, patch: IdentityRefEntry) => {
      const section = source === 'external' ? 'external_refs' : 'training_refs';
      const entry = mergeRefEntry(selection?.[section]?.[key], patch);
      await saveSelection(source === 'external' ? { externalRefs: { [key]: entry } } : { trainingRefs: { [key]: entry } });
    },
    [selection, saveSelection],
  );

  // Multi-subject: correct one reference face's subject assignment.
  const assignFaceSubject = useCallback(
    async (faceKey: string, faceIndex: number, subjectId: number, source: 'training' | 'external') => {
      const section = source === 'external' ? 'external_refs' : 'training_refs';
      const existing = selection?.[section]?.[faceKey];
      await saveRefEntry(source, faceKey, {
        face_subjects: { ...(existing?.face_subjects ?? {}), [String(faceIndex)]: subjectId },
      });
    },
    [selection, saveRefEntry],
  );

  // Multi-subject: drop one face's override so it returns to the proposal's
  // assignment. The route replaces the whole face_subjects map, so the pruned
  // map is the patch (an empty one clears the key).
  const clearFaceSubject = useCallback(
    async (faceKey: string, faceIndex: number, source: 'training' | 'external') => {
      const section = source === 'external' ? 'external_refs' : 'training_refs';
      const mapping = { ...(selection?.[section]?.[faceKey]?.face_subjects ?? {}) };
      delete mapping[String(faceIndex)];
      await saveRefEntry(source, faceKey, { face_subjects: mapping });
    },
    [selection, saveRefEntry],
  );

  // Returns true when the tags were persisted and the report recomputed;
  // the caller keeps its draft on false so edits survive a failed save.
  const saveCategories = useCallback(
    async (categories: Record<string, string>): Promise<boolean> => {
      setReportLoading(true);
      let ok = false;
      try {
        const res = await apiClient.post<{ report: CheckpointReport | null; categories: Record<string, string>; error?: string }>(
          `/api/identity-eval/compare`,
          { jobId, categories: sanitizeCategories(categories), subject: activeSubject },
        );
        if (res.data.error) setError(res.data.error);
        if (res.data.report) setReport(res.data.report);
        ok = !res.data.error;
      } catch (err) {
        console.error('identity-eval category save failed:', err);
        setError('Failed to save prompt categories');
      } finally {
        setReportLoading(false);
      }
      return ok;
    },
    [jobId, activeSubject],
  );

  // refresh the report when a run finishes (results.json just changed)
  useEffect(() => {
    if (wasRunning.current && !running) {
      loadReport();
    }
    wasRunning.current = running;
  }, [running, loadReport]);

  useEffect(() => {
    loadReport();
  }, [loadReport]);

  // Phase 2e: ambiguous samples with a subject-face pick behave as evaluated
  // everywhere in the UI (overlay, summaries, sorting) -- same resolution the
  // Python report builder applies, so both sides agree.
  const resolvedSamples = useMemo(
    () => resolveSamplePicks(results?.samples ?? [], selection?.sample_picks, activeSubject),
    [results, selection, activeSubject],
  );
  const index = useMemo(() => buildIdentityIndex(results ? { samples: resolvedSamples } : null), [results, resolvedSamples]);
  const disagreements = useMemo(
    () => rankDisagreements(resolvedSamples, source === 'both' ? 'combined' : source),
    [resolvedSamples, source],
  );
  const scoreSource: IdentitySource | 'combined' = source === 'both' ? 'combined' : source;

  return {
    refs,
    selection,
    results,
    resolvedSamples,
    index,
    disagreements,
    progress,
    running,
    loading,
    error,
    source,
    setSource,
    scoreSource,
    subjectsProposal,
    confirmedSubjects,
    subjectsConfirmed,
    subject: activeSubject,
    subjectLabel,
    setSubject,
    confirmSubjects,
    assignFaceSubject,
    clearFaceSubject,
    saveRefEntry,
    loadRefs,
    saveSelection,
    addExternalFiles,
    removeExternal,
    startRun,
    cancel,
    clear,
    report,
    reportLoading,
    loadReport,
    saveCategories,
  };
}
