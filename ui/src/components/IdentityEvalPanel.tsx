//
// Source toggle, reference management (exclude / face picks / external
// upload), device selector, run/cancel with progress, models indicator and
// the per-step summary. Opened from the Samples toolbar; does not change
// the sample grid when unused. Sub-components (FaceCropThumb, SampleScoreChip,
// MultiPersonSamples, TriggerAdherence) live in IdentityPanelSections.tsx.
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import classNames from 'classnames';
import { LuLoader, LuRefreshCw, LuX } from 'react-icons/lu';
import { FaPlay, FaStop, FaTrash } from 'react-icons/fa';
import type { Job } from '@prisma/client';
import type { IdentityEvalApi } from '@/hooks/useIdentityEval';
import {
  groupSummariesByStep,
  nextStepHint,
  normalizeRefPath,
  selectionForImage,
  type IdentityRefImage,
  type IdentitySampleResult,
  type IdentitySource,
} from '@/utils/identityEval';
import { sampleCountsLabel } from '@/utils/identityCheckpoint';
import usePersistentState from '@/hooks/usePersistentState';
import { encodeFilePathForUrl } from '@/utils/basic';
import IdentityCheckpointSection from './IdentityCheckpointSection';
import { openConfirm } from './ConfirmModal';
import {
  controlClass,
  FaceCropThumb,
  MultiPersonSamples,
  SampleScoreChip,
  TriggerAdherence,
} from './IdentityPanelSections';

const STATUS_BADGE = {
  ok: 'border-emerald-400/50 text-emerald-700 dark:text-emerald-300',
  // an uninstalled model is neutral information, never a red alarm
  missing: 'border-gray-400/50 text-gray-500 dark:text-gray-400',
} as const;

// Multi-subject (minimal): confirm the auto proposal (names + review-queue
// assignments), then switch the whole panel between confirmed subjects.
// Deliberately plain -- layout polish comes after user feedback.
const SUBJECT_REASON_LABEL: Record<string, string> = {
  low_confidence: 'low confidence',
  model_disagreement: 'models disagree',
  collision: 'same picture',
  no_anchors: 'no anchors',
};

function SubjectsSection({ identity }: { identity: IdentityEvalApi }) {
  const proposal = identity.subjectsProposal;
  const [names, setNames] = useState<Record<number, string>>({});
  // assignments saved from this section: the proposal only refreshes on a
  // discovery run, so the queue would otherwise keep showing them
  const [assigned, setAssigned] = useState<Record<string, number>>({});
  const confirmed = identity.subjectsConfirmed;
  const subjects = useMemo(
    () => (confirmed ? identity.confirmedSubjects : proposal?.subjects ?? []),
    [confirmed, identity.confirmedSubjects, proposal],
  );
  const reviewFaces = useMemo(
    () =>
      (proposal?.faces ?? []).filter(
        f => f.status === 'review' && assigned[`${f.key}#${f.face_index}`] === undefined,
      ),
    [proposal, assigned],
  );

  // One subject is the normal case: subjects mode would only drop the
  // unassigned faces from the reference set, so offer nothing.
  if (subjects.length < 2) return null;

  const queue =
    reviewFaces.length > 0 ? (
      <div className="space-y-1 text-[11px]">
        <div className="text-gray-500 dark:text-gray-400">
          Review queue: {reviewFaces.length} face{reviewFaces.length === 1 ? '' : 's'} need an owner (unassigned faces stay out of the reference sets):
        </div>
        <ul className="max-h-40 space-y-0.5 overflow-y-auto">
          {reviewFaces.map(f => (
            <li key={`${f.key}#${f.face_index}`} className="flex items-center gap-1">
              <span className="min-w-0 flex-1 truncate" title={f.key}>
                {f.key.split(/[\/]/).pop()} #{f.face_index}
              </span>
              <span className="shrink-0 text-[10px] text-amber-600 dark:text-amber-400">
                {f.reasons.map(reason => SUBJECT_REASON_LABEL[reason] ?? reason).join(', ')}
              </span>
              <select
                defaultValue=""
                aria-label={`Assign ${f.key} face ${f.face_index}`}
                className={classNames(controlClass, 'shrink-0 px-1 py-0.5 text-[10px]')}
                onChange={e => {
                  const value = e.target.value;
                  if (value === '') return;
                  const subjectId = Number(value);
                  setAssigned(prev => ({ ...prev, [`${f.key}#${f.face_index}`]: subjectId }));
                  void identity.assignFaceSubject(
                    f.key,
                    f.face_index,
                    subjectId,
                    f.source === 'external' ? 'external' : 'training',
                  );
                }}
              >
                <option value="">assign…</option>
                {subjects.map(s => (
                  <option key={s.id} value={s.id}>
                    {names[s.id] || s.name || `Subject ${s.id}`}
                  </option>
                ))}
              </select>
            </li>
          ))}
        </ul>
      </div>
    ) : null;

  if (confirmed) {
    return (
      <div className="space-y-2 rounded border border-gray-300 p-2 dark:border-gray-600">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold">Subject</span>
          <div className="flex overflow-hidden rounded border border-gray-300 text-xs dark:border-gray-600">
            {subjects.map(s => (
              <button
                key={s.id}
                type="button"
                onClick={() => identity.setSubject(s.id)}
                aria-pressed={identity.subject === s.id}
                className={classNames(
                  'px-2 py-1',
                  identity.subject === s.id
                    ? 'bg-blue-500 text-white'
                    : 'bg-white text-gray-700 hover:bg-gray-100 dark:bg-gray-900 dark:text-gray-300 dark:hover:bg-gray-800',
                )}
              >
                {s.name || `Subject ${s.id}`}
              </button>
            ))}
          </div>
          <span className="ml-auto text-[10px] text-gray-500 dark:text-gray-400">
            scores, checkpoints and leakage are per subject
          </span>
        </div>
        {queue}
      </div>
    );
  }

  if (!proposal) return null;

  return (
    <div className="space-y-2 rounded border border-gray-300 p-2 dark:border-gray-600">
      <div className="flex items-center gap-2">
        <span className="text-xs font-semibold">Subjects</span>
        <span className="text-[10px] text-gray-500 dark:text-gray-400">
          {proposal.subjects.length} proposed · {proposal.counts.anchors ?? 0} anchored · {reviewFaces.length} need review
        </span>
      </div>
      {proposal.subjects.map(s => (
        <label key={s.id} className="flex items-center gap-2 text-xs">
          <span className="w-28 shrink-0 text-gray-600 dark:text-gray-300">
            Subject {s.id} <span className="text-[10px] text-gray-400">({s.anchor_count ?? 0} refs)</span>
          </span>
          <input
            value={names[s.id] ?? s.name ?? ''}
            onChange={e => setNames(prev => ({ ...prev, [s.id]: e.target.value }))}
            placeholder="name (optional)"
            className={classNames(controlClass, 'flex-1')}
          />
        </label>
      ))}
      {queue}
      {proposal.notes.length > 0 && (
        <ul className="list-disc space-y-0.5 pl-4 text-[10px] text-gray-500 dark:text-gray-400">
          {proposal.notes.slice(0, 4).map((note, i) => (
            <li key={i}>{note}</li>
          ))}
        </ul>
      )}
      <button
        type="button"
        className={classNames(controlClass, 'px-2 py-1 text-xs')}
        onClick={() => void identity.confirmSubjects(names)}
      >
        Confirm {proposal.subjects.length} subjects
      </button>
      <div className="text-[10px] text-gray-500 dark:text-gray-400">
        Confirmation activates per-subject scoring; re-run Evaluate afterwards. Unassigned faces stay out of the reference sets.
      </div>
    </div>
  );
}

function imageUrl(path: string): string {
  return `/api/img/${encodeFilePathForUrl(path)}`;
}

function RefThumb({ image, selected, onClick }: { image: IdentityRefImage; selected: boolean; onClick: () => void }) {
  const label =
    image.status === 'ok'
      ? 'single face — included by default'
      : image.status === 'needs_review'
        ? 'multiple faces — needs a face pick before it can be used'
        : image.status === 'no_face'
          ? 'no face detected — excluded'
          : image.error ?? 'unreadable';
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={`${image.name} — ${label}`}
      aria-pressed={selected}
      title={`${image.name}\n${label}`}
      className={classNames(
        'relative block h-14 w-14 shrink-0 overflow-hidden rounded border-2 transition',
        selected ? 'border-blue-500' : 'border-transparent opacity-100',
        image.status === 'needs_review' && !selected && 'ring-2 ring-amber-500/70',
        image.status === 'no_face' || image.status === 'error' ? 'grayscale' : '',
      )}
    >
      <img src={imageUrl(image.path)} alt={image.name} className="h-full w-full object-cover" />
    </button>
  );
}

function RefSection({
  title,
  images,
  source,
  selection,
  onToggleExclude,
  onPickFace,
  onRemove,
  loading = false,
}: {
  title: string;
  images: IdentityRefImage[];
  loading?: boolean;
  source: IdentitySource;
  selection: IdentityEvalApi['selection'];
  onToggleExclude: (image: IdentityRefImage, excluded: boolean) => void;
  onPickFace: (image: IdentityRefImage, faceIndex: number) => void;
  onRemove?: (image: IdentityRefImage) => void;
}) {
  const [openImage, setOpenImage] = useState<IdentityRefImage | null>(null);
  const counts = useMemo(() => {
    const acc = { ok: 0, needs_review: 0, no_face: 0, error: 0 };
    for (const image of images) acc[image.status] = (acc[image.status] ?? 0) + 1;
    return acc;
  }, [images]);
  if (images.length === 0) {
    return (
      <div className="rounded border border-dashed border-gray-300 p-2 text-xs text-gray-500 dark:border-gray-600 dark:text-gray-400">
        {loading ? `${title}: discovering faces…` : `${title}: none yet`}
      </div>
    );
  }
  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between text-xs">
        <span className="font-semibold text-gray-900 dark:text-gray-100">{title}</span>
        <span className="text-gray-500 dark:text-gray-400">
          {counts.ok} ok · {counts.needs_review} need review · {counts.no_face + counts.error} excluded
        </span>
      </div>
      <div className="flex flex-wrap gap-1">
        {images.map(image => (
          <RefThumb key={image.path} image={image} selected={openImage?.path === image.path} onClick={() => setOpenImage(openImage?.path === image.path ? null : image)} />
        ))}
      </div>
      {openImage && (
        <div className="rounded border border-gray-300 bg-gray-50 p-2 text-xs dark:border-gray-600 dark:bg-gray-900">
          <div className="mb-2 break-all text-gray-600 dark:text-gray-300">{openImage.name}</div>
          {openImage.status === 'needs_review' && (
            <div className="mb-2 rounded bg-amber-500/10 p-1.5 text-amber-700 dark:text-amber-300">
              Multiple faces: pick the subject&apos;s face. Until then this reference is excluded — the largest face is
              never auto-picked.
            </div>
          )}
          <div className="flex flex-wrap items-center gap-2">
            {openImage.faces.map(face => {
              const current = selectionForImage(selection ?? null, openImage, source);
              const picked =
                current.face_index === face.index ||
                (current.face_index == null && openImage.faces.length === 1 && face.index === 0);
              return (
                <button
                  key={face.index}
                  type="button"
                  onClick={() => onPickFace(openImage, face.index)}
                  className={classNames('rounded p-0 transition', picked ? 'ring-2 ring-blue-500' : 'opacity-80 hover:opacity-100')}
                  aria-label={`Use face ${face.index + 1} of ${openImage.name} (detection ${face.det_score.toFixed(2)})`}
                  aria-pressed={picked}
                  title={`Use face ${face.index + 1} (det ${face.det_score.toFixed(2)})`}
                >
                  <FaceCropThumb src={openImage.path} bbox={face.bbox} />
                </button>
              );
            })}
            {openImage.faces.length === 0 && (
              <span className="text-gray-500 dark:text-gray-400">{openImage.error ?? 'No detectable face.'}</span>
            )}
          </div>
          {openImage.faces.length > 0 && (
            <div className="mt-2 flex flex-wrap items-center gap-2">
              <label className="flex items-center gap-1.5">
                <input
                  type="checkbox"
                  className="h-3.5 w-3.5 accent-blue-500"
                  checked={Boolean(selectionForImage(selection ?? null, openImage, source).excluded)}
                  onChange={e => onToggleExclude(openImage, e.target.checked)}
                />
                Exclude this reference
              </label>
              {onRemove && (
                <button type="button" className={controlClass} onClick={() => onRemove(openImage)}>
                  <FaTrash className="mr-1 inline" size={10} /> Remove
                </button>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

// Phase 2e: multi-person sample picker + leakage inspection. Picking the
// subject face resolves an "ambiguous" sample instantly (per-face scores
// already exist); non-subject faces show their leakage level per model
// against that model's own LOO band. Levels are informational — the tool's
// strongest wording is "possible duplicate"; "user-marked twin" is your own

interface IdentityEvalPanelProps {
  job: Job;
  identity: IdentityEvalApi;
  samplePaths: string[];
  onClose: () => void;
  onOpenSample: (path: string) => void;
  onFilterStep: (step: number) => void;
}

export default function IdentityEvalPanel({ job, identity, samplePaths, onClose, onOpenSample, onFilterStep }: IdentityEvalPanelProps) {
  const { refs, selection, results, resolvedSamples, progress, running, loading, error, source, report, reportLoading } = identity;
  const [deviceMode, setDeviceMode] = usePersistentState<'auto' | 'gpu' | 'cpu'>(`${job.id}:device`, 'auto');
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    identity.loadRefs(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.id]);

  const trainingImages = refs?.training?.images ?? [];
  const externalImages = refs?.external?.images ?? [];
  const models = (refs?.models ?? results?.models ?? {}) as Record<string, { active?: boolean; available?: boolean; reason?: string | null }>;
  const arcfaceOn = Boolean(models.arcface?.active);
  const sfaceOn = Boolean(models.sface?.active);
  const activeSource: IdentitySource | 'combined' = source === 'both' ? 'combined' : source;

  // Selection keys for training refs use the shared canonical form
  // (normalizeRefPath) -- exactly what selectionForImage reads and the
  // worker looks up, so exclusions/face picks survive the round-trip.
  const refKey = (image: IdentityRefImage, src: 'training' | 'external') =>
    src === 'external' ? image.name : normalizeRefPath(image.path);

  const handleToggleExclude = (src: 'training' | 'external') => (image: IdentityRefImage, excluded: boolean) => {
    const key = refKey(image, src);
    const update = { [key]: { excluded, face_index: selectionForImage(selection, image, src).face_index ?? null } };
    identity.saveSelection(src === 'external' ? { externalRefs: update } : { trainingRefs: update });
  };

  const handlePickFace = (src: 'training' | 'external') => (image: IdentityRefImage, faceIndex: number) => {
    const key = refKey(image, src);
    const update = { [key]: { excluded: false, face_index: faceIndex } };
    identity.saveSelection(src === 'external' ? { externalRefs: update } : { trainingRefs: update });
  };

  // Phase 2e: subject-face picks + twin marks per generated sample
  const samplePicks = selection?.sample_picks;
  const handleSaveSamplePick = (sample: IdentitySampleResult, faceIndex: number | null) => {
    const existing = samplePicks?.[sample.filename];
    const marks = faceIndex == null ? [] : (existing?.twin_confirmed ?? []).filter(i => i !== faceIndex);
    identity.saveSelection({
      samplePicks: { [sample.filename]: { face_index: faceIndex, ...(marks.length > 0 ? { twin_confirmed: marks } : {}) } },
    });
  };
  const handleToggleTwin = (sample: IdentitySampleResult, faceIndex: number) => {
    const existing = samplePicks?.[sample.filename];
    if (existing?.face_index == null) return; // a twin mark needs a subject first
    const marks = new Set(existing.twin_confirmed ?? []);
    if (marks.has(faceIndex)) marks.delete(faceIndex);
    else marks.add(faceIndex);
    const sorted = [...marks].sort((a, b) => a - b);
    identity.saveSelection({
      samplePicks: { [sample.filename]: { face_index: existing.face_index, ...(sorted.length > 0 ? { twin_confirmed: sorted } : {}) } },
    });
  };
  // "the subject is not in this picture" — replaces any face pick; un-marking
  // returns the sample to pending (face_index null), never to a stale pick
  const handleMarkAbsent = (sample: IdentitySampleResult, absent: boolean) => {
    identity.saveSelection({
      samplePicks: { [sample.filename]: absent ? { subject_absent: true } : { face_index: null } },
    });
  };

  const handleRun = () => {
    const doStart = () => identity.startRun({ samples: samplePaths, deviceMode });
    if (deviceMode === 'gpu' && job.status === 'running') {
      openConfirm({
        title: 'Force GPU while training?',
        message:
          'A training job is running on this GPU. Running the evaluation on it as well can starve training of VRAM ' +
          '(on Windows it may silently spill into system RAM). Continue anyway?',
        type: 'warning',
        confirmText: 'Run on GPU',
        onConfirm: doStart,
      });
      return;
    }
    doStart();
  };

  const progressTotal = progress?.total ?? 0;
  const progressDone = progress?.done ?? 0;
  // summaries see pick-resolved samples: a picked multi-face sample counts
  // as evaluated with its picked face's scores
  const summaries = groupSummariesByStep(resolvedSamples, activeSource);
  const looArcface = results?.refsets?.[activeSource]?.loo?.arcface ?? null;
  const looSface = results?.refsets?.[activeSource]?.loo?.sface ?? null;
  const latestSummary = summaries.length > 0 ? summaries[summaries.length - 1] : null;
  const maxMedianArcface = summaries.reduce((acc, row) => Math.max(acc, row.medianArcface ?? -Infinity), -Infinity);
  const maxMedianSface = summaries.reduce((acc, row) => Math.max(acc, row.medianSface ?? -Infinity), -Infinity);

  // ---- layout and guidance ------------------------------------------------
  const scoredCount = results?.samples.length ?? 0;
  const heroRef = trainingImages.find(image => image.status === 'ok') ?? trainingImages[0] ?? null;
  const datasetPath = typeof refs?.training?.datasets?.[0] === 'string' ? (refs.training.datasets[0] as string) : null;
  const datasetLabel = datasetPath
    ? (datasetPath
        .split(/[\\/]/)
        .filter(Boolean)
        .pop() ?? null)
    : null;
  const deviceResolved = results?.device?.resolved ?? null;
  const deviceRequested = results?.device?.requested ?? null;
  const deviceWarnings = [...(results?.device?.warnings ?? []), ...(results?.warnings ?? [])];
  const unpickedMulti = results?.samples.filter(sample => sample.status === 'ambiguous').length ?? 0;
  const absentMarks = Object.values(samplePicks ?? {}).filter(pick => pick?.subject_absent).length;
  const hint = nextStepHint({
    running,
    refsLoading: loading,
    hasRefs: trainingImages.length + externalImages.length > 0,
    trainingRefs: trainingImages.length,
    scoredSamples: scoredCount,
    unpickedMulti,
    absentMarks,
    hasReport: report != null,
  });
  const refsGroup = useRef<HTMLDetailsElement | null>(null);
  const samplesGroup = useRef<HTMLDetailsElement | null>(null);
  const checkpointsGroup = useRef<HTMLDetailsElement | null>(null);
  const scrollTo = (target: HTMLDetailsElement | null) => {
    if (!target) return;
    target.open = true;
    target.scrollIntoView({ block: 'start', behavior: 'smooth' });
  };
  const runHintAction = () => {
    switch (hint.action) {
      case 'refs':
        identity.loadRefs(true);
        break;
      case 'run':
        handleRun();
        break;
      case 'picks':
      case 'absent':
        scrollTo(samplesGroup.current);
        break;
      case 'report':
        identity.loadReport();
        break;
      default:
        break;
    }
  };
  const [tagsDirty, setTagsDirty] = useState(false);
  const handleClose = useCallback(() => {
    if (!tagsDirty) {
      onClose();
      return;
    }
    openConfirm({
      title: 'Discard unsaved prompt tags?',
      message: 'Your prompt-category edits were not saved. Closing the panel discards them.',
      type: 'warning',
      confirmText: 'Discard',
      onConfirm: onClose,
    });
  }, [tagsDirty, onClose]);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      const target = event.target as HTMLElement | null;
      if (target?.closest('input, textarea, select, [contenteditable="true"]')) return;
      handleClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [handleClose]);
  const handleRemoveExternal = (image: IdentityRefImage) => {
    openConfirm({
      title: 'Remove this reference?',
      message: `“${image.name}” is deleted from the external reference set. Adding it back re-runs face detection.`,
      type: 'warning',
      confirmText: 'Remove',
      onConfirm: () => identity.removeExternal([image.name]),
    });
  };


  return (
    <div
      role="complementary"
      aria-label="Identity evaluation panel"
      className="absolute inset-y-0 right-0 z-[15] flex w-[420px] max-w-[92vw] flex-col border-l border-gray-300 bg-gray-50 text-sm text-gray-900 dark:border-gray-700 dark:bg-gray-900 dark:text-gray-100"
    >
      {/* subject first: this panel is about one person's face, not about models */}
      <div className="flex items-start gap-2 border-b border-gray-300 px-3 py-2 dark:border-gray-700">
        {heroRef && heroRef.faces[0] ? (
          <FaceCropThumb src={heroRef.path} bbox={heroRef.faces[0].bbox} size={36} />
        ) : (
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded border border-dashed border-gray-400 text-[9px] text-gray-500 dark:text-gray-400">
            no ref
          </div>
        )}
        <div className="min-w-0 flex-1">
          <p className="text-[10px] uppercase tracking-wide text-gray-500 dark:text-gray-400">Identity evaluation</p>
          <h3 className="truncate text-sm font-semibold" title={datasetPath ?? job.name}>
            {job.name}
          </h3>
          <p className="truncate text-[11px] text-gray-500 dark:text-gray-400">
            {trainingImages.length} reference photo{trainingImages.length === 1 ? '' : 's'}
            {datasetLabel ? ` · ${datasetLabel}` : ''}
            {scoredCount > 0 ? ` · ${scoredCount} scored` : ''}
          </p>
        </div>
        <button
          type="button"
          className={controlClass}
          title="Re-discover reference faces"
          aria-label="Re-discover reference faces"
          onClick={() => identity.loadRefs(true)}
        >
          <LuRefreshCw className={classNames('inline', loading && 'animate-spin')} />
        </button>
        <button type="button" className={controlClass} onClick={handleClose} aria-label="Close identity panel">
          <LuX className="inline" />
        </button>
      </div>

      <div className="flex-1 space-y-3 overflow-y-auto p-3">
        {/* run bar: the primary action and its state stay above the fold */}
        <div className="space-y-2 rounded border border-gray-300 p-2 dark:border-gray-600">
          <div className="flex items-center gap-2">
            <span className="text-xs text-gray-500 dark:text-gray-400">References</span>
            <div className="flex overflow-hidden rounded border border-gray-300 text-xs dark:border-gray-600">
              {(['training', 'external', 'both'] as const).map(mode => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => identity.setSource(mode)}
                  aria-pressed={source === mode}
                  className={classNames(
                    'px-2 py-1 capitalize',
                    source === mode
                      ? 'bg-blue-500 text-white'
                      : 'bg-white text-gray-700 hover:bg-gray-100 dark:bg-gray-900 dark:text-gray-300 dark:hover:bg-gray-800',
                  )}
                >
                  {mode}
                </button>
              ))}
            </div>
            <label className="ml-auto flex items-center gap-1 text-xs">
              Device
              <select
                value={deviceMode}
                onChange={e => setDeviceMode(e.target.value as 'auto' | 'gpu' | 'cpu')}
                className={controlClass}
                title="Auto keeps the evaluation off the training GPU while a job is running"
              >
                <option value="auto">Auto</option>
                <option value="gpu">GPU</option>
                <option value="cpu">CPU</option>
              </select>
            </label>
          </div>
          <div className="flex items-center gap-2">
            {running ? (
              <button type="button" className={classNames(controlClass, 'flex items-center gap-1')} onClick={() => identity.cancel()}>
                <FaStop className="inline" /> Cancel
              </button>
            ) : (
              <button
                type="button"
                className={classNames(controlClass, 'flex items-center gap-1')}
                onClick={handleRun}
                disabled={samplePaths.length === 0}
                title="Score every sample of this job (all steps) against the selected reference sources"
              >
                <FaPlay className="inline" /> Evaluate {samplePaths.length} samples
              </button>
            )}
            {results && !running && (
              <span className={classNames('text-xs', results.completed ? 'text-emerald-600 dark:text-emerald-400' : 'text-amber-600 dark:text-amber-400')}>
                {results.completed ? 'complete' : 'partial'} · {results.samples.length} scored
              </span>
            )}
            {!running && samplePaths.length > 0 && <span className="text-[10px] text-gray-500 dark:text-gray-400">all steps</span>}
          </div>
          {/* what the run actually used, and where it had to compromise */}
          <div className="flex flex-wrap items-center gap-1 text-[10px]">
            <span
              className={classNames('rounded-full border px-1.5 py-0.5', arcfaceOn ? STATUS_BADGE.ok : STATUS_BADGE.missing)}
              title={models.arcface?.reason ?? 'ArcFace weights (~/.insightface/models/buffalo_l)'}
            >
              ArcFace {arcfaceOn ? 'active' : 'missing'}
            </span>
            <span
              className={classNames('rounded-full border px-1.5 py-0.5', sfaceOn ? STATUS_BADGE.ok : STATUS_BADGE.missing)}
              title={models.sface?.reason ?? 'SFace weights (user-supplied, Apache-2.0)'}
            >
              SFace {sfaceOn ? 'active' : 'not installed'}
            </span>
            {deviceResolved && (
              <span className="rounded-full border border-gray-400/50 px-1.5 py-0.5 text-gray-600 dark:text-gray-300">
                {deviceRequested ?? 'auto'} → {deviceResolved}
              </span>
            )}
            {deviceWarnings.length > 0 && (
              <details className="text-amber-700 dark:text-amber-300">
                <summary className="cursor-pointer select-none">
                  {deviceWarnings.length} device warning{deviceWarnings.length === 1 ? '' : 's'}
                </summary>
                <ul className="mt-0.5 list-disc space-y-0.5 pl-4 text-gray-500 dark:text-gray-400">
                  {deviceWarnings.slice(0, 6).map((warning, index) => (
                    <li key={index}>{warning}</li>
                  ))}
                </ul>
              </details>
            )}
          </div>
          {(running || progress) && (
            <div>
              <div className="mb-1 flex justify-between text-xs text-gray-500 dark:text-gray-400">
                <span>{progress?.phase === 'refs' ? 'detecting reference faces' : 'scoring samples'}</span>
                <span>
                  {progressDone}/{progressTotal || '…'}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded bg-gray-300 dark:bg-gray-700">
                <div
                  className={classNames('h-full transition-all duration-200', running ? 'bg-blue-500' : 'bg-emerald-500')}
                  style={{ width: `${progressTotal > 0 ? Math.min(100, (progressDone / progressTotal) * 100) : 0}%` }}
                />
              </div>
            </div>
          )}
          {/* errors sit next to the controls that produced them, with a way out */}
          {error && (
            <div className="flex items-start gap-2 rounded border border-red-400/60 bg-red-500/10 p-2 text-[11px] text-red-700 dark:text-red-300">
              <span className="min-w-0 flex-1">{error}</span>
              <button
                type="button"
                className={classNames(controlClass, 'shrink-0 px-1.5 py-0.5 text-[10px]')}
                onClick={() => {
                  identity.loadRefs(false);
                  void identity.loadReport();
                }}
              >
                Re-sync
              </button>
            </div>
          )}
          {progress?.error && (
            <div className="rounded border border-red-400/60 bg-red-500/10 p-2 text-[11px] text-red-700 dark:text-red-300">
              The worker stopped: {progress.error}. Details are in{' '}
              <code className="break-all">output/{job.name}/identity_eval/run.log</code>.
            </div>
          )}
        </div>

        {/* multi-subject: proposal confirmation + subject selector (minimal) */}
        {(identity.subjectsProposal || identity.subjectsConfirmed) && (
          <SubjectsSection identity={identity} />
        )}

        {/* one instruction at a time: what this panel needs from you next */}
        <div className="flex items-start gap-2 rounded border border-blue-400/40 bg-blue-500/[0.06] px-2 py-1.5 text-[11px] leading-snug">
          <span className="min-w-0 flex-1">
            <span className="font-medium">Next: </span>
            {hint.text}
          </span>
          {hint.action && (
            <button
              type="button"
              className={classNames(controlClass, 'shrink-0 px-1.5 py-0.5 text-[10px]')}
              onClick={runHintAction}
            >
              {hint.action === 'refs'
                ? 'Re-scan'
                : hint.action === 'run'
                  ? 'Run'
                  : hint.action === 'report'
                    ? 'Recompute'
                    : 'Open'}
            </button>
          )}
        </div>

        {/* jump bar: three groups instead of twelve stacked cards */}
        <nav aria-label="Identity panel sections" className="flex flex-wrap gap-1">
          {(
            [
              ['References', refsGroup],
              ['Samples & picks', samplesGroup],
              ['Checkpoints', checkpointsGroup],
            ] as const
          ).map(([label, target]) => (
            <button
              key={label}
              type="button"
              className={classNames(controlClass, 'px-1.5 py-0.5 text-[10px]')}
              onClick={() => scrollTo(target.current)}
            >
              {label}
            </button>
          ))}
        </nav>

        {/* 1. references */}
        <details
          ref={refsGroup}
          open={trainingImages.length === 0 && externalImages.length === 0}
          className="rounded border border-gray-300 dark:border-gray-600"
        >
          <summary className="cursor-pointer select-none px-2 py-1 text-xs font-semibold">
            References
            <span className="font-normal text-gray-500 dark:text-gray-400">
              {' '}
              · {trainingImages.length} training · {externalImages.length} external
            </span>
          </summary>
          <div className="space-y-3 p-2">
            <RefSection
              title="Training references"
              source="training"
              images={trainingImages}
              selection={selection}
              loading={loading}
              onToggleExclude={handleToggleExclude('training')}
              onPickFace={handlePickFace('training')}
            />
            <div className="space-y-2">
              <RefSection
                title="External references"
                source="external"
                images={externalImages}
                selection={selection}
                loading={loading}
                onToggleExclude={handleToggleExclude('external')}
                onPickFace={handlePickFace('external')}
                onRemove={image => handleRemoveExternal(image)}
              />
              <div>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/jpeg,image/png,image/webp"
                  multiple
                  className="hidden"
                  onChange={e => {
                    const files = Array.from(e.target.files ?? []);
                    if (files.length > 0) identity.addExternalFiles(files);
                    e.target.value = '';
                  }}
                />
                <button type="button" className={controlClass} onClick={() => fileInputRef.current?.click()}>
                  Add images…
                </button>
                <p className="mt-1 text-[10px] text-gray-500 dark:text-gray-400">
                  External references test generalization on photos the training never saw; training-ref similarity partly
                  measures memorization.
                </p>
              </div>
            </div>
          </div>
        </details>

        {/* 2. the two decisions only you can make */}
        <details ref={samplesGroup} open={unpickedMulti > 0} className="rounded border border-gray-300 dark:border-gray-600">
          <summary className="cursor-pointer select-none px-2 py-1 text-xs font-semibold">
            Samples &amp; picks
            <span className="font-normal text-gray-500 dark:text-gray-400">
              {unpickedMulti > 0 ? ` · ${unpickedMulti} need a pick` : scoredCount > 0 ? ` · ${scoredCount} scored` : ''}
              {absentMarks > 0 ? ` · ${absentMarks} marked absent` : ''}
            </span>
          </summary>
          <div className="space-y-3 p-2">
            {results && results.samples.length > 0 ? (
              <>
                <MultiPersonSamples
                  samples={results.samples}
                  picks={samplePicks}
                  trainingRefs={trainingImages}
                  externalRefs={externalImages}
                  results={results}
                  source={activeSource}
                  onSavePick={handleSaveSamplePick}
                  onMarkAbsent={handleMarkAbsent}
                  onToggleTwin={handleToggleTwin}
                  onOpenSample={onOpenSample}
                />
                <TriggerAdherence
                  samples={results.samples}
                  picks={samplePicks}
                  results={results}
                  source={activeSource}
                  onMarkAbsent={handleMarkAbsent}
                  onOpenSample={onOpenSample}
                />
              </>
            ) : (
              <p className="text-[11px] text-gray-500 dark:text-gray-400">
                Nothing scored yet — run the evaluation to pick subject faces and mark no-trigger prompts.
              </p>
            )}
          </div>
        </details>

        {/* 3. the numbers: graph and headline first, tables after */}
        <details ref={checkpointsGroup} open className="rounded border border-gray-300 dark:border-gray-600">
          <summary className="cursor-pointer select-none px-2 py-1 text-xs font-semibold">Checkpoints &amp; retention</summary>
          <div className="space-y-3 p-2">
            {results && results.samples.length > 0 && (
              <IdentityCheckpointSection
                report={report}
                loading={reportLoading}
                onRefresh={identity.loadReport}
                onSaveCategories={identity.saveCategories}
                onOpenSample={filename => {
                  const sample = identity.index.get(filename);
                  if (sample) onOpenSample(sample.path);
                }}
                onFilterStep={onFilterStep}
                storageKey={job.id}
                onDirtyChange={setTagsDirty}
              />
            )}

            {results && results.samples.length > 0 && (
              <details className="rounded border border-gray-300 dark:border-gray-600">
                <summary className="cursor-pointer select-none px-2 py-1 text-xs font-medium">
                  Per-step medians (live from results.json)
                </summary>
                <div className="space-y-2 p-2">
                  <p className="text-[10px] text-gray-500 dark:text-gray-400">
                    {activeSource === 'combined' ? 'training + external' : activeSource} refs · medians exclude ambiguous,
                    failed and subject-absent samples
                  </p>
                  <table className="w-full table-fixed text-xs tabular-nums">
                    <thead>
                      <tr className="text-gray-500 dark:text-gray-400">
                        <th className="text-left font-medium">Step</th>
                        <th
                          className="font-medium"
                          title="Median ArcFace similarity to the reference faces — higher = closer. ArcFace and SFace use different scales; never compare across models."
                        >
                          ArcFace med
                        </th>
                        <th className="font-medium" title="Median SFace similarity to the reference faces — higher = closer">
                          SFace med
                        </th>
                        <th className="font-medium" title="Same count vocabulary as the checkpoint table; zero counts are hidden">
                          samples
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {summaries.map(row => {
                        const bestA = row.medianArcface != null && row.medianArcface === maxMedianArcface;
                        const bestS = row.medianSface != null && row.medianSface === maxMedianSface;
                        return (
                          <tr key={row.step} className="border-t border-gray-200 dark:border-gray-700">
                            <td className="py-0.5 text-left">{row.step.toLocaleString()}</td>
                            <td
                              className={classNames(
                                'py-0.5 text-center',
                                bestA && 'bg-blue-500/10 font-semibold text-gray-900 dark:text-gray-50',
                              )}
                            >
                              {bestA && (
                                <span title="highest median across steps" className="text-blue-500">
                                  ▲
                                </span>
                              )}{' '}
                              {row.medianArcface?.toFixed(3) ?? '–'}
                              {looArcface !== null && <span className="text-gray-400"> ({looArcface.toFixed(3)})</span>}
                            </td>
                            <td
                              className={classNames(
                                'py-0.5 text-center',
                                bestS && 'bg-blue-500/10 font-semibold text-gray-900 dark:text-gray-50',
                              )}
                            >
                              {bestS && (
                                <span title="highest median across steps" className="text-blue-500">
                                  ▲
                                </span>
                              )}{' '}
                              {row.medianSface?.toFixed(3) ?? '–'}
                              {looSface !== null && <span className="text-gray-400"> ({looSface.toFixed(3)})</span>}
                            </td>
                            <td className="py-0.5 text-center text-gray-500 dark:text-gray-400">
                              {sampleCountsLabel({
                                evaluated: row.evaluated,
                                ambiguous: row.ambiguous,
                                no_face: 0,
                                failed: row.failed,
                                subject_absent: row.absent,
                              })}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                  <p className="text-[10px] text-gray-500 dark:text-gray-400">
                    Numbers in parentheses are the LOO band — how similar your reference photos are to each other. ▲ marks
                    the highest median, not a verdict.
                  </p>
                  {latestSummary && latestSummary.highest.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1 text-xs">
                      <span className="text-gray-500 dark:text-gray-400">
                        highest at step {latestSummary.step.toLocaleString()}:
                      </span>
                      {latestSummary.highest.map(sample => (
                        <SampleScoreChip key={sample.filename} sample={sample} source={activeSource} tone="high" onOpen={onOpenSample} />
                      ))}
                    </div>
                  )}
                  {latestSummary && latestSummary.lowest.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1 text-xs">
                      <span className="text-gray-500 dark:text-gray-400">
                        lowest at step {latestSummary.step.toLocaleString()}:
                      </span>
                      {latestSummary.lowest.map(sample => (
                        <SampleScoreChip key={sample.filename} sample={sample} source={activeSource} tone="low" onOpen={onOpenSample} />
                      ))}
                    </div>
                  )}
                </div>
              </details>
            )}
          </div>
        </details>

        {/* help last: the numbers first, the explanation on demand */}
        <details className="text-xs text-gray-500 dark:text-gray-400">
          <summary className="cursor-pointer select-none font-medium text-gray-600 dark:text-gray-300">
            How to read these numbers
          </summary>
          <ul className="mt-1 list-disc space-y-0.5 pl-4">
            <li>
              <span className="font-medium">ArcFace / SFace</span> are two independent face-recognition models. Their scales
              differ — never compare an ArcFace number to an SFace number.
            </li>
            <li>
              The <span className="font-medium">leave-one-out (LOO) band</span> is how similar your reference photos are to
              <em> each other</em> — a same-person baseline. Strong generated faces often land near or slightly above it;
              well below it means weak likeness.
            </li>
            <li>
              Sample counts: <span className="font-medium">ok</span> = one face, scored ·{' '}
              <span className="font-medium">amb</span> = multiple faces, no subject picked yet ·{' '}
              <span className="font-medium">abs</span> = you marked the subject as not in the picture ·{' '}
              <span className="font-medium">no-face</span> = nothing detected · <span className="font-medium">fail</span> =
              error.
            </li>
            <li>
              <span className="font-medium">A≠S</span> on a sample card means the two models rank that sample more than a
              third of the set apart — neither is wrong, but a disagreement is worth a look yourself.
            </li>
            <li>
              <span className="font-medium">▲</span> marks the highest median — where similarity peaks. When checkpoints are
              close, trust the paired verdicts (a difference is only real when its 95% confidence interval excludes 0), then
              judge the samples by eye.
            </li>
          </ul>
        </details>

        {/* housekeeping */}
        <div className="flex items-center gap-2 border-t border-gray-300 pt-2 text-xs dark:border-gray-700">
          <button
            type="button"
            className={controlClass}
            disabled={running}
            onClick={() =>
              openConfirm({
                title: 'Clear results',
                message: 'Delete the evaluation results for this job? References and the embedding cache are kept.',
                type: 'warning',
                confirmText: 'Clear',
                onConfirm: () => identity.clear(false),
              })
            }
          >
            Clear results
          </button>
          <button
            type="button"
            className={controlClass}
            disabled={running}
            onClick={() =>
              openConfirm({
                title: 'Clear results and cache',
                message: 'Delete both the results and the embedding cache? Reference faces are re-detected on the next run.',
                type: 'warning',
                confirmText: 'Clear all',
                onConfirm: () => identity.clear(true),
              })
            }
          >
            Clear results + cache
          </button>
          {running && <LuLoader className="inline animate-spin text-blue-500" />}
        </div>
      </div>
    </div>
  );
}
