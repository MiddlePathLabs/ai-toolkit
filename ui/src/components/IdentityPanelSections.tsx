//
// Sub-components extracted from IdentityEvalPanel: the shared face-crop thumb,
// the score chip, and the two large sample pickers (multi-person subject picks
// and trigger-adherence marks). Kept here so the main panel file stays focused
// on orchestration and layout.
import { useMemo, useState } from 'react';
import classNames from 'classnames';
import type { IdentityEvalApi } from '@/hooks/useIdentityEval';
import {
  absentPickFor,
  absenceVerdict,
  classifyFaceLevel,
  normalizeRefPath,
  promptLabel,
  sampleCropSource,
  subjectFaceOf,
  twinMarked,
  twinPickFor,
  type IdentityFace,
  type IdentityRefImage,
  type IdentitySampleResult,
  type IdentitySelection,
  type IdentitySource,
} from '@/utils/identityEval';
import { leakLevelLabel } from '@/utils/identityCheckpoint';
import { encodeFilePathForUrl } from '@/utils/basic';

export const controlClass =
  'rounded border border-gray-300 bg-white px-2 py-1 text-sm text-gray-900 dark:border-gray-600 dark:bg-gray-900 dark:text-gray-100 focus-visible:outline focus-visible:outline-2 focus-visible:outline-blue-500';

function imageUrl(path: string): string {
  return `/api/img/${encodeFilePathForUrl(path)}`;
}

// CSS face crop: the image is scaled so the bbox (plus a little margin)
// covers the box and is centred on the bbox centre -- a real crop view
// without server-side thumbnails. `max-w-none` is load-bearing: Tailwind's
// preflight clamps imgs to 100% of the container, which squeezed the
// scaled-up image horizontally into the box (the "squished face" bug).
// A "no preview" state covers images that fail to load.
export function FaceCropThumb({ src, bbox, size = 72, margin = 0.25 }: { src: string; bbox: number[]; size?: number; margin?: number }) {
  const [natural, setNatural] = useState<{ w: number; h: number } | null>(null);
  const [failed, setFailed] = useState(false);
  const [x1, y1, x2, y2] = bbox;
  const w = Math.max(x2 - x1, 1);
  const h = Math.max(y2 - y1, 1);
  // cover-fill with a zoom cap so tiny distant faces don't dissolve into
  // pixels (a capped face letterboxes a hair instead of over-zooming)
  const scale = natural ? Math.min(Math.max(size / w, size / h) * (1 + margin), 4) : 1;
  return (
    <div
      className="relative overflow-hidden rounded border border-gray-300 bg-gray-900 dark:border-gray-600"
      style={{ width: size, height: size }}
    >
      {failed ? (
        <span className="absolute inset-0 flex items-center justify-center px-1 text-center text-[9px] leading-tight text-gray-500 dark:text-gray-400">
          no preview
        </span>
      ) : (
        natural && (
          <img
            src={imageUrl(src)}
            alt="face crop"
            className="absolute max-w-none origin-top-left"
            style={{
              width: natural.w * scale,
              height: natural.h * scale,
              left: size / 2 - (x1 + w / 2) * scale,
              top: size / 2 - (y1 + h / 2) * scale,
            }}
          />
        )
      )}
      <img
        src={imageUrl(src)}
        alt=""
        className="hidden"
        onLoad={e => {
          const img = e.target as HTMLImageElement;
          setNatural({ w: img.naturalWidth, h: img.naturalHeight });
        }}
        onError={() => setFailed(true)}
      />
    </div>
  );
}

// Clickable ArcFace score chip for the highest/lowest sample links: opens the
// sample, tooltip carries both models' scores.
export function SampleScoreChip({
  sample,
  source,
  tone,
  onOpen,
}: {
  sample: IdentitySampleResult;
  source: IdentitySource | 'combined';
  tone: 'high' | 'low';
  onOpen: (path: string) => void;
}) {
  const arcface = sample.primary?.arcface?.[source]?.mean;
  const sface = sample.primary?.sface?.[source]?.mean;
  const scoreBits = [
    arcface != null ? `ArcFace ${arcface.toFixed(3)}` : null,
    sface != null ? `SFace ${sface.toFixed(3)}` : null,
  ].filter(Boolean);
  return (
    <button
      type="button"
      className={classNames(
        'rounded border px-1.5 py-0.5 tabular-nums hover:bg-gray-100 dark:hover:bg-gray-800',
        tone === 'high'
          ? 'border-emerald-400/60 text-emerald-700 dark:text-emerald-300'
          : 'border-gray-400/60 text-gray-600 dark:text-gray-300',
      )}
      onClick={() => onOpen(sample.path)}
      title={`Step ${sample.step?.toLocaleString()} · ${promptLabel(sample.prompt_idx)}\n${scoreBits.join(' · ')}\nclick to open`}
    >
      {arcface != null ? arcface.toFixed(3) : sface != null ? `S ${sface.toFixed(3)}` : '–'}
    </button>
  );
}

// Every subject-mode variant of the pickers' wording in one place: each of
// these labels otherwise carried its own inline `subjectLabel ? a : b`
// branch (two of them nested three deep), which buried the JSX and made a
// wording change a scatter of edits. `subjectLabel` is null outside subjects
// mode, so the single-subject strings are exactly the old ones.
export function pickWording(subjectLabel?: string | null) {
  const label = subjectLabel ?? null;
  return {
    scopeNote: label ? `Picks and marks here apply to ${label}. ` : '',
    absentChip: label ? `${label} absent` : 'no subject',
    absentChipTitle: label
      ? `You marked ${label} as not in this picture — the sample is excluded from ${label}'s likeness summaries and checked for trigger adherence instead`
      : 'You marked the subject as not in this picture — the sample is excluded from likeness summaries and checked for trigger adherence instead',
    pickHintAbsent: label
      ? `marked as “${label} is not in this picture” — click a face to pick ${label} after all`
      : 'marked as subject-absent — click a face to pick a subject after all',
    pickHint: label
      ? `click ${label}'s face — the other faces are then checked for duplication of ${label}`
      : 'click a face to set it as the subject — the other faces are then checked for duplication',
    // a face picked here can be un-picked; a face the subject partition
    // resolved cannot (there is no negative override -- "mark absent" is that
    // statement), so the control must not promise an un-pick it cannot do
    subjectFaceAria: (faceIndex: number, fromAssignment: boolean) =>
      fromAssignment
        ? `Face ${faceIndex + 1} is ${label ?? 'the subject'}, assigned by the subject partition — mark the sample absent to exclude it`
        : `Face ${faceIndex + 1} is ${label ?? 'the subject'} — click to un-pick`,
    subjectFaceTitle: (fromAssignment: boolean) =>
      fromAssignment
        ? `assigned by the subject partition — use “mark ${label ?? 'the subject'} absent” to take this sample out`
        : 'subject face — click to un-pick',
    pickFaceAria: (faceIndex: number, filename: string) =>
      label
        ? `Make face ${faceIndex + 1} ${label}'s face in ${filename}`
        : `Make face ${faceIndex + 1} the subject of ${filename}`,
    absentToggleLabel: (absent: boolean) =>
      absent
        ? label
          ? `✓ ${label} absent`
          : '✓ no one is the subject'
        : label
          ? `mark ${label} absent`
          : 'No one is the subject',
    absentToggleTitle: (absent: boolean) =>
      absent
        ? label
          ? `Click to un-mark — the sample returns to needing a ${label} pick`
          : 'Click to un-mark — the sample returns to needing a subject pick'
        : label
          ? `Mark that none of these faces is ${label} (e.g. a prompt without the trigger). The sample leaves ${label}'s likeness summaries and joins the trigger-adherence check instead.`
          : 'Mark that none of these faces is your subject (e.g. a prompt without the trigger). The sample leaves the likeness summaries and joins the trigger-adherence check instead.',
    triggerIntro: label ? `Marks here apply to ${label}. ` : '',
    triggerSubject: label ?? 'your subject',
    triggerMarkLabel: (marked: boolean) =>
      marked ? (label ? `✓ ${label} absent` : '✓ absent') : label ? `mark ${label} absent` : 'mark absent',
    triggerMarkTitle: (marked: boolean) =>
      marked
        ? label
          ? `Un-mark — the sample returns to ${label}'s likeness summaries`
          : 'Un-mark — the sample returns to the likeness summaries'
        : label
          ? `Mark: ${label} is not in this picture`
          : 'Mark: the subject is not in this picture',
  };
}

// Phase 2e: multi-person sample picker + leakage inspection. Picking the
// subject face resolves an "ambiguous" sample instantly (per-face scores
// already exist); non-subject faces show their leakage level per model
// against that model's own LOO band. Levels are informational — the tool's
// strongest wording is "possible duplicate"; "user-marked twin" is your own
// mark, never the tool's claim.
export function MultiPersonSamples({
  samples,
  picks,
  trainingRefs,
  externalRefs,
  results,
  source,
  subjectScope,
  subjectLabel,
  onSavePick,
  onMarkAbsent,
  onToggleTwin,
  onOpenSample,
}: {
  samples: IdentitySampleResult[];
  picks: IdentitySelection['sample_picks'] | null | undefined;
  trainingRefs: IdentityRefImage[];
  externalRefs: IdentityRefImage[];
  results: IdentityEvalApi['results'];
  source: IdentitySource | 'combined';
  // multi-subject: the active subject picks/marks are scoped to (null in
  // single-subject jobs) and its display name for wording
  subjectScope?: number | null;
  subjectLabel?: string | null;
  onSavePick: (sample: IdentitySampleResult, faceIndex: number | null) => void;
  onMarkAbsent: (sample: IdentitySampleResult, absent: boolean) => void;
  onToggleTwin: (sample: IdentitySampleResult, faceIndex: number) => void;
  onOpenSample: (path: string) => void;
}) {
  const multi = useMemo(
    () =>
      samples
        .filter(s => s.faces.length >= 2)
        .sort((a, b) => (b.step ?? 0) - (a.step ?? 0) || a.filename.localeCompare(b.filename)),
    [samples],
  );
  const [openFile, setOpenFile] = useState<string | null>(null);
  // reference lookup for the closest-reference crop: training keys are the
  // canonical path form (normalizeRefPath), external keys are content names
  const refByKey = useMemo(() => {
    const map = new Map<string, IdentityRefImage>();
    for (const image of trainingRefs) map.set(normalizeRefPath(image.path), image);
    for (const image of externalRefs) map.set(image.name, image);
    return map;
  }, [trainingRefs, externalRefs]);
  if (multi.length === 0) return null;

  const loo = (model: string): number | null => results?.refsets?.[source]?.loo?.[model] ?? null;
  const w = pickWording(subjectLabel);
  // per-model leakage chips for one non-subject face (current source only)
  const levelsFor = (face: IdentityFace): { model: 'arcface' | 'sface'; level: 'resembles' | 'likely_duplicate'; mean: number; band: number }[] => {
    const out: { model: 'arcface' | 'sface'; level: 'resembles' | 'likely_duplicate'; mean: number; band: number }[] = [];
    for (const model of ['arcface', 'sface'] as const) {
      const mean = face.scores?.[model]?.[source]?.mean ?? null;
      const band = loo(model);
      const level = classifyFaceLevel(mean, band);
      if (level && mean != null && band != null) out.push({ model, level, mean, band });
    }
    return out;
  };
  // the closest reference crop next to a non-subject face (results v3+;
  // hidden for older evaluations)
  const closestRefOf = (face: IdentityFace): { image: IdentityRefImage; bbox: number[]; sim: number } | null => {
    for (const model of ['arcface', 'sface'] as const) {
      const entry = face.closest_ref?.[model]?.[source];
      if (entry?.key) {
        const image = refByKey.get(entry.key);
        const refFace = image?.faces[entry.face_index ?? 0];
        if (image && refFace) return { image, bbox: refFace.bbox, sim: entry.sim };
      }
    }
    return null;
  };

  return (
    <div className="space-y-2 rounded border border-gray-300 p-2 dark:border-gray-600">
      <div className="flex items-baseline justify-between">
        <span className="text-xs font-semibold" title="Multi-face samples: pick which face is the intended subject — the sample then counts as evaluated (its picked face joins the summaries). Other faces are checked against the reference band for duplication of the subject.">
          Multi-person samples
        </span>
        <span className="text-xs text-gray-500 dark:text-gray-400">
          {multi.length} · {multi.filter(s => subjectFaceOf(s, picks, subjectScope).index != null).length} picked
        </span>
      </div>
      <p className="text-[10px] text-gray-500 dark:text-gray-400">
        {w.scopeNote}
        Click the intended subject&apos;s face. &quot;possible duplicate&quot; = that face scores at or above the LOO band (as close to
        your references as they are to each other); &quot;resembles subject&quot; = within {0.1.toFixed(1)} below it — informational. Levels
        are per model; mark a twin yourself when you see one at full resolution.
      </p>
      <div className="space-y-1.5">
        {multi.map(sample => {
          const twinPick = twinPickFor(sample, picks, subjectScope);
          const absent = absentPickFor(sample, picks, subjectScope) !== null;
          const subjectFace = subjectFaceOf(sample, picks, subjectScope);
          const subject = absent ? null : subjectFace.index;
          // a face the subject partition resolved is not a pick: there is no
          // negative override, so it can only be excluded with "mark absent"
          const assignedNotPicked = !absent && subjectFace.source === 'assignment';
          const open = openFile === sample.filename;
          // "flagged" keeps the checkpoint rate's meaning (possible duplicate
          // or user twin mark); resembles-level faces get their own count
          const nonSubject = subject == null ? sample.faces : sample.faces.filter(f => f.index !== subject);
          const flagged = nonSubject.filter(
            f => levelsFor(f).some(l => l.level === 'likely_duplicate') || twinMarked(twinPick, f.index),
          ).length;
          const resembles = nonSubject.filter(
            f => !levelsFor(f).some(l => l.level === 'likely_duplicate') && !twinMarked(twinPick, f.index) && levelsFor(f).length > 0,
          ).length;
          return (
            <div key={sample.filename} className="rounded border border-gray-200 dark:border-gray-700">
              <button
                type="button"
                className="flex w-full items-center gap-2 px-1.5 py-1 text-left text-xs hover:bg-gray-100 dark:hover:bg-gray-800"
                onClick={() => setOpenFile(open ? null : sample.filename)}
              >
                {sample.faces[0] && <FaceCropThumb src={sampleCropSource(sample)} bbox={sample.faces[0].bbox} size={32} />}
                <span className="min-w-0 flex-1 truncate text-gray-700 dark:text-gray-200" title={sample.filename}>
                  step {sample.step?.toLocaleString() ?? '?'} · {promptLabel(sample.prompt_idx)}
                  {sample.is_raw ? ' · raw' : ''}
                </span>
                {absent ? (
                  <span
                    className="shrink-0 rounded border border-sky-400/60 px-1 text-[10px] text-sky-700 dark:text-sky-300"
                    title={w.absentChipTitle}
                  >
                    {w.absentChip} · excluded
                  </span>
                ) : subject == null ? (
                  <span className="shrink-0 rounded border border-amber-400/60 px-1 text-[10px] text-amber-700 dark:text-amber-300">needs pick</span>
                ) : (
                  <span className="shrink-0 rounded border border-emerald-400/50 px-1 text-[10px] text-emerald-700 dark:text-emerald-300">
                    picked{flagged > 0 ? ` · ${flagged} flagged` : resembles > 0 ? ` · ${resembles} resembles` : ''}
                  </span>
                )}
              </button>
              {open && (
                <div className="space-y-1.5 border-t border-gray-200 p-1.5 dark:border-gray-700">
                  <p className="text-[10px] text-gray-400 dark:text-gray-500">
                    {absent ? w.pickHintAbsent : w.pickHint}
                  </p>
                  {sample.faces.map(face => {
                    const isSubject = face.index === subject;
                    const levels = isSubject ? [] : levelsFor(face);
                    const twin = !isSubject && twinMarked(twinPick, face.index);
                    const closest = !isSubject ? closestRefOf(face) : null;
                    const scoreBits = (['arcface', 'sface'] as const)
                      .map(model => {
                        const entry = face.scores?.[model]?.[source];
                        return entry?.mean != null ? `${model === 'arcface' ? 'ArcFace' : 'SFace'} ${entry.mean.toFixed(3)}` : null;
                      })
                      .filter(Boolean)
                      .join(' · ');
                    return (
                      <div
                        key={face.index}
                        className={classNames(
                          'flex items-center gap-2 rounded border p-1.5',
                          isSubject ? 'border-blue-400/60 bg-blue-500/5 dark:border-blue-500/40' : twin ? 'border-purple-400/50 dark:border-purple-500/40' : 'border-gray-200 dark:border-gray-700',
                        )}
                      >
                        <button
                          type="button"
                          disabled={isSubject && assignedNotPicked}
                          onClick={() => onSavePick(sample, isSubject ? null : face.index)}
                          aria-label={
                            isSubject
                              ? w.subjectFaceAria(face.index, assignedNotPicked)
                              : w.pickFaceAria(face.index, sample.filename)
                          }
                          aria-pressed={isSubject}
                          className={classNames(
                            'block shrink-0 rounded p-0 transition',
                            isSubject ? 'ring-2 ring-blue-500' : twin ? 'ring-2 ring-purple-500' : 'opacity-90 hover:opacity-100',
                            isSubject && assignedNotPicked && 'cursor-default',
                          )}
                          title={`${isSubject ? w.subjectFaceTitle(assignedNotPicked) : 'click to make this the subject face'}\n${scoreBits}`}
                        >
                          <FaceCropThumb src={sampleCropSource(sample)} bbox={face.bbox} size={64} />
                        </button>
                        <div className="min-w-0 flex-1 space-y-0.5">
                          <div className="flex items-center justify-between gap-2">
                            <span className={classNames('text-xs', isSubject ? 'font-semibold text-blue-600 dark:text-blue-400' : 'font-medium text-gray-700 dark:text-gray-200')}>
                              {isSubject ? 'Subject' : `Face ${face.index + 1}`}
                            </span>
                            {!isSubject && (
                              <button
                                type="button"
                                className={classNames(
                                  'rounded border px-1.5 py-0.5 text-[10px]',
                                  twin
                                    ? 'border-purple-400/70 bg-purple-500/10 text-purple-700 dark:text-purple-300'
                                    : 'border-gray-300 text-gray-500 hover:bg-gray-100 dark:border-gray-600 dark:text-gray-400 dark:hover:bg-gray-800',
                                )}
                                disabled={subject == null}
                                title={subject == null ? 'set the subject face first' : twin ? 'your own mark — the tool never asserts a twin. Click to remove' : 'mark this face as a duplicated subject yourself'}
                                onClick={() => onToggleTwin(sample, face.index)}
                              >
                                {twin ? '✓ your twin mark' : 'Mark as twin'}
                              </button>
                            )}
                          </div>
                          {isSubject ? (
                            <p className="text-[10px] text-gray-500 dark:text-gray-400">
                              the intended person — its scores represent the sample
                            </p>
                          ) : (
                            (['arcface', 'sface'] as const).map(model => {
                              const entry = levels.find(l => l.model === model);
                              const mean = face.scores?.[model]?.[source]?.mean ?? null;
                              return (
                                <p
                                  key={model}
                                  className={classNames(
                                    'truncate text-[11px] tabular-nums',
                                    entry?.level === 'likely_duplicate'
                                      ? 'text-red-600 dark:text-red-400'
                                      : entry?.level === 'resembles'
                                        ? 'text-amber-700 dark:text-amber-300'
                                        : 'text-gray-500 dark:text-gray-400',
                                  )}
                                  title={
                                    mean != null && entry
                                      ? `mean ${mean.toFixed(3)} vs the ${model === 'arcface' ? 'ArcFace' : 'SFace'} LOO band ${entry.band.toFixed(3)} (${source} refs) — per model, never averaged`
                                      : 'no score for this model/source'
                                  }
                                >
                                  {model === 'arcface' ? 'ArcFace' : 'SFace'}{' '}
                                  {mean != null ? mean.toFixed(3) : '–'} — {entry ? leakLevelLabel(entry.level) : 'below the band'}
                                </p>
                              );
                            })
                          )}
                        </div>
                        {closest && (
                          <div className="shrink-0 text-center" title={`the single nearest reference photo by cosine (${closest.sim.toFixed(3)}) — compare at full resolution`}>
                            <FaceCropThumb src={closest.image.path} bbox={closest.bbox} size={48} />
                            <div className="mt-0.5 text-[9px] text-gray-400 dark:text-gray-500">closest ref {closest.sim.toFixed(2)}</div>
                          </div>
                        )}
                      </div>
                    );
                  })}
                  <div className="flex flex-wrap items-center gap-2 pt-0.5">
                    <button
                      type="button"
                      className={classNames(controlClass, 'shrink-0 whitespace-nowrap')}
                      title="The crops above are for orientation only — judge possible duplicates from the full-resolution image"
                      onClick={() => onOpenSample(sample.path)}
                    >
                      Open full resolution
                    </button>
                    <button
                      type="button"
                      className={classNames(
                        'shrink-0 whitespace-nowrap rounded border px-2 py-1 text-sm',
                        absent
                          ? 'border-sky-400/70 bg-sky-500/10 text-sky-700 dark:text-sky-300'
                          : 'border-gray-300 text-gray-600 hover:bg-gray-100 dark:border-gray-600 dark:text-gray-300 dark:hover:bg-gray-800',
                      )}
                      title={w.absentToggleTitle(absent)}
                      onClick={() => onMarkAbsent(sample, !absent)}
                    >
                      {w.absentToggleLabel(absent)}
                    </button>
                    <span className="text-[10px] text-gray-400 dark:text-gray-500">judge duplicates from the full image, not the crops</span>
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

// Samples you marked "the subject is not in this picture" (no-trigger /
// trigger-adherence prompts), plus the picker for marking more. Verdicts
// reuse the leakage anchoring per model per source: any face at or above
// the LOO band means the subject likely appeared anyway (leaked); in the
// resembles band is borderline; all scored faces below is clean.
export function TriggerAdherence({
  samples,
  picks,
  results,
  source,
  subjectScope,
  subjectLabel,
  onMarkAbsent,
  onOpenSample,
}: {
  samples: IdentitySampleResult[];
  picks: IdentitySelection['sample_picks'] | null | undefined;
  results: { refsets?: Partial<Record<IdentitySource | 'combined', { loo?: Record<string, number | null> } | null>> };
  source: IdentitySource | 'combined';
  // multi-subject: the active subject absent marks are scoped to (null in
  // single-subject jobs) and its display name for wording
  subjectScope?: number | null;
  subjectLabel?: string | null;
  onMarkAbsent: (sample: IdentitySampleResult, absent: boolean) => void;
  onOpenSample: (path: string) => void;
}) {
  const [filter, setFilter] = useState('');
  // raw statuses: absentPickFor wants evaluated/ambiguous (pre-resolution)
  const eligible = useMemo(
    () => samples.filter(s => s.faces.length > 0 && (s.status === 'evaluated' || s.status === 'ambiguous')),
    [samples],
  );
  const marked = useMemo(() => eligible.filter(s => absentPickFor(s, picks, subjectScope)), [eligible, picks, subjectScope]);
  // typed in the 1-based numbering the samples show (Sample 1..N); the set
  // holds raw 0-based prompt_idx values, which is what samples compare against
  const promptFilter = useMemo(() => {
    const ids = new Set<number>();
    for (const match of filter.matchAll(/\d+/g)) {
      const shown = Number(match[0]);
      if (Number.isInteger(shown) && shown >= 1) ids.add(shown - 1);
    }
    return ids;
  }, [filter]);
  const promptFilterLabel = useMemo(
    () => [...promptFilter].sort((a, b) => a - b).map(idx => idx + 1).join(', '),
    [promptFilter],
  );
  const candidates = useMemo(() => {
    if (promptFilter.size === 0) return [];
    return eligible
      .filter(s => s.prompt_idx != null && promptFilter.has(s.prompt_idx) && absentPickFor(s, picks, subjectScope) === null)
      .sort((a, b) => (b.step ?? 0) - (a.step ?? 0) || a.filename.localeCompare(b.filename))
      .slice(0, 40);
  }, [eligible, picks, promptFilter, subjectScope]);

  const w = pickWording(subjectLabel);
  const loo = (model: string) => results?.refsets?.[source]?.loo?.[model] ?? null;
  const verdictChip = (sample: IdentitySampleResult, model: 'arcface' | 'sface') => {
    const verdict = absenceVerdict(sample, model, source, loo(model));
    if (verdict == null) return <span key={model} className="text-gray-400 dark:text-gray-500">{model === 'arcface' ? 'ArcFace' : 'SFace'} –</span>;
    const tone =
      verdict === 'leaked'
        ? 'text-red-600 dark:text-red-400'
        : verdict === 'borderline'
          ? 'text-amber-700 dark:text-amber-300'
          : 'text-emerald-700 dark:text-emerald-300';
    return (
      <span key={model} className={classNames('tabular-nums', tone)} title={`best face vs the ${model === 'arcface' ? 'ArcFace' : 'SFace'} LOO band ${loo(model)?.toFixed(3) ?? '?'} — leaked = a face reached the band despite no trigger`}>
        {model === 'arcface' ? 'ArcFace' : 'SFace'} {verdict}
      </span>
    );
  };
  const summaryFor = (model: 'arcface' | 'sface') => {
    const counts = { leaked: 0, borderline: 0, clean: 0, unscored: 0 };
    for (const sample of marked) {
      const verdict = absenceVerdict(sample, model, source, loo(model));
      if (verdict == null) counts.unscored += 1;
      else counts[verdict] += 1;
    }
    return counts;
  };

  const row = (sample: IdentitySampleResult, isMarked: boolean) => (
    <div key={sample.filename} className="flex items-center gap-2 rounded border border-gray-200 p-1.5 dark:border-gray-700">
      {sample.faces[0] && <FaceCropThumb src={sampleCropSource(sample)} bbox={sample.faces[0].bbox} size={32} />}
      <button
        type="button"
        className="min-w-0 flex-1 truncate text-left text-xs text-gray-700 hover:underline dark:text-gray-200"
        title={`${sample.filename}\nstep ${sample.step?.toLocaleString() ?? '?'} · ${promptLabel(sample.prompt_idx)} · ${sample.faces.length} face(s) — click to open`}
        onClick={() => onOpenSample(sample.path)}
      >
        step {sample.step?.toLocaleString() ?? '?'} · {promptLabel(sample.prompt_idx)} · {sample.faces.length} face{sample.faces.length > 1 ? 's' : ''}
      </button>
      {isMarked && (
        <span className="flex shrink-0 items-center gap-2 text-[10px]">
          {verdictChip(sample, 'arcface')}
          {verdictChip(sample, 'sface')}
        </span>
      )}
      <button
        type="button"
        className={classNames(
          'shrink-0 whitespace-nowrap rounded border px-1.5 py-0.5 text-[10px]',
          isMarked
            ? 'border-sky-400/70 bg-sky-500/10 text-sky-700 dark:text-sky-300'
            : 'border-gray-300 text-gray-500 hover:bg-gray-100 dark:border-gray-600 dark:text-gray-400 dark:hover:bg-gray-800',
        )}
        title={w.triggerMarkTitle(isMarked)}
        onClick={() => onMarkAbsent(sample, !isMarked)}
      >
        {w.triggerMarkLabel(isMarked)}
      </button>
    </div>
  );

  return (
    <details className="space-y-2 rounded border border-gray-300 p-2 dark:border-gray-600">
      <summary className="cursor-pointer select-none text-xs font-semibold" title="Samples where the prompt does not ask for your subject (e.g. no-trigger controls) — a correct render contains no match. Marking one excludes it from likeness summaries and checks whether the subject appeared anyway.">
        Trigger adherence {marked.length > 0 ? `· ${marked.length} marked` : ''}
      </summary>
      <p className="text-[10px] text-gray-500 dark:text-gray-400">
        {w.triggerIntro}
        Mark samples where <span className="font-medium">no one in the picture is {w.triggerSubject}</span> (a prompt without the trigger should render the
        base model&apos;s person, not yours). Marked samples leave the likeness summaries; their faces are then checked against the LOO band —
        <span className="text-red-600 dark:text-red-400"> leaked</span> = a face reached the band anyway,{' '}
        <span className="text-amber-700 dark:text-amber-300">borderline</span> = within 0.1 below it,{' '}
        <span className="text-emerald-700 dark:text-emerald-300">clean</span> = all faces clearly strangers. Per model, never averaged.
      </p>
      {marked.length > 0 ? (
        <div className="space-y-3">
          <div className="space-y-1">
            <div className="flex flex-wrap items-baseline justify-between gap-2 text-[10px] text-gray-500 dark:text-gray-400">
              <span className="font-medium text-gray-600 dark:text-gray-300">Marked samples</span>
              {(['arcface', 'sface'] as const).map(model => {
                const counts = summaryFor(model);
                const scored = counts.leaked + counts.borderline + counts.clean;
                return scored > 0 ? (
                  <span key={model}>
                    {model === 'arcface' ? 'ArcFace' : 'SFace'}: {counts.leaked} leaked · {counts.borderline} borderline · {counts.clean} clean
                    {counts.unscored > 0 ? ` · ${counts.unscored} unscored` : ''}
                  </span>
                ) : null;
              })}
            </div>
            {marked.map(sample => row(sample, true))}
          </div>
        </div>
      ) : (
        <p className="text-[10px] text-gray-400 dark:text-gray-500">nothing marked yet</p>
      )}
      <div className="space-y-1 border-t border-gray-200 pt-1.5 dark:border-gray-700">
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={filter}
            onChange={e => setFilter(e.target.value)}
            placeholder="prompt #s to mark, e.g. 9 10 11"
            className={classNames(controlClass, 'min-w-0 flex-1 text-xs')}
            title="List the prompt numbers (1 = the first prompt, as in the sample grid) whose samples are no-trigger controls; every face-bearing sample of those prompts is listed for marking"
          />
        </div>
        {promptFilter.size > 0 && (
          <div className="space-y-1">
            <p className="text-[10px] text-gray-400 dark:text-gray-500">
              {candidates.length > 0
                ? `unmarked samples of prompt ${promptFilterLabel} (latest first, up to 40)`
                : `no unmarked face-bearing samples for prompt ${promptFilterLabel}`}
            </p>
            {candidates.map(sample => row(sample, false))}
          </div>
        )}
      </div>
    </details>
  );
}
