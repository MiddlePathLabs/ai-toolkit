// Pure logic for the identity-eval feature: result indexing, per-step
// summaries, sorting and the rank-based model-disagreement flag. No React,
// no network -- ui/testing/identity-eval.test.ts covers everything here.
import { parseSampleFilename } from './sampleImages';

export type IdentitySource = 'training' | 'external';
// 'subject_absent' is client-side only (the worker never writes it):
// resolveSamplePicks flips a face-bearing sample to it when you mark the
// subject as not in the picture (trigger-adherence prompts).
export type IdentitySampleStatus = 'evaluated' | 'ambiguous' | 'failed' | 'subject_absent';

export interface IdentityModelScores {
  mean: number | null;
  max: number | null;
}

// scores[model][source]
export type IdentityFaceScores = Record<string, Partial<Record<IdentitySource | 'combined', IdentityModelScores>>>;

export interface IdentityFace {
  index: number;
  bbox: number[];
  // 5-point landmarks (results v2+); absent in older documents -- the Phase
  // 2d pose signal skips samples without them
  kps?: number[][] | null;
  det_score: number;
  scores: IdentityFaceScores;
  // Single nearest reference per model per source (results v3+; absent in
  // older documents -- the Phase 2e inspection view then hides the crop)
  // subjects mode adds ``subject``: which subject that nearest reference is
  closest_ref?: Record<string, Partial<Record<IdentitySource | 'combined', { key: string | null; face_index: number | null; sim: number; subject?: number | null }>>>;
  // multi-subject assignment (v5 raw + per-subject views keep these)
  subject?: number | null;
  subject_status?: string;
  subject_margin?: number | null;
}

export interface IdentityVideoInfo {
  total_frames: number;
  frames_sampled: number;
  counts: { single: number; multi: number; none: number };
  frames: { frame_index: number; face_count: number; scores: IdentityFaceScores | null }[];
  representative_frame: number | null;
  frame0: IdentityFaceScores | null;
  // per model per source: max - min of the per-frame mean score
  frame_spread: Record<string, Partial<Record<IdentitySource | 'combined', number | null>>> | null;
}

// Image to crop faces from: a video sample's representative-frame still
export const sampleCropSource = (sample: IdentitySampleResult): string => sample.still_path || sample.path;

export interface IdentitySampleResult {
  path: string;
  filename: string;
  step: number | null;
  prompt_idx: number | null;
  seed: number | null;
  is_raw: boolean;
  status: IdentitySampleStatus;
  face_count: number;
  error: string | null;
  primary: IdentityFaceScores | null;
  faces: IdentityFace[];
  warnings: string[];
  // video samples (results v4+): faces/bboxes are from the representative
  // frame, whose JPEG still is at still_path; primary is the median over the
  // single-face sampled frames
  media?: 'video';
  still_path?: string | null;
  video?: IdentityVideoInfo;
  // subjects mode: the clip's subject (strict majority of the frames assigned
  // to one subject); absent in legacy documents
  subject?: number | null;
  // Phase 2e pick-resolution markers (client-side copies only; the worker
  // never writes them)
  picked_subject?: boolean;
  subject_face_index?: number;
  // set on the resolved copy when you marked the subject as absent
  subject_absent?: boolean;
}

export interface IdentityRefset {
  n: number;
  hash: string;
  skipped?: Record<string, number>;
  loo: Record<string, number | null>;
}

export interface IdentityResults {
  version: number;
  job: string;
  completed: boolean;
  created_at: string;
  updated_at: string;
  sources: IdentitySource[];
  device?: { requested?: string; resolved?: string; gpu?: number; warnings?: string[] };
  models?: Record<string, { active?: boolean; available?: boolean; reason?: string | null }>;
  refsets: Partial<Record<IdentitySource | 'combined', IdentityRefset | null>>;
  samples: IdentitySampleResult[];
  warnings?: string[];
  // subjects mode (v5 raw) or a per-subject view (subject_view set)
  subjects_mode?: boolean;
  subjects?: IdentitySubjectInfo[];
  subject_view?: number;
}

// -------------------------------------------------- multi-subject (v5) mirror
//
// Raw v5 shapes, read only by subjectView below -- every other consumer uses
// the legacy v4 shape, which is what subjectView produces. Mirrors
// toolkit/identity_eval/subjects.py: subject_view; keep the two in lockstep
// (ui/testing/identity-subjects.test.ts pins the behavior).

// scores[model][source][subject_id]
export type IdentityFaceScoresV5 = Record<string, Partial<Record<IdentitySource | 'combined', Record<string, IdentityModelScores>>>>;

export interface IdentityFaceV5 extends Omit<IdentityFace, 'scores'> {
  scores: IdentityFaceScoresV5;
  subject?: number | null;
  subject_status?: string;
  subject_margin?: number | null;
}

export interface IdentitySampleResultV5 extends Omit<IdentitySampleResult, 'faces' | 'primary'> {
  faces: IdentityFaceV5[];
  primary?: unknown;
  picked_subject?: boolean;
  subject_face_index?: number;
}

export interface IdentityResultsV5 extends Omit<IdentityResults, 'samples' | 'refsets'> {
  samples: IdentitySampleResultV5[];
  refsets: Record<string, { subjects?: (IdentityRefset & { id: number })[] } | null>;
}

// Per-subject view of a v5 results document: the v4-shaped document for one
// subject, so every existing consumer (summaries, sorting, overlays, report
// helpers) works unchanged. Assignment acts as the default pick; a user pick
// scoped to the subject (or unscoped on a face assigned to it) wins and is
// left for resolveSamplePicks to apply. Samples with no face of the subject
// and no pick drop out; failed/no-face samples pass through.
export function subjectView(
  results: IdentityResultsV5,
  subjectId: number,
  picks?: Record<string, IdentitySamplePick> | null,
): IdentityResults {
  const pickMap = picks ?? {};
  const samples: IdentitySampleResult[] = [];
  for (const sample of results.samples ?? []) {
    const faces = sample.faces ?? [];
    if (faces.length === 0) {
      samples.push(sample as unknown as IdentitySampleResult);
      continue;
    }
    const pick = pickMap[sample.filename];
    let hasUserPick = false;
    if (pick && !pick.subject_absent) {
      const index = pick.face_index;
      const scope = pick.subject ?? null;
      if (Number.isInteger(index) && (index as number) >= 0 && (index as number) < faces.length) {
        const face = faces[index as number];
        if (scope === subjectId || (scope === null && (face.subject ?? null) === subjectId)) {
          hasUserPick = true;
        }
      }
    }
    const viewFaces: IdentityFace[] = faces.map(face => ({
      ...face,
      scores: Object.fromEntries(
        Object.entries(face.scores ?? {}).map(([model, perSource]) => [
          model,
          Object.fromEntries(
            Object.entries(perSource ?? {}).map(([source, perSubject]) => [
              source,
              (perSubject?.[String(subjectId)] as IdentityModelScores | undefined) ?? { mean: null, max: null },
            ]),
          ),
        ]),
      ) as IdentityFaceScores,
    }));
    const assigned = faces
      .map((face, i) => ({ face, i }))
      .filter(({ face }) => (face.subject ?? null) === subjectId && (face.subject_status === 'assigned' || face.subject_status === 'collision'))
      .map(({ i }) => i);
    const out = { ...sample, faces: viewFaces } as unknown as IdentitySampleResult;
    if (sample.media === 'video') {
      // the runner already resolved the clip (majority subject, median
      // primary, frame spread); a video belongs to this view only when the
      // clip's subject is this one (or the user picked it), and only its
      // per-frame scores are per subject here
      const sampleSubject = sample.subject ?? null;
      if (sampleSubject !== subjectId && !hasUserPick) continue;
      if (sample.video) {
        const frameScores = (frame: { scores?: unknown } | null | undefined) =>
          Object.fromEntries(
            Object.entries((frame?.scores ?? {}) as Record<string, Record<string, Record<string, IdentityModelScores>>>).map(
              ([model, perSource]) => [
                model,
                Object.fromEntries(
                  Object.entries(perSource ?? {}).map(([source, perSubject]) => [
                    source,
                    perSubject?.[String(subjectId)] ?? { mean: null, max: null },
                  ]),
                ),
              ],
            ),
          ) as IdentityFaceScores;
        out.video = {
          ...sample.video,
          frames: (sample.video.frames ?? []).map(frame => ({ ...frame, scores: frameScores(frame) })),
          frame0: sample.video.frame0 ? frameScores({ scores: sample.video.frame0 }) : null,
        };
      }
      if (!hasUserPick && faces.length > 1 && assigned.length === 1) {
        out.picked_subject = true;
        out.subject_face_index = assigned[0];
      }
      samples.push(out);
      continue;
    }
    if (hasUserPick) {
      samples.push(out);
      continue;
    }
    if (assigned.length === 1) {
      out.status = 'evaluated';
      out.primary = viewFaces[assigned[0]].scores;
      if (faces.length > 1) {
        out.picked_subject = true;
        out.subject_face_index = assigned[0];
      }
      samples.push(out);
      continue;
    }
    if (assigned.length >= 2) {
      out.status = 'ambiguous';
      out.primary = null;
      samples.push(out);
      continue;
    }
    // no face of this subject and no pick: not part of this view
  }
  const refsets: IdentityResults['refsets'] = {};
  for (const [source, entry] of Object.entries(results.refsets ?? {})) {
    const match = entry?.subjects?.find(s => s.id === subjectId);
    refsets[source as IdentitySource | 'combined'] = match
      ? { n: match.n, hash: match.hash, skipped: match.skipped, loo: match.loo }
      : null;
  }
  return {
    ...results,
    version: 4,
    subjects_mode: false,
    subject_view: subjectId,
    samples,
    refsets,
  } as IdentityResults;
}

// Multi-subject: the effective assignment of one proposal face after applying
// the selection's face_subjects overrides -- the same merge the worker applies
// at refset-build time (runner._subject_assignment_lookup), so edits made after
// the last discovery still win without a re-run. `excluded` reads the
// image-level exclusion so the panel can hide faces excluded since the
// proposal was written (the proposal only regenerates on discovery).
export function effectiveFaceSubject(
  face: { key: string; face_index: number; subject: number | null; source?: string },
  selection: IdentitySelection | null,
): { subject: number | null; overridden: boolean; excluded: boolean } {
  const section = face.source === 'external' ? selection?.external_refs : selection?.training_refs;
  const entry = section?.[face.key];
  const override = entry?.face_subjects?.[String(face.face_index)];
  return {
    subject: override ?? face.subject,
    overridden: override != null,
    excluded: entry?.excluded === true,
  };
}

// Multi-subject: confirmed subjects whose results predate the confirmation.
// The status route serves a per-subject view (subject_view set) once a v5 run
// exists; pooled v4 results carry neither subjects_mode nor subject_view, so
// the panel can tell stale results apart and ask for a re-run instead of
// showing pooled numbers next to a subject selector.
export function subjectsResultsStale(subjectsConfirmed: boolean, results: IdentityResults | null | undefined): boolean {
  if (!subjectsConfirmed || !results) return false;
  return results.subject_view == null && results.subjects_mode !== true;
}

export interface IdentityRefImage {
  path: string;
  name: string;
  sha: string;
  status: 'ok' | 'needs_review' | 'no_face' | 'error';
  error: string | null;
  faces: { index: number; bbox: number[]; kps: number[][]; det_score: number }[];
}

export interface IdentityRefs {
  version: number;
  job: string;
  generated_at: string;
  models: Record<string, unknown>;
  training: { datasets?: unknown[]; images: IdentityRefImage[]; warnings?: string[] };
  external: { images: IdentityRefImage[] };
  warnings?: string[];
}

export interface IdentitySamplePick {
  face_index?: number | null;
  twin_confirmed?: number[];
  // Confirmed "the subject is not in this picture" (no-trigger /
  // trigger-adherence prompts). Mutually exclusive with a face pick: the
  // sanitizers drop face_index/twin_confirmed when this is true.
  subject_absent?: boolean;
  // Multi-subject scope: which subject this pick/absent mark addresses.
  // Absent means unscoped (legacy single-subject semantics).
  subject?: number | null;
}

export interface IdentitySubjectInfo {
  id: number;
  name?: string | null;
  anchor_count?: number;
  partial?: boolean;
}

export interface IdentitySelection {
  version: number;
  training_refs: Record<string, { excluded?: boolean; face_index?: number | null; face_subjects?: Record<string, number> }>;
  external_refs: Record<string, { excluded?: boolean; face_index?: number | null; face_subjects?: Record<string, number> }>;
  // Phase 2e: keyed by generated-sample filename
  sample_picks?: Record<string, IdentitySamplePick>;
  // Multi-subject mode: confirmed proposal + names (optional, additive)
  subjects?: { confirmed?: boolean; subjects?: { id: number; name?: string | null }[] } | null;
}

export type IdentitySortMode = 'off' | 'arcface' | 'sface';

// ------------------------------------------------------------------- indexing

export function identityFilenameKey(path: string): string {
  const parts = path.replace(/\\/g, '/').split('/');
  return parts[parts.length - 1] ?? path;
}

export function buildIdentityIndex(results: { samples?: IdentitySampleResult[] } | null): Map<string, IdentitySampleResult> {
  const index = new Map<string, IdentitySampleResult>();
  if (!results?.samples) return index;
  for (const sample of results.samples) {
    index.set(sample.filename || identityFilenameKey(sample.path), sample);
  }
  return index;
}

export interface IdentityOverlayInfo {
  status: IdentitySampleStatus;
  label: string;
  tooltip: string;
  arcfaceMean: number | null;
  sfaceMean: number | null;
}

// Video samples: how the score was formed and how much it moves in-clip
export function videoTooltip(sample: IdentitySampleResult, source: IdentitySource | 'combined'): string {
  const video = sample.video;
  if (sample.media !== 'video' || !video) return '';
  const bits = [
    `Video: median over ${video.counts.single} of ${video.frames_sampled} sampled frames (of ${video.total_frames}) with one face; faces shown from frame ${video.representative_frame ?? '—'}.`,
  ];
  const spread = (['arcface', 'sface'] as const)
    .map(model => {
      const value = video.frame_spread?.[model]?.[source];
      return value == null ? null : `${model === 'arcface' ? 'A' : 'S'} ±${value.toFixed(3)}`;
    })
    .filter(Boolean);
  if (spread.length) bits.push(`In-clip spread (max−min): ${spread.join(' · ')}.`);
  return bits.join(' ');
}

export function overlayInfo(
  sample: IdentitySampleResult | undefined,
  source: IdentitySource | 'combined',
): IdentityOverlayInfo | null {
  if (!sample) return null;
  const arcfaceMean = sample.primary?.arcface?.[source]?.mean ?? null;
  const sfaceMean = sample.primary?.sface?.[source]?.mean ?? null;
  const parts: string[] = [];
  if (arcfaceMean !== null) parts.push(`A ${arcfaceMean.toFixed(3)}`);
  if (sfaceMean !== null) parts.push(`S ${sfaceMean.toFixed(3)}`);
  const label = parts.join(' · ');
  const tooltipBits = [
    'A = ArcFace, S = SFace — face-recognition similarity to the reference faces; 1.0 = identical. The two models use different scales and are never compared to each other.',
    sample.warnings?.length ? sample.warnings.join(' ') : '',
    videoTooltip(sample, source),
  ].filter(Boolean);
  return {
    status: sample.status,
    label: label || (sample.status === 'ambiguous' ? 'ambiguous' : sample.status === 'failed' ? 'failed' : sample.status === 'subject_absent' ? 'no subject' : 'pending'),
    tooltip: tooltipBits.join(' '),
    arcfaceMean,
    sfaceMean,
  };
}

// ------------------------------------------------------------------ summaries

function median(values: number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export interface IdentityStepSummary {
  step: number;
  evaluated: number;
  failed: number;
  ambiguous: number;
  // samples you marked "subject not in the picture" (client-side resolution)
  absent: number;
  medianArcface: number | null;
  medianSface: number | null;
  // Model the highest/lowest lists are ranked by: ArcFace when it scored
  // anything for this source, else SFace (SFace-only mode), else null.
  rankModel: 'arcface' | 'sface' | null;
  lowest: IdentitySampleResult[];
  highest: IdentitySampleResult[];
}

export function groupSummariesByStep(
  samples: IdentitySampleResult[],
  source: IdentitySource | 'combined',
  lowestCount = 3,
): IdentityStepSummary[] {
  const score = (s: IdentitySampleResult, model: string) => s.primary?.[model]?.[source]?.mean ?? null;
  const model = samples.some(s => score(s, 'arcface') !== null)
    ? 'arcface'
    : samples.some(s => score(s, 'sface') !== null)
      ? 'sface'
      : null;
  const byStep = new Map<number, IdentitySampleResult[]>();
  for (const sample of samples) {
    if (sample.step === null || sample.step === undefined) continue;
    const bucket = byStep.get(sample.step) ?? [];
    bucket.push(sample);
    byStep.set(sample.step, bucket);
  }
  return [...byStep.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([step, bucket]) => {
      const evaluated = bucket.filter(s => s.status === 'evaluated');
      const arcfaceScores = evaluated.map(s => score(s, 'arcface')).filter((v): v is number => v !== null);
      const sfaceScores = evaluated.map(s => score(s, 'sface')).filter((v): v is number => v !== null);
      // Only samples the ranking model actually scored compete for the
      // highest/lowest slots -- a missing score must never surface as 0.000.
      let lowest: IdentitySampleResult[] = [];
      let highest: IdentitySampleResult[] = [];
      if (model !== null) {
        const ranked = evaluated.filter(s => score(s, model) !== null);
        const byModel = (a: IdentitySampleResult, b: IdentitySampleResult) =>
          (score(a, model) as number) - (score(b, model) as number);
        lowest = [...ranked].sort(byModel).slice(0, lowestCount);
        highest = [...ranked].sort((a, b) => byModel(b, a)).slice(0, lowestCount);
      }
      return {
        step,
        evaluated: evaluated.length,
        failed: bucket.filter(s => s.status === 'failed').length,
        ambiguous: bucket.filter(s => s.status === 'ambiguous').length,
        absent: bucket.filter(s => s.status === 'subject_absent').length,
        medianArcface: median(arcfaceScores),
        medianSface: median(sfaceScores),
        rankModel: model,
        lowest,
        highest,
      };
    });
}

// --------------------------------------------------------------- rank disagreement

// A sample is flagged when its rank under ArcFace vs SFace differs by more
// than a third of the evaluated set. Rank-based, so no cross-model cosine
// threshold is implied.
export function rankDisagreements(
  samples: IdentitySampleResult[],
  source: IdentitySource | 'combined',
): Map<string, boolean> {
  const evaluated = samples.filter(
    s => s.status === 'evaluated' &&
      typeof s.primary?.arcface?.[source]?.mean === 'number' &&
      typeof s.primary?.sface?.[source]?.mean === 'number',
  );
  const flags = new Map<string, boolean>();
  const n = evaluated.length;
  if (n < 3) {
    for (const s of evaluated) flags.set(s.filename, false);
    return flags;
  }
  const rankOf = (model: string) => {
    const sorted = [...evaluated].sort(
      (a, b) => (b.primary![model]![source]!.mean as number) - (a.primary![model]![source]!.mean as number),
    );
    const ranks = new Map<string, number>();
    sorted.forEach((s, i) => ranks.set(s.filename, i));
    return ranks;
  };
  const rankA = rankOf('arcface');
  const rankS = rankOf('sface');
  const threshold = n / 3;
  for (const s of evaluated) {
    flags.set(s.filename, Math.abs((rankA.get(s.filename) ?? 0) - (rankS.get(s.filename) ?? 0)) > threshold);
  }
  return flags;
}

// ---------------------------------------------------------------------- sorting

export function sampleScore(sample: IdentitySampleResult | undefined, model: 'arcface' | 'sface', source: IdentitySource | 'combined'): number | null {
  if (!sample || sample.status !== 'evaluated') return null;
  return sample.primary?.[model]?.[source]?.mean ?? null;
}

export function sortPathsByScore(
  paths: string[],
  index: Map<string, IdentitySampleResult>,
  model: 'arcface' | 'sface',
  source: IdentitySource | 'combined',
  direction: 'best-first' | 'worst-first' = 'worst-first',
): string[] {
  const decorated = paths.map(path => ({ path, score: sampleScore(index.get(identityFilenameKey(path)), model, source) }));
  decorated.sort((a, b) => {
    if (a.score === null && b.score === null) return a.path.localeCompare(b.path);
    if (a.score === null) return 1; // unscored last
    if (b.score === null) return -1;
    return direction === 'worst-first' ? a.score - b.score : b.score - a.score;
  });
  return decorated.map(d => d.path);
}

// ------------------------------------------------------------------- selection

export function mergeSelection(
  current: IdentitySelection,
  update: {
    trainingRefs?: IdentitySelection['training_refs'];
    externalRefs?: IdentitySelection['external_refs'];
    samplePicks?: IdentitySelection['sample_picks'];
  },
): IdentitySelection {
  return {
    version: 1,
    training_refs: { ...current.training_refs, ...sanitizeEntries(update.trainingRefs) },
    external_refs: { ...current.external_refs, ...sanitizeEntries(update.externalRefs) },
    sample_picks: { ...(current.sample_picks ?? {}), ...sanitizeSamplePicks(update.samplePicks) },
  };
}

// Mirrors the refs route's samplePicks sanitizer so optimistic UI state
// matches what the server persists (bare-filename keys only).
export function sanitizeSamplePicks(entries: IdentitySelection['sample_picks'] | undefined): IdentitySelection['sample_picks'] {
  const out: NonNullable<IdentitySelection['sample_picks']> = {};
  for (const [key, value] of Object.entries(entries ?? {})) {
    if (!/^[^\\/:*?"<>|]{1,200}$/.test(key)) continue;
    if (!value || typeof value !== 'object') continue;
    const clean: IdentitySamplePick = {};
    // multi-subject scope: which subject this pick/absent mark addresses
    // (mirrors the refs route sanitizer, which keeps the scope on absent
    // marks too -- it is set before the absent branch below)
    if (value.subject === null || (Number.isInteger(value.subject) && (value.subject as number) >= 0 && (value.subject as number) <= 64)) {
      clean.subject = value.subject as number | null;
    }
    if (value.subject_absent === true) {
      // an absent mark cannot coexist with a subject face or twin marks
      clean.subject_absent = true;
      out[key] = clean;
      continue;
    }
    if (value.face_index === null || (Number.isInteger(value.face_index) && (value.face_index as number) >= 0 && (value.face_index as number) <= 32)) {
      clean.face_index = value.face_index;
    }
    if (Array.isArray(value.twin_confirmed)) {
      const marks = [...new Set(value.twin_confirmed.filter((n): n is number => Number.isInteger(n) && n >= 0 && n <= 32))].sort((a, b) => a - b);
      if (marks.length > 0) clean.twin_confirmed = marks;
    }
    if (Object.keys(clean).length > 0) out[key] = clean;
  }
  return out;
}

function sanitizeEntries(entries: IdentitySelection['training_refs'] | undefined): IdentitySelection['training_refs'] {
  const out: IdentitySelection['training_refs'] = {};
  for (const [key, value] of Object.entries(entries ?? {})) {
    if (!value || typeof value !== 'object') continue;
    const clean: { excluded?: boolean; face_index?: number | null } = {};
    if (typeof value.excluded === 'boolean') clean.excluded = value.excluded;
    if (value.face_index === null || (Number.isInteger(value.face_index) && (value.face_index as number) >= 0 && (value.face_index as number) <= 32)) {
      clean.face_index = value.face_index;
    }
    if (Object.keys(clean).length > 0) out[key] = clean;
  }
  return out;
}

export function selectionForImage(
  selection: IdentitySelection | null,
  image: { path: string; name: string },
  source: IdentitySource,
): { excluded?: boolean; face_index?: number | null } {
  if (!selection) return {};
  const map = source === 'external' ? selection.external_refs : selection.training_refs;
  const key = source === 'external' ? image.name : normalizeRefPath(image.path);
  return map[key] ?? {};
}

// Training-ref keys are the canonical selection-key contract shared with the
// worker's canonical_ref_key (normcase + normpath + forward slashes): the
// panel writes, this reader and the Python lookup all use this exact form.
export function normalizeRefPath(path: string): string {
  const forward = path.replace(/\\/g, '/').toLowerCase();
  // collapse duplicate slashes; strip trailing slash (posix normpath behaviour)
  const collapsed = forward.replace(/\/+/g, '/');
  return collapsed.length > 1 && collapsed.endsWith('/') ? collapsed.slice(0, -1) : collapsed;
}

// Parse step/prompt for identity bookkeeping (worker already stores them;
// this is the client fallback for results produced before a field existed).
export function identityStepPrompt(path: string): { step: number | null; promptIdx: number | null } {
  const parsed = parseSampleFilename(path);
  return { step: parsed?.trainingStep ?? null, promptIdx: parsed?.sampleIndex ?? null };
}

// Prompt numbers are 0-based everywhere in the data (the filename's `_NN`
// field, `prompt_idx`, the keys of prompt_texts / categories) but user-facing
// numbering is 1-based, matching the preview grid's "Sample 1..N" headers and
// the sample viewer's "Sample #". Display goes through here; comparisons and
// lookups keep using the raw index.
export function promptNumber(promptIdx: number | null | undefined): number | null {
  return promptIdx == null || !Number.isInteger(promptIdx) ? null : promptIdx + 1;
}

// `prompt 4` / `prompt ?` for tooltips and row labels.
export function promptLabel(promptIdx: number | null | undefined): string {
  return `prompt ${promptNumber(promptIdx) ?? '?'}`;
}

// What the panel should tell you to do next. A first run asks for references,
// then a run, then the two decisions only you can make (subject picks and
// no-trigger marks), and finally points at the numbers. Pure so the panel
// stays declarative and the order is test-pinned.
export type IdentityNextAction = 'refs' | 'run' | 'picks' | 'absent' | 'report' | 'subjects' | null;

export interface IdentityNextStep {
  text: string;
  action: IdentityNextAction;
}

export function nextStepHint(state: {
  running: boolean;
  refsLoading: boolean;
  hasRefs: boolean;
  trainingRefs: number;
  scoredSamples: number;
  unpickedMulti: number;
  absentMarks: number;
  hasReport: boolean;
  // multi-subject: a proposal with 2+ subjects awaiting confirmation, and
  // confirmed subjects whose results predate the confirmation (pooled v4)
  subjectsProposalPending?: boolean;
  subjectsStale?: boolean;
}): IdentityNextStep {
  if (state.running) return { text: 'Scoring samples — you can keep working.', action: null };
  if (state.refsLoading && !state.hasRefs) return { text: 'Discovering reference photos…', action: null };
  if (state.trainingRefs === 0) return { text: 'Add reference photos of your subject to start.', action: 'refs' };
  if (state.subjectsProposalPending) {
    return {
      text: 'Review the proposed subjects below and confirm the partition to enable per-subject scoring.',
      action: 'subjects',
    };
  }
  if (state.scoredSamples === 0) return { text: 'Run the evaluation to score the samples.', action: 'run' };
  if (state.subjectsStale) {
    return { text: 'Subjects are confirmed — re-run the evaluation to score per subject.', action: 'run' };
  }
  if (state.unpickedMulti > 0) {
    return {
      text: `${state.unpickedMulti} multi-person sample${state.unpickedMulti === 1 ? '' : 's'} still need${state.unpickedMulti === 1 ? 's' : ''} a subject pick.`,
      action: 'picks',
    };
  }
  if (state.absentMarks === 0) return { text: 'Mark the prompts that should render a stranger as “no one is the subject”.', action: 'absent' };
  if (!state.hasReport) return { text: 'Recompute the checkpoint report to compare steps.', action: 'report' };
  return { text: 'Read the retention graph, then check the warnings.', action: null };
}

// ------------------------------------------------- multi-person leakage (2e)

export type FaceLeakLevel = 'resembles' | 'likely_duplicate';

// Mirror of toolkit.identity_eval.leakage.RESEMBLES_MARGIN. Applied to each
// model's OWN LOO band (never a shared scale); provisional pending 2a/11.7.
// identity-eval.test.ts pins this value against the Python constant.
export const LEAKAGE_RESEMBLES_MARGIN = 0.10;

// Mirror of leakage.classify_level: >= loo -> likely duplicate, within
// LEAKAGE_RESEMBLES_MARGIN below -> resembles (informational), else null.
// Per model per source -- callers pass that model's own loo and mean.
export function classifyFaceLevel(mean: number | null | undefined, loo: number | null | undefined): FaceLeakLevel | null {
  if (mean == null || loo == null || !Number.isFinite(mean) || !Number.isFinite(loo)) return null;
  if (mean >= loo) return 'likely_duplicate';
  if (mean >= loo - LEAKAGE_RESEMBLES_MARGIN) return 'resembles';
  return null;
}

// The subject-face pick of a sample, when it resolves a subject: only
// ambiguous (multi-face) samples honour a pick, and the index must point
// at a real face. Returns null for everything else (mirrors valid_pick).
// With subjectId (subjects mode), a pick scoped to a different subject never
// applies, and neither does an unscoped pick whose face is assigned to a
// different subject.
export function samplePickFor(
  sample: IdentitySampleResult,
  picks: Record<string, IdentitySamplePick> | null | undefined,
  subjectId?: number | null,
): IdentitySamplePick | null {
  if (sample.status !== 'ambiguous' || !picks) return null;
  const pick = picks[sample.filename];
  if (!pick) return null;
  const index = pick.face_index;
  if (!Number.isInteger(index) || (index as number) < 0 || (index as number) >= sample.faces.length) return null;
  if (subjectId != null) {
    const scope = pick.subject ?? null;
    if (scope !== null && scope !== subjectId) return null;
    if (scope === null) {
      const faceSubject = sample.faces[index as number].subject ?? null;
      if (faceSubject !== null && faceSubject !== subjectId) return null;
    }
  }
  return pick;
}

// The pick of a sample you marked "subject not in this picture": applies to
// any face-bearing sample (single- or multi-face), never to failed ones.
// Returns null for everything else (mirrors Python absent_pick). With
// subjectId, a mark scoped to a different subject does not apply; an
// unscoped mark applies to every subject view.
export function absentPickFor(
  sample: IdentitySampleResult,
  picks: Record<string, IdentitySamplePick> | null | undefined,
  subjectId?: number | null,
): IdentitySamplePick | null {
  if (!picks || sample.faces.length === 0) return null;
  if (sample.status !== 'evaluated' && sample.status !== 'ambiguous') return null;
  const pick = picks[sample.filename];
  if (pick?.subject_absent !== true) return null;
  if (subjectId != null) {
    const scope = pick.subject ?? null;
    if (scope !== null && scope !== subjectId) return null;
  }
  return pick;
}

// Apply subject-face picks and subject-absent marks: a picked ambiguous
// sample becomes evaluated with primary = the picked face's already-persisted
// scores (Phase 1 scored every face; no re-run needed); an absent-marked
// sample becomes 'subject_absent' with no primary, so it leaves the likeness
// summaries and ranks entirely. Pure/immutable -- mirrors the Python
// resolve_picks used by the checkpoint report so both sides agree.
// subjectId scopes which picks apply (subjects mode).
export function resolveSamplePicks(
  samples: IdentitySampleResult[],
  picks: Record<string, IdentitySamplePick> | null | undefined,
  subjectId?: number | null,
): IdentitySampleResult[] {
  return samples.map(sample => {
    if (absentPickFor(sample, picks, subjectId)) {
      return { ...sample, status: 'subject_absent', primary: null, picked_subject: undefined, subject_face_index: undefined, subject_absent: true };
    }
    const pick = samplePickFor(sample, picks, subjectId);
    if (!pick) return sample;
    const index = pick.face_index as number;
    return {
      ...sample,
      status: 'evaluated',
      primary: sample.faces[index].scores ?? null,
      picked_subject: true,
      subject_face_index: index,
    };
  });
}

export function twinMarked(pick: IdentitySamplePick | null, faceIndex: number): boolean {
  return Array.isArray(pick?.twin_confirmed) && (pick?.twin_confirmed as number[]).includes(faceIndex);
}

// -------------------------------------------------- trigger adherence (2f)
//
// For a sample you marked "subject absent": does any face in it reach the
// same-person band anyway? That would mean the subject leaked in despite the
// prompt not asking for them. Same LOO anchoring and margin as leakage --
// per model per source, never averaged.

export type AbsenceVerdict = 'leaked' | 'borderline' | 'clean';

// Worst level across the sample's faces for one model/source: any face at or
// above the LOO band -> leaked (the subject likely appeared anyway); any face
// in the resembles band -> borderline; all faces scored below -> clean.
// null when the model scored no face for this source (no verdict, not pass).
export function absenceVerdict(
  sample: IdentitySampleResult,
  model: string,
  source: IdentitySource | 'combined',
  loo: number | null,
): AbsenceVerdict | null {
  if (loo == null) return null;
  let sawScore = false;
  let worst: AbsenceVerdict | null = null;
  for (const face of sample.faces) {
    const mean = face.scores?.[model]?.[source]?.mean ?? null;
    if (mean == null) continue;
    sawScore = true;
    const level = classifyFaceLevel(mean, loo);
    if (level === 'likely_duplicate') return 'leaked';
    if (level === 'resembles') worst = 'borderline';
  }
  return sawScore ? (worst ?? 'clean') : null;
}
