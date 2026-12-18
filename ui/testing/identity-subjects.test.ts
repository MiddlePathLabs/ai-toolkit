// Multi-subject mirror tests: subjectView (mirrors Python subject_view) and
// the scoped pick helpers. Run: node_modules/.bin/sucrase-node testing/identity-subjects.test.ts
import assert from 'node:assert/strict';
import test from 'node:test';
import {
  absentMarkCount,
  absentMarkEntry,
  facePickEntry,
  absentPickFor,
  effectiveFaceSubject,
  mergeRefEntry,
  mergeSelection,
  nextStepHint,
  resolveSamplePicks,
  samplePickFor,
  sanitizeSamplePicks,
  subjectDisplayName,
  subjectFaceOf,
  subjectName,
  subjectView,
  subjectsResultsStale,
  twinPickFor,
  twinToggleEntry,
  type IdentityResults,
  type IdentityResultsV5,
  type IdentityRefEntry,
  type IdentitySamplePick,
  type IdentitySampleResult,
  type IdentitySampleResultV5,
  type IdentitySelection,
} from '../src/utils/identityEval';

const face = (index: number, subject: number | null, scores: Record<string, number>, status = 'assigned') => ({
  index,
  bbox: [0, 0, 1, 1],
  det_score: 0.9,
  subject,
  subject_status: status,
  scores: {
    arcface: {
      training: Object.fromEntries(Object.entries(scores).map(([sid, mean]) => [sid, { mean, max: mean }])),
    },
  },
});

const sample = (filename: string, faces: ReturnType<typeof face>[], status = 'ambiguous'): IdentitySampleResultV5 =>
  ({
    path: `/out/samples/${filename}`,
    filename,
    step: 1000,
    prompt_idx: 0,
    seed: 1,
    is_raw: false,
    status,
    face_count: faces.length,
    error: null,
    primary: null,
    faces,
    warnings: [],
  }) as IdentitySampleResultV5;

const corpus = (): IdentityResultsV5 =>
  ({
    version: 5,
    job: 'job',
    completed: true,
    created_at: '',
    updated_at: '',
    sources: ['training'],
    subjects_mode: true,
    subjects: [
      { id: 0, name: 'A' },
      { id: 1, name: 'B' },
    ],
    refsets: {
      training: {
        subjects: [
          { id: 0, n: 10, hash: 'h0', loo: { arcface: 0.6 } },
          { id: 1, n: 9, hash: 'h1', loo: { arcface: 0.65 } },
        ],
      },
      combined: null,
    },
    samples: [
      sample('solo_a.jpg', [face(0, 0, { 0: 0.7, 1: 0.1 })], 'evaluated'),
      sample('solo_b.jpg', [face(0, 1, { 0: 0.1, 1: 0.75 })], 'evaluated'),
      sample('both.jpg', [face(0, 0, { 0: 0.72, 1: 0.12 }), face(1, 1, { 0: 0.15, 1: 0.7 })]),
      sample('collision.jpg', [face(0, 0, { 0: 0.7, 1: 0.1 }), face(1, 0, { 0: 0.68, 1: 0.1 }, 'collision')]),
      sample('unassigned.jpg', [face(0, null, { 0: 0.2, 1: 0.2 }, 'review')]),
      sample('no_face.jpg', [], 'failed'),
    ],
  }) as unknown as IdentityResultsV5;

test('subjectView transforms and filters per subject', () => {
  const view = subjectView(corpus(), 0);
  assert.equal(view.version, 4);
  assert.equal(view.subjects_mode, false);
  assert.equal(view.subject_view, 0);
  const byName = new Map(view.samples.map(s => [s.filename, s]));
  // solo A stays evaluated with legacy-shaped primary
  const soloA = byName.get('solo_a.jpg');
  assert.equal(soloA?.status, 'evaluated');
  assert.deepEqual(soloA?.primary?.arcface?.training, { mean: 0.7, max: 0.7 });
  assert.equal(soloA?.picked_subject, undefined, 'single-face samples keep legacy auto-subject semantics');
  // solo B drops out of subject 0's view
  assert.equal(byName.has('solo_b.jpg'), false);
  // A+B auto-resolves via assignment (default pick) with markers
  const both = byName.get('both.jpg');
  assert.equal(both?.status, 'evaluated');
  assert.equal(both?.picked_subject, true);
  assert.equal(both?.subject_face_index, 0);
  assert.deepEqual(both?.primary?.arcface?.training, { mean: 0.72, max: 0.72 });
  // the other subject's face keeps its cross-subject scores
  assert.deepEqual(both?.faces[1].scores?.arcface?.training, { mean: 0.15, max: 0.15 });
  // collision stays ambiguous; unassigned drops; no-face passes through
  assert.equal(byName.get('collision.jpg')?.status, 'ambiguous');
  assert.equal(byName.has('unassigned.jpg'), false);
  assert.equal(byName.get('no_face.jpg')?.status, 'failed');
  // refsets shrink to the subject's legacy entry
  assert.deepEqual(view.refsets.training, { n: 10, hash: 'h0', skipped: undefined, loo: { arcface: 0.6 } });
  assert.equal(view.refsets.combined, null);
});

test('subjectView user pick overrides the assignment', () => {
  const picks: Record<string, IdentitySamplePick> = { 'both.jpg': { face_index: 1, subject: 0 } };
  const view = subjectView(corpus(), 0, picks);
  const both = view.samples.find(s => s.filename === 'both.jpg');
  assert.equal(both?.status, 'ambiguous', 'left for resolveSamplePicks to apply');
  const resolved = resolveSamplePicks(view.samples, picks, 0);
  const picked = resolved.find(s => s.filename === 'both.jpg');
  assert.equal(picked?.status, 'evaluated');
  assert.equal(picked?.subject_face_index, 1);
  assert.deepEqual(picked?.primary?.arcface?.training, { mean: 0.15, max: 0.15 });
});

test('scoped picks do not leak across subjects', () => {
  const picks: Record<string, IdentitySamplePick> = { 'both.jpg': { face_index: 0, subject: 1 } };
  const view0 = subjectView(corpus(), 0, picks);
  const both0 = view0.samples.find(s => s.filename === 'both.jpg');
  assert.equal(both0?.status, 'evaluated', 'auto-assignment stands in subject 0 view');
  assert.equal(both0?.subject_face_index, 0);
  const view1 = subjectView(corpus(), 1, picks);
  const both1 = view1.samples.find(s => s.filename === 'both.jpg');
  assert.equal(both1?.status, 'ambiguous', 'pick applies in subject 1 view');
  const resolved1 = resolveSamplePicks(view1.samples, picks, 1);
  assert.equal(resolved1.find(s => s.filename === 'both.jpg')?.status, 'evaluated');
});

test('unscoped pick on another subject face does not apply', () => {
  const results = corpus();
  const both = results.samples.find(s => s.filename === 'both.jpg') as unknown as IdentitySampleResultV5 & {
    status: string;
  };
  const picks: Record<string, IdentitySamplePick> = { 'both.jpg': { face_index: 1 } };
  const asResult = both as never;
  assert.equal(samplePickFor(asResult, picks, 0), null);
  assert.ok(samplePickFor(asResult, picks, 1));
  assert.ok(samplePickFor(asResult, picks), 'legacy call unchanged');
});

test('absent mark scoping', () => {
  const results = corpus();
  const soloA = results.samples.find(s => s.filename === 'solo_a.jpg') as never;
  const scoped: Record<string, IdentitySamplePick> = { 'solo_a.jpg': { subject_absent: true, subject: 1 } };
  assert.equal(absentPickFor(soloA, scoped, 0), null, 'scoped to subject 1 only');
  assert.ok(absentPickFor(soloA, scoped, 1));
  const unscoped: Record<string, IdentitySamplePick> = { 'solo_a.jpg': { subject_absent: true } };
  assert.ok(absentPickFor(soloA, unscoped, 0), 'unscoped applies to every view');
  assert.ok(absentPickFor(soloA, unscoped, 1));
  // resolveSamplePicks flips the sample in the matching view
  const view0 = subjectView(results, 0, unscoped);
  const resolved = resolveSamplePicks(view0.samples, unscoped, 0);
  const marked = resolved.find(s => s.filename === 'solo_a.jpg');
  assert.equal(marked?.status, 'subject_absent');
  assert.equal(marked?.primary, null);
});

test('a video keeps its clip-level numbers in the subject view', () => {
  const video = {
    path: '/out/samples/clip_a.mp4',
    filename: 'clip_a.mp4',
    step: 1000,
    prompt_idx: 0,
    seed: 1,
    is_raw: false,
    status: 'evaluated',
    face_count: 1,
    error: null,
    // the runner's median over the frames assigned to this subject
    primary: { arcface: { training: { mean: 0.42, max: 0.5 } } },
    faces: [face(0, 0, { 0: 0.9, 1: 0.1 })],
    warnings: [],
    media: 'video',
    still_path: '/out/frames/clip_a.mp4.f0.jpg',
    subject: 0,
    video: {
      total_frames: 40,
      frames_sampled: 3,
      counts: { single: 3, multi: 0, none: 0 },
      frames: [{ frame_index: 0, face_count: 1, scores: { arcface: { training: { 0: { mean: 0.9, max: 0.9 }, 1: { mean: 0.1, max: 0.1 } } } } }],
      representative_frame: 0,
      frame0: { arcface: { training: { 0: { mean: 0.9, max: 0.9 }, 1: { mean: 0.1, max: 0.1 } } } },
      frame_spread: { arcface: { training: 0.1 } },
    },
  };
  const results = corpus();
  results.samples.push(video as never);
  const viewA = subjectView(results, 0);
  const clip = viewA.samples.find(s => s.filename === 'clip_a.mp4');
  assert.ok(clip, 'the clip belongs to subject 0');
  // primary stays the clip median, not the representative frame's 0.9
  assert.deepEqual(clip?.primary, { arcface: { training: { mean: 0.42, max: 0.5 } } });
  assert.equal(clip?.status, 'evaluated');
  assert.deepEqual(clip?.video?.frame_spread, { arcface: { training: 0.1 } });
  // per-frame scores and frame0 are cut down to this subject
  assert.deepEqual(clip?.video?.frame0, { arcface: { training: { mean: 0.9, max: 0.9 } } });
  assert.deepEqual(clip?.video?.frames?.[0].scores, { arcface: { training: { mean: 0.9, max: 0.9 } } });
  // another subject's view drops it unless the user picked it
  assert.equal(subjectView(results, 1).samples.some(s => s.filename === 'clip_a.mp4'), false);
  const picked: Record<string, IdentitySamplePick> = { 'clip_a.mp4': { face_index: 0, subject: 1 } };
  assert.equal(subjectView(results, 1, picked).samples.some(s => s.filename === 'clip_a.mp4'), true);
});

// ------------------------------------------------ polish helpers (UI handover)

test('effectiveFaceSubject merges selection overrides over the proposal', () => {
  const selection: IdentitySelection = {
    version: 1,
    training_refs: { 'a.jpg': { face_subjects: { 0: 1 } }, 'b.jpg': { excluded: true } },
    external_refs: { 'ext.jpg': { face_subjects: { 2: 0 } } },
  };
  // an override wins over the proposal subject
  assert.deepEqual(effectiveFaceSubject({ key: 'a.jpg', face_index: 0, subject: 0, source: 'training' }, selection), {
    subject: 1,
    overridden: true,
    excluded: false,
  });
  // no override: the proposal subject stands
  assert.deepEqual(effectiveFaceSubject({ key: 'a.jpg', face_index: 1, subject: 0, source: 'training' }, selection), {
    subject: 0,
    overridden: false,
    excluded: false,
  });
  // subject id 0 is a valid override (nullish merge, not falsy)
  assert.deepEqual(effectiveFaceSubject({ key: 'ext.jpg', face_index: 2, subject: 1, source: 'external' }, selection), {
    subject: 0,
    overridden: true,
    excluded: false,
  });
  // the image-level exclusion surfaces so the panel can hide the face
  assert.equal(effectiveFaceSubject({ key: 'b.jpg', face_index: 0, subject: 0, source: 'training' }, selection).excluded, true);
  // no selection: proposal values pass through untouched
  assert.deepEqual(effectiveFaceSubject({ key: 'a.jpg', face_index: 0, subject: 0 }, null), {
    subject: 0,
    overridden: false,
    excluded: false,
  });
});

test('subjectsResultsStale detects confirmed subjects with pre-confirmation results', () => {
  const pooledV4 = { version: 4 } as IdentityResults;
  const perSubjectView = { version: 4, subjects_mode: false, subject_view: 0 } as IdentityResults;
  const rawV5 = { version: 5, subjects_mode: true } as IdentityResults;
  assert.equal(subjectsResultsStale(true, pooledV4), true, 'pooled v4 next to confirmed subjects is stale');
  assert.equal(subjectsResultsStale(true, perSubjectView), false, 'a per-subject view is fresh');
  assert.equal(subjectsResultsStale(true, rawV5), false, 'raw v5 is per-subject data');
  assert.equal(subjectsResultsStale(false, pooledV4), false, 'single-subject jobs never stale');
  assert.equal(subjectsResultsStale(true, null), false, 'no results yet is not stale, it is unrun');
});

test('nextStepHint teaches the subjects steps (confirm, then re-run)', () => {
  const base = {
    running: false,
    refsLoading: false,
    hasRefs: true,
    trainingRefs: 5,
    scoredSamples: 0,
    unpickedMulti: 0,
    absentMarks: 0,
    hasReport: false,
  };
  // a pending proposal asks for confirmation before the first run
  const pending = nextStepHint({ ...base, subjectsProposalPending: true });
  assert.equal(pending.action, 'subjects');
  assert.match(pending.text, /confirm/i);
  // confirmed subjects with pooled results ask for a re-run
  const stale = nextStepHint({ ...base, scoredSamples: 10, subjectsStale: true });
  assert.equal(stale.action, 'run');
  assert.match(stale.text, /re-run/i);
  // fresh per-subject results fall through to the normal flow
  const fresh = nextStepHint({ ...base, scoredSamples: 10, unpickedMulti: 2, subjectsStale: false });
  assert.equal(fresh.action, 'picks');
  // single-subject flow is unchanged when the fields are absent
  assert.equal(nextStepHint(base).action, 'run');
  assert.equal(nextStepHint({ ...base, scoredSamples: 10, unpickedMulti: 2 }).action, 'picks');
});

test('sanitizeSamplePicks keeps the subject scope like the refs route', () => {
  const cleaned = sanitizeSamplePicks({
    'pick.jpg': { face_index: 1, subject: 2 },
    'absent.jpg': { subject_absent: true, subject: 0 },
    'unscoped.jpg': { face_index: 0, subject: null },
    'bad.jpg': { face_index: 0, subject: 100 },
  }) ?? {};
  assert.deepEqual(cleaned['pick.jpg'], { face_index: 1, subject: 2 });
  // the scope survives on absent marks (set before the absent branch)
  assert.deepEqual(cleaned['absent.jpg'], { subject_absent: true, subject: 0 });
  assert.deepEqual(cleaned['unscoped.jpg'], { face_index: 0, subject: null });
  // out-of-range subject ids are dropped, the rest of the entry survives
  assert.deepEqual(cleaned['bad.jpg'], { face_index: 0 });
});

// -------------------------------------------------- polish follow-ups (review)

const mkSample = (over: Partial<IdentitySampleResult>): IdentitySampleResult =>
  ({
    filename: 's.jpg',
    path: 'x/s.jpg',
    media: 'image',
    status: 'ambiguous',
    step: 100,
    prompt_idx: 0,
    faces: [],
    ...over,
  }) as unknown as IdentitySampleResult;

test('subjectFaceOf separates an explicit pick from the assignment marker', () => {
  const assigned = mkSample({ status: 'evaluated', picked_subject: true, subject_face_index: 1 });
  // the assignment is the default pick -- but it is not a pick
  assert.deepEqual(subjectFaceOf(assigned, {}, 0), { index: 1, source: 'assignment' });
  // an explicit pick in scope wins and is un-pickable
  const picked = mkSample({ faces: [{ index: 0, bbox: [0, 0, 1, 1], det_score: 0.9 }] as never });
  assert.deepEqual(subjectFaceOf(picked, { 's.jpg': { face_index: 0, subject: 0 } }, 0), { index: 0, source: 'pick' });
  // a pick scoped to another subject does not apply; the assignment still does
  const both = mkSample({ status: 'evaluated', faces: [{ index: 0, bbox: [0, 0, 1, 1], det_score: 0.9 }] as never, picked_subject: true, subject_face_index: 0 });
  assert.deepEqual(subjectFaceOf(both, { 's.jpg': { face_index: 1, subject: 1 } }, 0), { index: 0, source: 'assignment' });
  // no pick, no assignment: needs one
  assert.deepEqual(subjectFaceOf(mkSample({ status: 'evaluated' }), {}, 0), { index: null, source: null });
});

test('twinPickFor renders marks on a subject-resolved (evaluated) sample', () => {
  // the regression: samplePickFor is status-gated, so the twin toggle saved a
  // mark the UI could never show on a subject-assigned sample
  const assigned = mkSample({ status: 'evaluated', picked_subject: true, subject_face_index: 0 });
  const picks = { 's.jpg': { face_index: 0, subject: 0, twin_confirmed: [1] } };
  assert.equal(samplePickFor(assigned, picks, 0), null);
  const twinPick = twinPickFor(assigned, picks, 0);
  assert.deepEqual(twinPick?.twin_confirmed, [1]);
  // scope still applies: another subject's marks never render here
  assert.equal(twinPickFor(assigned, { 's.jpg': { face_index: 0, subject: 1, twin_confirmed: [1] } }, 0), null);
  // unscoped (legacy) marks apply everywhere
  assert.deepEqual(twinPickFor(assigned, { 's.jpg': { face_index: 0, twin_confirmed: [1] } }, 0)?.twin_confirmed, [1]);
  assert.equal(twinPickFor(assigned, null, 0), null);
});

test('absentMarkCount applies the same scope rule as absentPickFor', () => {
  const picks: Record<string, IdentitySamplePick> = {
    'a.jpg': { subject_absent: true, subject: 0 },
    'b.jpg': { subject_absent: true, subject: 1 },
    'c.jpg': { subject_absent: true },
    'd.jpg': { face_index: 0, subject: 0 },
  };
  assert.equal(absentMarkCount(picks, 0), 2); // a + the unscoped c
  assert.equal(absentMarkCount(picks, 1), 2); // b + c
  assert.equal(absentMarkCount(picks, null), 3); // every mark, single-subject view
  assert.equal(absentMarkCount({}, 0), 0);
});

test('subject names fall back to the subject id, over both lists', () => {
  const proposal = [{ id: 0, name: null }, { id: 1, name: ' Alice ' }];
  const confirmed = [{ id: 0, name: 'Bob' }];
  assert.equal(subjectName(proposal, 1), 'Alice');
  assert.equal(subjectName(proposal, 0), null);
  // a nameless proposal entry must not shadow the confirmed name: callers
  // chain the two lists (the panel's nameFor does exactly this)
  assert.equal(subjectName(proposal, 0) ?? subjectName(confirmed, 0), 'Bob');
  assert.equal(subjectDisplayName(proposal, 0), 'Subject 0');
  assert.equal(subjectDisplayName(proposal, null), null);
});

test('mergeRefEntry carries a confirmed face_subjects override through an unrelated edit', () => {
  // the regression: the refs route replaces entries wholesale per key, so a
  // fresh {excluded} object used to drop the confirmed correction
  const existing: IdentityRefEntry = { excluded: false, face_index: 0, face_subjects: { 0: 1, 2: 0 } };
  assert.deepEqual(mergeRefEntry(existing, { excluded: true }), {
    excluded: true,
    face_index: 0,
    face_subjects: { 0: 1, 2: 0 },
  });
  // a named field is replaced, not merged
  assert.deepEqual(mergeRefEntry(existing, { face_index: 2 }).face_subjects, { 0: 1, 2: 0 });
  assert.equal(mergeRefEntry(existing, { face_index: 2 }).face_index, 2);
  // face_subjects is replaced when the patch carries one (that is how a
  // correction is removed); an empty map still clears it
  assert.deepEqual(mergeRefEntry(existing, { face_subjects: { 2: 0 } }).face_subjects, { 2: 0 });
  assert.deepEqual(mergeRefEntry(existing, { face_subjects: {} }).face_subjects, {});
  // undefined values never erase a field
  assert.deepEqual(mergeRefEntry(existing, { excluded: undefined }).excluded, false);
  assert.deepEqual(mergeRefEntry(undefined, { excluded: true }), { excluded: true });
});

test('mergeSelection keeps the confirmed subjects through every kind of edit', () => {
  const prev: IdentitySelection = {
    version: 1,
    training_refs: { a: { excluded: true } },
    external_refs: { x: { face_index: 1 } },
    sample_picks: { 's.png': { face_index: 0 } },
    subjects: { confirmed: true, subjects: [{ id: 0, name: 'Alice' }, { id: 1, name: 'Bob' }] },
  };
  assert.deepEqual(mergeSelection(prev, { trainingRefs: { b: { face_subjects: { 0: 1 } } } }), {
    ...prev,
    training_refs: { a: { excluded: true }, b: { face_subjects: { 0: 1 } } },
  });
  assert.deepEqual(mergeSelection(prev, { externalRefs: { x: { excluded: true } } }), {
    ...prev,
    external_refs: { x: { excluded: true } },
  });
  assert.deepEqual(mergeSelection(prev, { samplePicks: { 't.png': { face_index: 2 } } }), {
    ...prev,
    sample_picks: { 's.png': { face_index: 0 }, 't.png': { face_index: 2 } },
  });
});

test('mergeSelection stores an emptied face_subjects map so a reset sticks', () => {
  const prev: IdentitySelection = { version: 1, training_refs: { a: { face_subjects: { 0: 1 } } }, external_refs: {} };
  assert.deepEqual(mergeSelection(prev, { trainingRefs: { a: { face_subjects: {} } } }).training_refs.a, { face_subjects: {} });
  // a map with only invalid entries is garbage, not a reset
  assert.deepEqual(mergeSelection(prev, { trainingRefs: { a: { face_subjects: { 0: 99 } } } }).training_refs.a, prev.training_refs.a);
});

test('twinPickFor ignores an unscoped pick on another subject\'s face', () => {
  const s = mkSample({ faces: [{ index: 0, subject: 1 }, { index: 1, subject: 0 }] as never });
  const picks = { 's.jpg': { face_index: 0, twin_confirmed: [1] } };
  assert.equal(twinPickFor(s, picks, 0), null);
  assert.deepEqual(twinPickFor(s, picks, 1)?.twin_confirmed, [1]);
});

test('pick entries carry the active subject and never borrow another subject\'s marks', () => {
  const s = mkSample({ faces: [{ index: 0, subject: 0 }, { index: 1, subject: 1 }, { index: 2, subject: null }] as never });
  assert.deepEqual(absentMarkEntry(0, true), { subject_absent: true, subject: 0 });
  assert.deepEqual(absentMarkEntry(0, false), { face_index: null, subject: 0 });
  // single-subject jobs send no scope field
  assert.deepEqual(absentMarkEntry(null, true), { subject_absent: true });
  assert.deepEqual(facePickEntry(s, {}, null, 1), { face_index: 1 });

  const picks = { 's.jpg': { face_index: 0, subject: 0, twin_confirmed: [1, 2] } };
  assert.deepEqual(facePickEntry(s, picks, 0, 1), { face_index: 1, subject: 0, twin_confirmed: [2] });
  assert.deepEqual(facePickEntry(s, picks, 1, 1), { face_index: 1, subject: 1 });
  assert.deepEqual(facePickEntry(s, picks, 0, null), { face_index: null, subject: 0 });

  assert.deepEqual(twinToggleEntry(s, picks, 0, 2), { face_index: 0, subject: 0, twin_confirmed: [1] });
  assert.equal(twinToggleEntry(s, picks, 1, 2), null); // no subject face in Bob's view
  // a shown unscoped mark is removed by the first click
  assert.deepEqual(twinToggleEntry(s, { 's.jpg': { face_index: 0, twin_confirmed: [2] } }, 0, 2), { face_index: 0, subject: 0 });
  // the partition's assignment is the base face when nothing was picked
  const assigned = mkSample({ status: 'evaluated', picked_subject: true, subject_face_index: 1 });
  assert.deepEqual(twinToggleEntry(assigned, {}, 1, 0), { face_index: 1, subject: 1, twin_confirmed: [0] });
});
