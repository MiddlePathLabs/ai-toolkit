import assert from 'node:assert/strict';
import test from 'node:test';
import { chainOn } from '../src/utils/promiseChain';
import {
  absentPickFor,
  absenceVerdict,
  buildIdentityIndex,
  classifyFaceLevel,
  groupSummariesByStep,
  identityFilenameKey,
  identityStepPrompt,
  LEAKAGE_RESEMBLES_MARGIN,
  mergeSelection,
  nextStepHint,
  normalizeRefPath,
  overlayInfo,
  promptLabel,
  promptNumber,
  rankDisagreements,
  resolveSamplePicks,
  samplePickFor,
  sampleCropSource,
  sampleScore,
  sanitizeSamplePicks,
  selectionForImage,
  sortPathsByScore,
  twinMarked,
  type IdentityFace,
  type IdentitySampleResult,
  type IdentitySelection,
} from '../src/utils/identityEval';

const sample = (over: Partial<IdentitySampleResult> & { filename: string }): IdentitySampleResult => ({
  path: `/out/samples/${over.filename}`,
  step: null,
  prompt_idx: null,
  seed: null,
  is_raw: false,
  status: 'evaluated',
  face_count: 1,
  error: null,
  primary: over.primary ?? {
    arcface: { training: { mean: 0.5, max: 0.6 } },
    sface: { training: { mean: 0.4, max: 0.5 } },
  },
  faces: [],
  warnings: [],
  ...over,
});

const mean = (arcface: number | null, sface: number | null, source: 'training' | 'combined' = 'training') => ({
  arcface: arcface === null ? {} : { [source]: { mean: arcface, max: arcface + 0.1 } },
  sface: sface === null ? {} : { [source]: { mean: sface, max: sface + 0.1 } },
});

test('filename key and step/prompt parsing', () => {
  const path = 'E:\\out\\samples\\1791073894128__000001500_03_seed-42_steps-20.jpg';
  assert.equal(identityFilenameKey(path), '1791073894128__000001500_03_seed-42_steps-20.jpg');
  assert.deepEqual(identityStepPrompt(path), { step: 1500, promptIdx: 3 });
  assert.equal(identityStepPrompt('/out/photo.jpg').step, null);
});

test('buildIdentityIndex is keyed by filename and tolerates null results', () => {
  const results = {
    version: 1,
    job: 'j',
    completed: true,
    created_at: '',
    updated_at: '',
    sources: ['training'],
    refsets: {},
    samples: [sample({ filename: 'a.jpg' }), sample({ filename: 'b.jpg', status: 'failed', primary: null })],
  } as never;
  const index = buildIdentityIndex(results);
  assert.equal(index.size, 2);
  assert.equal(index.get('b.jpg')?.status, 'failed');
  assert.equal(buildIdentityIndex(null).size, 0);
});

test('per-step summary grouping counts statuses and takes medians', () => {
  const samples = [
    sample({ filename: 'a.jpg', step: 1500, primary: mean(0.5, 0.4) }),
    sample({ filename: 'b.jpg', step: 1500, primary: mean(0.7, 0.2) }),
    sample({ filename: 'c.jpg', step: 1500, status: 'ambiguous', primary: null }),
    sample({ filename: 'd.jpg', step: 1500, status: 'failed', primary: null, warnings: ['no face detected'] }),
    sample({ filename: 'e.jpg', step: 2000, primary: mean(0.55, 0.35) }),
    sample({ filename: 'unparsed.jpg' }), // step null -> excluded from grouping
  ];
  const summaries = groupSummariesByStep(samples, 'training');
  assert.deepEqual(
    summaries.map(s => s.step),
    [1500, 2000],
  );
  const step1500 = summaries[0];
  assert.equal(step1500.evaluated, 2);
  assert.equal(step1500.ambiguous, 1);
  assert.equal(step1500.failed, 1);
  assert.equal(step1500.medianArcface, 0.6);
  assert.ok(Math.abs((step1500.medianSface ?? 0) - 0.3) < 1e-9);
  assert.equal(step1500.lowest[0].filename, 'a.jpg'); // lowest arcface first
  assert.deepEqual(step1500.lowest.map(s => s.filename), ['a.jpg', 'b.jpg']);
  assert.deepEqual(step1500.highest.map(s => s.filename), ['b.jpg', 'a.jpg']); // highest arcface first
  assert.equal(summaries[1].medianArcface, 0.55);
});

test('highest/lowest rank by SFace in SFace-only mode, never fabricate scores', () => {
  // no ArcFace scores anywhere -> ranking falls back to SFace and the lists
  // are ordered by it, not by input order with missing scores shown as 0.000
  const samples = [
    sample({ filename: 'a.jpg', step: 1500, primary: mean(null, 0.1) }),
    sample({ filename: 'b.jpg', step: 1500, primary: mean(null, 0.9) }),
    sample({ filename: 'c.jpg', step: 1500, primary: mean(null, 0.5) }),
  ];
  const [summary] = groupSummariesByStep(samples, 'training');
  assert.equal(summary.rankModel, 'sface');
  assert.deepEqual(summary.highest.map(s => s.filename), ['b.jpg', 'c.jpg', 'a.jpg']);
  assert.deepEqual(summary.lowest.map(s => s.filename), ['a.jpg', 'c.jpg', 'b.jpg']);
});

test('highest/lowest exclude samples missing the ranking model score', () => {
  const samples = [
    sample({ filename: 'scored.jpg', step: 1500, primary: mean(0.7, null) }),
    sample({ filename: 'unscored1.jpg', step: 1500, primary: mean(null, 0.4) }),
    sample({ filename: 'unscored2.jpg', step: 1500, primary: mean(null, 0.8) }),
  ];
  const [summary] = groupSummariesByStep(samples, 'training');
  assert.equal(summary.rankModel, 'arcface');
  assert.deepEqual(summary.highest.map(s => s.filename), ['scored.jpg']);
  assert.deepEqual(summary.lowest.map(s => s.filename), ['scored.jpg']);
  // nothing scored at all -> no ranking, empty lists
  const [none] = groupSummariesByStep(
    [sample({ filename: 'x.jpg', step: 100, primary: { arcface: {}, sface: {} } })],
    'training',
  );
  assert.equal(none.rankModel, null);
  assert.deepEqual(none.highest, []);
  assert.deepEqual(none.lowest, []);
});

test('overlay info formats the compact score line', () => {
  const info = overlayInfo(sample({ filename: 'a.jpg', primary: mean(0.42, 0.381) }), 'training');
  assert.equal(info?.label, 'A 0.420 · S 0.381');
  assert.equal(info?.status, 'evaluated');
  const missingSface = overlayInfo(sample({ filename: 'a.jpg', primary: mean(0.42, null) }), 'training');
  assert.equal(missingSface?.label, 'A 0.420');
  const ambiguous = overlayInfo(sample({ filename: 'a.jpg', status: 'ambiguous', primary: null }), 'training');
  assert.equal(ambiguous?.label, 'ambiguous');
  assert.equal(overlayInfo(undefined, 'training'), null);
});

test('rank disagreement flags only large rank swings', () => {
  // 9 evaluated samples; threshold = rank diff > 3
  const names = ['s0', 's1', 's2', 's3', 's4', 's5', 's6', 's7', 's8'];
  // arcface ranks: s0 best..s8 worst; sface nearly agrees except s4 drops to last (rank 8) -> diff 4 > 3
  const arcfaceOrder = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1];
  const sfaceOrder = [0.9, 0.8, 0.7, 0.6, 0.05, 0.4, 0.3, 0.2, 0.15];
  const samples = names.map((name, i) =>
    sample({ filename: `${name}.jpg`, primary: mean(arcfaceOrder[i], sfaceOrder[i]) }),
  );
  const flags = rankDisagreements(samples, 'training');
  assert.equal(flags.get('s4.jpg'), true);
  assert.equal(flags.get('s0.jpg'), false);
  assert.equal(flags.get('s8.jpg'), false); // 8 -> 7, diff 1
  // small sets never flag
  const small = [sample({ filename: 'a.jpg', primary: mean(0.9, 0.1) }), sample({ filename: 'b.jpg', primary: mean(0.1, 0.9) })];
  const none = rankDisagreements(small, 'training');
  assert.equal(none.get('a.jpg'), false);
});

test('sortPathsByScore orders worst-first and pushes unscored last', () => {
  const index = buildIdentityIndex({
    version: 1,
    job: 'j',
    completed: true,
    created_at: '',
    updated_at: '',
    sources: ['training'],
    refsets: {},
    samples: [
      sample({ filename: 'high.jpg', primary: mean(0.9, 0.9) }),
      sample({ filename: 'low.jpg', primary: mean(0.1, 0.1) }),
      sample({ filename: 'mid.jpg', primary: mean(0.5, 0.5) }),
      sample({ filename: 'unscored.jpg', status: 'failed', primary: null }),
      sample({ filename: 'amb.jpg', status: 'ambiguous', primary: null }),
    ],
  } as never);
  const sorted = sortPathsByScore(
    ['/x/unscored.jpg', '/x/high.jpg', '/x/amb.jpg', '/x/low.jpg', '/x/mid.jpg'],
    index,
    'arcface',
    'training',
    'worst-first',
  );
  assert.deepEqual(sorted.map(identityFilenameKey), ['low.jpg', 'mid.jpg', 'high.jpg', 'amb.jpg', 'unscored.jpg']);
  const bestFirst = sortPathsByScore(['/x/low.jpg', '/x/mid.jpg', '/x/high.jpg'], index, 'arcface', 'training', 'best-first');
  assert.deepEqual(bestFirst.map(identityFilenameKey), ['high.jpg', 'mid.jpg', 'low.jpg']);
  // missing model scores sort like unscored
  const sfaceOnlyMissing = buildIdentityIndex({
    version: 1,
    job: 'j',
    completed: true,
    created_at: '',
    updated_at: '',
    sources: ['training'],
    refsets: {},
    samples: [sample({ filename: 'a.jpg', primary: mean(0.9, null) }), sample({ filename: 'b.jpg', primary: mean(0.2, null) })],
  } as never);
  const sfaceSorted = sortPathsByScore(['/x/a.jpg', '/x/b.jpg'], sfaceOnlyMissing, 'sface', 'training');
  assert.equal(sampleScore(sfaceOnlyMissing.get('a.jpg'), 'sface', 'training'), null);
  assert.deepEqual(sfaceSorted.map(identityFilenameKey), ['a.jpg', 'b.jpg']); // both unscored: stable by name
});

test('selection merge round-trips exclusions and face picks', () => {
  const empty: IdentitySelection = { version: 1, training_refs: {}, external_refs: {} };
  const withTraining = mergeSelection(empty, {
    trainingRefs: { 'C:\\Data\\img1.jpg': { excluded: true }, '/data/img2.jpg': { face_index: 1 } },
  });
  assert.equal(withTraining.training_refs['C:\\Data\\img1.jpg'].excluded, true);
  const withExternal = mergeSelection(withTraining, {
    externalRefs: { abc: { face_index: 0 }, def: { excluded: true, face_index: 3 } },
    trainingRefs: { 'C:\\Data\\img1.jpg': { excluded: false, face_index: null } },
  });
  // update overrides, other keys survive
  assert.equal(withExternal.training_refs['C:\\Data\\img1.jpg'].excluded, false);
  assert.equal(withExternal.training_refs['C:\\Data\\img1.jpg'].face_index, null);
  assert.equal(withExternal.training_refs['/data/img2.jpg'].face_index, 1);
  assert.equal(withExternal.external_refs.def.face_index, 3);
  // invalid entries are dropped, not stored
  const sanitized = mergeSelection(withExternal, { trainingRefs: { bad: { face_index: 99 } as never, worse: 'nope' as never } });
  assert.equal('bad' in sanitized.training_refs, false);
  assert.equal('worse' in sanitized.training_refs, false);
});

test('selection keys round-trip between panel writes and the reader', () => {
  // the panel writes under normalizeRefPath(path); selectionForImage must
  // read the same entry back from the raw path (same canonical form the
  // worker's canonical_ref_key uses)
  const rawPath = 'E:\\Data\\MixedCase\\Img.JPG';
  const selection = mergeSelection({ version: 1, training_refs: {}, external_refs: {} }, {
    trainingRefs: { [normalizeRefPath(rawPath)]: { face_index: 1, excluded: false } },
  });
  const read = selectionForImage(selection, { path: rawPath, name: 'Img.JPG' }, 'training');
  assert.equal(read.face_index, 1);
  assert.equal(read.excluded, false);
  // external refs key on the sha filename, no path normalization involved
  const withExternal = mergeSelection(selection, { externalRefs: { abc: { excluded: true } } });
  assert.equal(selectionForImage(withExternal, { path: '/x/abc.jpg', name: 'abc' }, 'external').excluded, true);
});

test('ref path normalization matches the worker keys', () => {
  assert.equal(normalizeRefPath('C:\\DATA\\Sub\\Img.JPG'), 'c:/data/sub/img.jpg');
  assert.equal(normalizeRefPath('/data//sub/'), '/data/sub');
  assert.equal(normalizeRefPath('/data/sub'), '/data/sub');
});

// ------------------------------------------------- multi-person leakage (2e)

const face = (index: number, arcface: number | null, sface: number | null): IdentityFace => ({
  index,
  bbox: [0, 0, 10, 10],
  det_score: 0.9,
  scores: {
    arcface: arcface === null ? {} : { training: { mean: arcface, max: arcface + 0.02 } },
    sface: sface === null ? {} : { training: { mean: sface, max: sface + 0.02 } },
  },
});

test('leakage margin pinned to the Python constant and classify boundaries hold', () => {
  // mirrors toolkit.identity_eval.leakage.RESEMBLES_MARGIN; keep in sync
  assert.equal(LEAKAGE_RESEMBLES_MARGIN, 0.1);
  assert.equal(classifyFaceLevel(0.58, 0.58), 'likely_duplicate');
  assert.equal(classifyFaceLevel(0.65, 0.58), 'likely_duplicate');
  assert.equal(classifyFaceLevel(0.58 - LEAKAGE_RESEMBLES_MARGIN, 0.58), 'resembles');
  assert.equal(classifyFaceLevel(0.58 - LEAKAGE_RESEMBLES_MARGIN - 0.001, 0.58), null);
  assert.equal(classifyFaceLevel(null, 0.58), null);
  assert.equal(classifyFaceLevel(0.6, null), null);
  // per model: same score, different band -> different level
  assert.equal(classifyFaceLevel(0.585, 0.6), 'resembles');
  assert.equal(classifyFaceLevel(0.585, 0.58), 'likely_duplicate');
});

test('resolveSamplePicks turns picked ambiguous samples into evaluated ones', () => {
  const faces = [face(0, 0.6, 0.62), face(1, 0.4, 0.41)];
  const ambiguous = sample({
    filename: 'amb.jpg',
    step: 1500,
    status: 'ambiguous',
    primary: null,
    face_count: 2,
    faces,
  });
  const solo = sample({ filename: 'solo.jpg', step: 1500 });
  const picks = { 'amb.jpg': { face_index: 1, twin_confirmed: [0] } };
  const resolved = resolveSamplePicks([ambiguous, solo], picks);
  assert.equal(resolved[0].status, 'evaluated');
  assert.equal(resolved[0].picked_subject, true);
  assert.equal(resolved[0].subject_face_index, 1);
  assert.deepEqual(resolved[0].primary, faces[1].scores);
  // originals untouched, non-ambiguous samples untouched
  assert.equal(ambiguous.status, 'ambiguous');
  assert.equal(ambiguous.primary, null);
  assert.equal(resolved[1], solo);
  // invalid picks (out of range / null / missing) pass through
  for (const bad of [{}, { face_index: null }, { face_index: 9 }, { face_index: '0' }] as never[]) {
    assert.equal(resolveSamplePicks([ambiguous], { 'amb.jpg': bad })[0].status, 'ambiguous');
  }
  // summaries see the resolved view: the picked face joins the median
  const summaries = groupSummariesByStep(resolved, 'training');
  assert.equal(summaries[0].evaluated, 2);
});

test('samplePickFor only resolves ambiguous samples with an in-range index', () => {
  const ambiguous = sample({ filename: 'amb.jpg', status: 'ambiguous', primary: null, face_count: 2, faces: [face(0, 0.5, 0.5), face(1, 0.5, 0.5)] });
  assert.equal(samplePickFor(ambiguous, { 'amb.jpg': { face_index: 0 } })?.face_index, 0);
  assert.equal(samplePickFor(ambiguous, { 'amb.jpg': { face_index: 2 } }), null);
  assert.equal(samplePickFor(ambiguous, null), null);
  assert.equal(samplePickFor(sample({ filename: 'solo.jpg' }), { 'solo.jpg': { face_index: 0 } }), null);
});

test('twinMarked reads the user marks only', () => {
  const pick = { face_index: 0, twin_confirmed: [1, 2] };
  assert.equal(twinMarked(pick, 1), true);
  assert.equal(twinMarked(pick, 0), false);
  assert.equal(twinMarked(null, 1), false);
});

// ------------------------------------------- selection-save serialization (review)

// The refs route's selection update is a read-merge-write transaction over
// one file; chainOn serializes those per path. These tests model the exact
// transaction shape with an in-memory file to pin the no-lost-update
// guarantee two concurrent pick saves need.

// the chain entry's self-cleanup runs a few microtasks after the awaited
// transaction settles -- drain before asserting map emptiness
const drainMicrotasks = () => new Promise<void>(resolve => setImmediate(resolve));

test('chainOn serializes concurrent read-merge-write transactions (no lost update)', async () => {
  const chains = new Map<string, Promise<unknown>>();
  let selection: Record<string, { face_index: number }> = {};
  const savePick = (filename: string, delayMs: number) =>
    chainOn(chains, 'selection.json', async () => {
      const current = { ...selection }; // read
      await new Promise(resolve => setTimeout(resolve, delayMs)); // overlap window
      selection = { ...current, [filename]: { face_index: 0 } }; // merge + write
    });
  await Promise.all([savePick('a.jpg', 5), savePick('b.jpg', 1)]);
  assert.deepEqual(Object.keys(selection).sort(), ['a.jpg', 'b.jpg']);
  await drainMicrotasks();
  // chain entry removes itself once idle
  assert.equal(chains.size, 0);
});

test('chainOn isolates failures: a rejecting transaction never blocks later ones', async () => {
  const chains = new Map<string, Promise<unknown>>();
  const order: string[] = [];
  const failing = chainOn(chains, 'k', async () => {
    order.push('failing');
    throw new Error('boom');
  });
  await assert.rejects(failing, /boom/);
  const after = chainOn(chains, 'k', async () => {
    order.push('after');
    return 42;
  });
  assert.equal(await after, 42);
  assert.deepEqual(order, ['failing', 'after']);
  await drainMicrotasks();
  assert.equal(chains.size, 0);
});

test('chainOn keys are independent', async () => {
  const chains = new Map<string, Promise<unknown>>();
  const log: string[] = [];
  const slow = chainOn(chains, 'a', async () => {
    await new Promise(resolve => setTimeout(resolve, 20));
    log.push('slow-a');
  });
  const fast = chainOn(chains, 'b', async () => {
    log.push('fast-b');
  });
  await Promise.all([slow, fast]);
  assert.deepEqual(log, ['fast-b', 'slow-a']); // b did not queue behind a
});

test('mergeSelection carries and sanitizes sample picks like the route', () => {
  const empty: IdentitySelection = { version: 1, training_refs: {}, external_refs: {} };
  const withPick = mergeSelection(empty, {
    samplePicks: {
      '1791073894128__000001000_00_seed-42_steps-20.jpg': { face_index: 1, twin_confirmed: [0] },
    },
  });
  assert.equal(withPick.sample_picks?.['1791073894128__000001000_00_seed-42_steps-20.jpg']?.face_index, 1);
  // updates merge per filename, other entries survive
  const updated = mergeSelection(withPick, {
    samplePicks: {
      '1791073894128__000001000_00_seed-42_steps-20.jpg': { face_index: null },
      'other.jpg': { face_index: 0, twin_confirmed: [2, 1, 1] },
    },
  });
  assert.equal(updated.sample_picks?.['1791073894128__000001000_00_seed-42_steps-20.jpg']?.face_index, null);
  assert.deepEqual(updated.sample_picks?.['other.jpg']?.twin_confirmed, [1, 2]); // deduped + sorted
  // path-like keys and invalid indices are dropped, never stored
  const sanitized = mergeSelection(updated, {
    samplePicks: {
      '../escape.jpg': { face_index: 0 },
      'a/b.jpg': { face_index: 0 },
      'ok.jpg': { face_index: 99 },
      'ok2.jpg': { face_index: -1 },
    },
  });
  assert.equal('../escape.jpg' in (sanitized.sample_picks ?? {}), false);
  assert.equal('a/b.jpg' in (sanitized.sample_picks ?? {}), false);
  assert.equal('ok.jpg' in (sanitized.sample_picks ?? {}), false);
  assert.equal('ok2.jpg' in (sanitized.sample_picks ?? {}), false);
});

// --------------------------------------------- subject-absent marks (Phase 2f)

test('sanitizeSamplePicks keeps subject_absent exclusive of a face pick', () => {
  const cleaned = sanitizeSamplePicks({
    'gone.jpg': { subject_absent: true },
    'conflict.jpg': { subject_absent: true, face_index: 2, twin_confirmed: [1] },
    'kept.jpg': { face_index: 1 },
    'explicit-off.jpg': { subject_absent: false, face_index: 0 },
  }) ?? {};
  // absent marks win and carry no face/twin data
  assert.deepEqual(cleaned['gone.jpg'], { subject_absent: true });
  assert.deepEqual(cleaned['conflict.jpg'], { subject_absent: true });
  assert.deepEqual(cleaned['kept.jpg'], { face_index: 1 });
  // subject_absent: false is not stored -- face_index alone is the state
  assert.deepEqual(cleaned['explicit-off.jpg'], { face_index: 0 });
});

test('absentPickFor applies to face-bearing evaluated/ambiguous samples only', () => {
  const solo = sample({ filename: 'solo.jpg', faces: [face(0, 0.2, 0.2)] });
  const multi = sample({ filename: 'multi.jpg', status: 'ambiguous', primary: null, face_count: 2, faces: [face(0, 0.2, 0.2), face(1, 0.3, 0.3)] });
  const noFace = sample({ filename: 'none.jpg', status: 'failed', primary: null, faces: [] });
  const picks = { 'solo.jpg': { subject_absent: true }, 'multi.jpg': { subject_absent: true }, 'none.jpg': { subject_absent: true } } as never;
  assert.equal(absentPickFor(solo, picks)?.subject_absent, true); // single-face samples are markable
  assert.equal(absentPickFor(multi, picks)?.subject_absent, true);
  assert.equal(absentPickFor(noFace, picks), null); // no faces -> never
  assert.equal(absentPickFor(solo, null), null);
  assert.equal(absentPickFor(solo, { 'solo.jpg': { face_index: 0 } }), null); // a pick is not an absent mark
});

test('resolveSamplePicks excludes absent-marked samples from likeness stats', () => {
  const stranger = sample({ filename: 'stranger.jpg', step: 1000, primary: mean(0.2, 0.2), faces: [face(0, 0.2, 0.2)] });
  const subject = sample({ filename: 'subject.jpg', step: 1000, primary: mean(0.6, 0.6) });
  const resolved = resolveSamplePicks([stranger, subject], { 'stranger.jpg': { subject_absent: true } });
  assert.equal(resolved[0].status, 'subject_absent');
  assert.equal(resolved[0].subject_absent, true);
  assert.equal(resolved[0].primary, null); // its stranger score must never join a median
  assert.equal(resolved[1], subject);
  // summaries: absent is its own bucket, not evaluated/ambiguous/failed
  const summaries = groupSummariesByStep(resolved, 'training');
  assert.equal(summaries[0].evaluated, 1);
  assert.equal(summaries[0].absent, 1);
  assert.equal(summaries[0].ambiguous, 0);
  assert.equal(summaries[0].failed, 0);
  assert.equal(summaries[0].medianArcface, 0.6);
  // un-marking returns the sample to its original state
  const restored = resolveSamplePicks([stranger], { 'stranger.jpg': { face_index: null } });
  assert.equal(restored[0].status, 'evaluated');
  assert.equal(restored[0].subject_absent, undefined);
});

test('absenceVerdict judges faces against the LOO band per model', () => {
  const loo = 0.58;
  const clean = sample({ filename: 'clean.jpg', faces: [face(0, 0.3, 0.3)] });
  const borderline = sample({ filename: 'border.jpg', faces: [face(0, loo - 0.05, loo - 0.05)] });
  const leaked = sample({ filename: 'leak.jpg', faces: [face(0, 0.3, 0.3), face(1, loo + 0.02, 0.3)] });
  const unscored = sample({ filename: 'none.jpg', faces: [face(0, null, null)] });
  assert.equal(absenceVerdict(clean, 'arcface', 'training', loo), 'clean');
  assert.equal(absenceVerdict(borderline, 'arcface', 'training', loo), 'borderline');
  // leaked is decided by any face reaching the band, per model independently
  assert.equal(absenceVerdict(leaked, 'arcface', 'training', loo), 'leaked');
  assert.equal(absenceVerdict(leaked, 'sface', 'training', loo), 'clean');
  assert.equal(absenceVerdict(unscored, 'arcface', 'training', loo), null); // no verdict, not pass
  assert.equal(absenceVerdict(clean, 'arcface', 'training', null), null); // no band -> no verdict
});

test('video samples: crops use the still, tooltip explains the median and spread', () => {
  const image = sample({ filename: 'a.jpg' });
  assert.equal(sampleCropSource(image), image.path);
  const vid = sample({
    filename: '1__000000500_01_seed-7_steps-6.mp4',
    media: 'video',
    still_path: '/out/identity_eval/frames/x.f36.jpg',
    video: {
      total_frames: 73,
      frames_sampled: 5,
      counts: { single: 4, multi: 0, none: 1 },
      frames: [],
      representative_frame: 36,
      frame0: null,
      frame_spread: { arcface: { training: 0.12 }, sface: { training: null } },
    },
  });
  assert.equal(sampleCropSource(vid), '/out/identity_eval/frames/x.f36.jpg');
  const tip = overlayInfo(vid, 'training')!.tooltip;
  assert.match(tip, /median over 4 of 5 sampled frames \(of 73\)/);
  assert.match(tip, /frame 36/);
  assert.match(tip, /A ±0\.120/);
  assert.doesNotMatch(tip, /S ±/); // a model with no spread is omitted, never shown as 0
  assert.doesNotMatch(overlayInfo(image, 'training')!.tooltip, /Video:/);
});

test('prompt numbers are 1-based for display, raw index stays 0-based', () => {
  // the sample grid labels columns "Sample 1..N" and the viewer shows
  // promptIdx + 1, so identity labels must shift the same way
  assert.equal(promptNumber(0), 1);
  assert.equal(promptNumber(11), 12);
  assert.equal(promptNumber(null), null);
  assert.equal(promptNumber(undefined), null);
  assert.equal(promptNumber(1.5), null);
  assert.equal(promptLabel(0), 'prompt 1');
  assert.equal(promptLabel(9), 'prompt 10');
  assert.equal(promptLabel(null), 'prompt ?');
  // parsing a filename keeps the raw index the label came from
  assert.equal(identityStepPrompt('123__000001000_04_seed-42_steps-20.jpg').promptIdx, 4);
});

test('nextStepHint walks a first run in the right order', () => {
  const base = {
    running: false,
    refsLoading: false,
    hasRefs: true,
    trainingRefs: 12,
    scoredSamples: 240,
    unpickedMulti: 0,
    absentMarks: 3,
    hasReport: true,
  };
  // a running worker outranks everything, and offers no action
  assert.equal(nextStepHint({ ...base, running: true, trainingRefs: 0 }).action, null);
  // discovery is not "no references"
  assert.match(nextStepHint({ ...base, refsLoading: true, hasRefs: false, trainingRefs: 0 }).text, /Discovering/);
  assert.equal(nextStepHint({ ...base, hasRefs: false, trainingRefs: 0 }).action, 'refs');
  assert.equal(nextStepHint({ ...base, scoredSamples: 0 }).action, 'run');
  // the two decisions only the user can make come before reading numbers
  const picks = nextStepHint({ ...base, unpickedMulti: 2, absentMarks: 0 });
  assert.equal(picks.action, 'picks');
  assert.match(picks.text, /2 multi-person samples/);
  assert.equal(nextStepHint({ ...base, unpickedMulti: 1 }).text.includes('1 multi-person sample still needs'), true);
  assert.equal(nextStepHint({ ...base, absentMarks: 0 }).action, 'absent');
  assert.equal(nextStepHint({ ...base, hasReport: false }).action, 'report');
  // everything done -> point at the readout, no button
  assert.equal(nextStepHint(base).action, null);
});
