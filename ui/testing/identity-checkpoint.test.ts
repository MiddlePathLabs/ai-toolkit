// Checkpoint comparison (Phase 2b) pure-logic tests: verdict phrasing,
// category sanitizing, strip domain math, prompt-index extraction, the
// retention-graph series builder (Phase 2c) and the drift-warning helpers
// (Phase 2d).
import assert from 'node:assert/strict';
import test from 'node:test';
import {
  countsLabel,
  convergencePhrase,
  driftHiddenCount,
  driftKindLabel,
  driftSignals,
  excludedReasonLabel,
  buildRetentionSeries,
  categoryBestMedian,
  checkpointHeadline,
  fmtScore,
  fmtSigned,
  formatPairId,
  sampleCountsLabel,
  highestMedianSteps,
  invertPairComparison,
  pairInOrientation,
  promptIndicesInReport,
  reportFreshByMtimes,
  leakageRateLabel,
  leakLevelLabel,
  retentionCategories,
  retentionWeightsKinds,
  RETENTION_SPARSE_N,
  sanitizeCategories,
  stripDomain,
  stripX,
  stepValue,
  verdictPhrase,
  type CheckpointReport,
  type CheckpointStepEntry,
  type CheckpointStats,
  type DriftSignal,
  type PairComparison,
  type PairModelComparison,
} from '../src/utils/identityCheckpoint';

const comparison = (over: Partial<PairModelComparison>): PairModelComparison => ({
  n_pairs: 4,
  diff_median: 0.04,
  ci_low: 0.03,
  ci_high: 0.05,
  wins_b: 4,
  wins_a: 0,
  ties: 0,
  verdict: 'higher',
  excluded: [],
  ...over,
});

test('verdictPhrase: higher only when CI excludes zero, names the checkpoints', () => {
  const phrase = verdictPhrase(comparison({}), 'arcface', '1500 (EMA)', '2000 (EMA)');
  assert.equal(
    phrase,
    '2000 (EMA) matches the reference faces better than 1500 (EMA) on comparable prompts — a real difference (the 95% confidence interval excludes 0)',
  );
  assert.ok(!phrase.toLowerCase().includes('best'));
});

test('verdictPhrase: lower direction names the earlier checkpoint', () => {
  const phrase = verdictPhrase(comparison({ verdict: 'lower', diff_median: -0.02, ci_low: -0.03, ci_high: -0.01, wins_a: 4, wins_b: 0 }), 'sface', '1000', '1500');
  assert.equal(
    phrase,
    '1000 matches the reference faces better than 1500 on comparable prompts — a real difference (the 95% confidence interval excludes 0)',
  );
});

test('verdictPhrase: CI including zero says no detectable difference', () => {
  const phrase = verdictPhrase(comparison({ verdict: 'none', diff_median: 0.001, ci_low: -0.01, ci_high: 0.012, wins_b: 2, wins_a: 2 }), 'arcface', '1000', '1500');
  assert.equal(phrase, 'no trustworthy ArcFace difference between 1000 and 1500 on comparable prompts — treat them as tied');
});

test('verdictPhrase: too few pairs is explicit, never a winner', () => {
  const phrase = verdictPhrase(comparison({ verdict: 'insufficient', n_pairs: 1 }), 'arcface', '1000', '1500');
  assert.equal(phrase, 'too few comparable pairs (1) to judge ArcFace identity');
  const none = verdictPhrase(comparison({ n_pairs: 0, verdict: 'insufficient', diff_median: null, ci_low: null, ci_high: null }), 'arcface', '1000', '1500');
  assert.ok(none.startsWith('no comparable'));
});

test('excludedReasonLabel maps machine reasons to readable text', () => {
  assert.ok(excludedReasonLabel('missing_at_a').includes('earlier'));
  assert.ok(excludedReasonLabel('missing_at_b').includes('later'));
  assert.ok(excludedReasonLabel('not_evaluated').includes('evaluable'));
  assert.equal(excludedReasonLabel('weird'), 'weird');
});

test('countsLabel joins evaluated/ambiguous/no-face/failed', () => {
  assert.equal(countsLabel({ evaluated: 12, ambiguous: 1, no_face: 2, failed: 0 }), '12/1/2/0');
});

test('fmtScore / fmtSigned format three decimals and signs', () => {
  assert.equal(fmtScore(0.4415), '0.442');
  assert.equal(fmtScore(null), '–');
  assert.equal(fmtSigned(0.02), '+0.020');
  assert.equal(fmtSigned(-0.02), '-0.020');
  assert.equal(fmtSigned(null), '–');
});

test('sanitizeCategories mirrors the route rules', () => {
  const clean = sanitizeCategories({ '0': '  solo ', '1': 'multi', 'x': 'nope', '2': '', '3': 5 as unknown as string, '4': 'a'.repeat(60) });
  assert.deepEqual(clean, { '0': 'solo', '1': 'multi', '4': 'a'.repeat(40) });
  assert.deepEqual(sanitizeCategories(null), {});
});

test('convergencePhrase stays on the loss question', () => {
  assert.ok(convergencePhrase({ converged: true } as never).includes('converged'));
  assert.ok(convergencePhrase({ converged: false } as never).includes('gaining'));
});

const stepEntry = (step: number, median: number | null): CheckpointStepEntry => ({
  step,
  is_raw: false,
  label: String(step),
  counts: { evaluated: 4, ambiguous: 0, no_face: 0, failed: 0 },
  n_prompts: 4,
  stats: { arcface: { training: { n: 4, median, p10: null, p25: null, p75: null, p90: null, iqr: null } } },
  by_category: {},
  strip: {},
});

test('highestMedianSteps picks the top median, keeps exact ties, empty when no data', () => {
  const steps = [stepEntry(1000, 0.55), stepEntry(1500, 0.59), stepEntry(2000, 0.57)];
  assert.deepEqual(highestMedianSteps(steps, 'arcface', 'training'), ['1500:0']);
  const tied = [stepEntry(1000, 0.55), stepEntry(1500, 0.55), stepEntry(2000, null)];
  assert.deepEqual(highestMedianSteps(tied, 'arcface', 'training'), ['1000:0', '1500:0']);
  // a different source has no stats at all -> nothing to highlight
  assert.deepEqual(highestMedianSteps(steps, 'arcface', 'external'), []);
  assert.deepEqual(highestMedianSteps([], 'arcface', 'training'), []);
});

const report = (over: Partial<CheckpointReport>): CheckpointReport => ({
  version: 1,
  job: 'job_t',
  generated_at: 'now',
  results_completed: true,
  sources: ['training'],
  models: ['arcface'],
  refsets: { training: { n: 5, loo: { arcface: 0.58 } } },
  prompt_texts: { '0': 'a woman', '1': 'two women' },
  categories: {},
  steps: [],
  pairs: [],
  convergence: null,
  notes: [],
  ...over,
});

test('promptIndicesInReport unions config prompts and excluded pair ids', () => {
  const doc = report({
    prompt_texts: { '0': 'a', '1': 'b' },
    pairs: [
      {
        a: { step: 1000, is_raw: false, label: '1000' },
        b: { step: 2000, is_raw: false, label: '2000' },
        models: {
          'arcface:training': comparison({
            excluded: [
              { id: 'step 1000 · prompt 3 · seed 42', reason: 'missing_at_b' },
              { id: 'step 2000 · prompt 2 · seed 9', reason: 'missing_at_a' },
            ],
          }),
        },
      },
    ],
    steps: [
      {
        step: 1000,
        is_raw: false,
        label: '1000',
        counts: { evaluated: 0, ambiguous: 0, no_face: 0, failed: 0 },
        n_prompts: 0,
        stats: {},
        by_category: {},
        strip: {
          arcface: {
            training: [
              { f: 'x__000001000_07_seed-42_steps-20.jpg', s: 0.4 },
              { f: 'x__000001000_08_seed-42_steps-20.jpg', s: 0.41 },
            ],
          },
        },
      },
    ],
  });
  assert.deepEqual(promptIndicesInReport(doc), [0, 1, 2, 3, 7, 8]);
});

test('stripDomain pads and collapses degenerate ranges', () => {
  const steps = [
    {
      step: 1000,
      is_raw: false,
      label: '1000',
      counts: { evaluated: 0, ambiguous: 0, no_face: 0, failed: 0 },
      n_prompts: 0,
      stats: {},
      by_category: {},
      strip: { arcface: { training: [{ f: 'a.jpg', s: 0.4 }, { f: 'b.jpg', s: 0.5 }] } },
    },
  ] as CheckpointReport['steps'];
  const domain = stripDomain(steps, 'arcface', 'training');
  assert.ok(domain.min < 0.4 && domain.max > 0.5);
  // degenerate: single distinct score
  const flat = stripDomain([{ ...steps[0], strip: { arcface: { training: [{ f: 'a.jpg', s: 0.4 }] } } }] as never, 'arcface', 'training');
  assert.ok(flat.min < 0.4 && flat.max > 0.4);
  // empty: falls back around 0
  const empty = stripDomain([], 'arcface', 'training');
  assert.ok(empty.min === -0.02 && empty.max === 0.02);
});

test('stripX maps scores into the plot width', () => {
  const domain = { min: 0.3, max: 0.5 };
  assert.ok(Math.abs(stripX(0.3, domain, 100) - 4) < 1e-9);
  assert.ok(Math.abs(stripX(0.5, domain, 100) - 96) < 1e-9);
  const mid = stripX(0.4, domain, 100);
  assert.ok(mid > 4 && mid < 96);
});

// ------------------------------------------------------- review-fix regressions

test('reportFreshByMtimes: newer loss log (main db or WAL) invalidates the cache', () => {
  const fresh = { results: 100, categories: 90, picks: 90, loss: 80, lossWal: -1, report: 120 };
  assert.equal(reportFreshByMtimes(fresh), true);
  // training advanced the loss log without touching results.json
  assert.equal(reportFreshByMtimes({ ...fresh, loss: 130 }), false);
  // WAL-mode write: only the -wal sidecar moved
  assert.equal(reportFreshByMtimes({ ...fresh, lossWal: 130 }), false);
  // no loss log at all (job never trained locally)
  assert.equal(reportFreshByMtimes({ ...fresh, loss: -1 }), true);
  // newer results or categories also invalidate
  assert.equal(reportFreshByMtimes({ ...fresh, results: 130 }), false);
  assert.equal(reportFreshByMtimes({ ...fresh, categories: 130 }), false);
  // Phase 2e: a newer selection.json (subject-face pick / twin mark) must
  // invalidate too -- picks change the report without touching results.json
  assert.equal(reportFreshByMtimes({ ...fresh, picks: 130 }), false);
  assert.equal(reportFreshByMtimes({ ...fresh, picks: -1 }), true);
  // missing results or report -> never fresh
  assert.equal(reportFreshByMtimes({ ...fresh, results: -1 }), false);
  assert.equal(reportFreshByMtimes({ ...fresh, report: -1 }), false);
});

// ------------------------------------------------------- leakage (Phase 2e)

test('leakageRateLabel formats the table cell', () => {
  assert.equal(leakageRateLabel(undefined), '–');
  assert.equal(leakageRateLabel({ flagged: 2, evaluable: 5, rate: 0.4 }), '2/5');
  assert.equal(leakageRateLabel({ flagged: 0, evaluable: 3, rate: 0 }), '0/3');
});

test('leakLevelLabel stays hedged per the spec wording rules', () => {
  assert.equal(leakLevelLabel('likely_duplicate'), 'possible duplicate');
  assert.equal(leakLevelLabel('resembles'), 'resembles subject');
});

test('pairInOrientation serves a reversed selection by inverting the stored pair', () => {
  const stored: PairComparison = {
    a: { step: 1000, is_raw: false, label: '1000' },
    b: { step: 2000, is_raw: false, label: '2000' },
    models: {
      'arcface:training': comparison({
        diff_median: 0.04,
        ci_low: 0.03,
        ci_high: 0.05,
        wins_a: 0,
        wins_b: 4,
        verdict: 'higher',
        excluded: [{ id: 'step 1000 · prompt 3 · seed 42', reason: 'missing_at_b', status_a: 'evaluated' }],
      }),
    },
  };
  const doc = report({ pairs: [stored] });
  // exact orientation returns the stored pair unchanged
  assert.equal(pairInOrientation(doc, stepValue(stored.a), stepValue(stored.b)), stored);
  // reversed selection: same endpoints, inverted evidence
  const reversed = pairInOrientation(doc, stepValue(stored.b), stepValue(stored.a));
  assert.ok(reversed);
  assert.equal(reversed.a.label, '2000');
  assert.equal(reversed.b.label, '1000');
  const cmp = reversed.models['arcface:training'];
  assert.equal(cmp.diff_median, -0.04);
  assert.equal(cmp.ci_low, -0.05); // bounds swap AND negate
  assert.equal(cmp.ci_high, -0.03);
  assert.equal(cmp.wins_a, 4);
  assert.equal(cmp.wins_b, 0);
  assert.equal(cmp.verdict, 'lower');
  assert.equal(reversed.models['arcface:training'].excluded[0].status_b, 'evaluated');
  // verdict phrasing follows the inversion: 2000 remains the higher checkpoint
  const phrase = verdictPhrase(cmp, 'arcface', reversed.a.label, reversed.b.label);
  assert.equal(
    phrase,
    '2000 matches the reference faces better than 1000 on comparable prompts — a real difference (the 95% confidence interval excludes 0)',
  );
  // double inversion round-trips
  const roundTrip = invertPairComparison(reversed);
  assert.equal(roundTrip.a.label, '1000');
  assert.equal(roundTrip.models['arcface:training'].diff_median, 0.04);
  assert.equal(roundTrip.models['arcface:training'].verdict, 'higher');
  // unrelated selection stays null
  assert.equal(pairInOrientation(doc, '3000:0', '4000:0'), null);
});

test('promptIndicesInReport accepts prompt indices of 100+ in strip filenames', () => {
  const doc = report({
    prompt_texts: {},
    steps: [
      {
        step: 1000,
        is_raw: false,
        label: '1000',
        counts: { evaluated: 0, ambiguous: 0, no_face: 0, failed: 0 },
        n_prompts: 0,
        stats: {},
        by_category: {},
        strip: {
          arcface: {
            training: [
              { f: 'x__000001000_99_seed-42_steps-20.jpg', s: 0.4 },
              { f: 'x__000001000_100_seed-42_steps-20.jpg', s: 0.41 }, // :02d pads to minimum width
              { f: 'x__000001000_007_seed-42_steps-20.jpg', s: 0.42 },
            ],
          },
        },
      },
    ],
  });
  assert.deepEqual(promptIndicesInReport(doc), [7, 99, 100]);
});

// ------------------------------------------------- retention graph (Phase 2c)

const stats = (over: Partial<CheckpointStats>): CheckpointStats => ({
  n: 8,
  median: 0.5,
  p10: 0.4,
  p25: null,
  p75: null,
  p90: 0.6,
  iqr: null,
  ...over,
});

// Two models with distinct values, a sparse step (n < 5), a raw-only step and
// a category split on step 2000.
const retentionSteps = (): CheckpointStepEntry[] => [
  {
    step: 1000,
    is_raw: false,
    label: '1000',
    counts: { evaluated: 3, ambiguous: 0, no_face: 0, failed: 0 },
    n_prompts: 3,
    stats: {
      arcface: { training: stats({ n: 3, median: 0.5, p10: 0.45, p90: 0.55 }) },
      sface: { training: stats({ n: 3, median: 0.25, p10: 0.22, p90: 0.28 }) },
    },
    by_category: { solo: { arcface: { training: stats({ n: 3, median: 0.52 }) } } },
    strip: {},
  },
  {
    step: 1500,
    is_raw: false,
    label: '1500',
    counts: { evaluated: 8, ambiguous: 0, no_face: 0, failed: 0 },
    n_prompts: 8,
    stats: {
      arcface: { training: stats({ n: 8, median: 0.58, p10: 0.5, p90: 0.65 }) },
      sface: { training: stats({ n: 8, median: 0.31, p10: 0.27, p90: 0.35 }) },
    },
    by_category: { solo: { arcface: { training: stats({ n: 8, median: 0.6 }) } }, multi: { arcface: { training: stats({ n: 8, median: 0.4 }) } } },
    strip: {},
  },
  {
    step: 2000,
    is_raw: false,
    label: '2000',
    counts: { evaluated: 8, ambiguous: 0, no_face: 0, failed: 0 },
    n_prompts: 8,
    stats: {
      arcface: { training: stats({ n: 8, median: 0.56, p10: 0.49, p90: 0.63 }) },
      sface: { training: stats({ n: 8, median: 0.3, p10: 0.26, p90: 0.34 }) },
    },
    by_category: { untagged: { arcface: { training: stats({ n: 8, median: 0.56 }) } } },
    strip: {},
  },
  {
    step: 2000,
    is_raw: true,
    label: '2000 (raw)',
    counts: { evaluated: 8, ambiguous: 0, no_face: 0, failed: 0 },
    n_prompts: 8,
    stats: {
      arcface: { training: stats({ n: 8, median: 0.6, p10: 0.55, p90: 0.66 }) },
      sface: { training: stats({ n: 8, median: 0.33, p10: 0.29, p90: 0.37 }) },
    },
    by_category: {},
    strip: {},
  },
];

const retentionReport = report({
  sources: ['training'],
  models: ['arcface', 'sface'],
  refsets: { training: { n: 5, loo: { arcface: 0.58, sface: 0.3 } } },
  steps: retentionSteps(),
});

test('buildRetentionSeries: one series per model, each with its own medians and LOO', () => {
  const series = buildRetentionSeries(retentionReport, 'training', 'ema', null);
  assert.deepEqual(
    series.map(s => s.model),
    ['arcface', 'sface'],
  );
  assert.deepEqual(series[0].xs, [1000, 1500, 2000]);
  assert.deepEqual(series[0].median, [0.5, 0.58, 0.56]);
  // models keep their own scales' data; never merged or averaged
  assert.deepEqual(series[1].median, [0.25, 0.31, 0.3]);
  assert.equal(series[0].loo, 0.58);
  assert.equal(series[1].loo, 0.3);
});

test('buildRetentionSeries: steps with n < 5 are flagged sparse (hollow points)', () => {
  assert.equal(RETENTION_SPARSE_N, 5);
  const [arcface] = buildRetentionSeries(retentionReport, 'training', 'ema', null);
  assert.deepEqual(arcface.sparse, [true, false, false]);
  assert.deepEqual(arcface.n, [3, 8, 8]);
});

test('buildRetentionSeries: band arrays carry p10/p90, nulls stay null', () => {
  const [arcface] = buildRetentionSeries(retentionReport, 'training', 'ema', null);
  assert.deepEqual(arcface.p10, [0.45, 0.5, 0.49]);
  assert.deepEqual(arcface.p90, [0.55, 0.65, 0.63]);
  const partial = report({
    models: ['arcface'],
    refsets: { training: { n: 5, loo: { arcface: 0.58 } } },
    steps: [
      { ...retentionSteps()[0], stats: { arcface: { training: stats({ n: 8, median: null, p10: null, p90: null }) } } },
      retentionSteps()[1],
    ],
  });
  const [series] = buildRetentionSeries(partial, 'training', 'ema', null);
  assert.deepEqual(series.median, [null, 0.58]);
  assert.deepEqual(series.sparse, [false, false]); // no median point -> not a hollow point
});

test('buildRetentionSeries: raw and EMA weights never mix in one series', () => {
  const ema = buildRetentionSeries(retentionReport, 'training', 'ema', null);
  const raw = buildRetentionSeries(retentionReport, 'training', 'raw', null);
  assert.deepEqual(ema[0].xs, [1000, 1500, 2000]);
  assert.deepEqual(raw[0].xs, [2000]);
  assert.deepEqual(raw[0].median, [0.6]);
});

test('buildRetentionSeries: category filter reads by_category, all-prompt reads stats', () => {
  const solo = buildRetentionSeries(retentionReport, 'training', 'ema', 'solo');
  assert.deepEqual(solo[0].xs, [1000, 1500]); // step 2000 has no solo-tagged prompts
  assert.deepEqual(solo[0].median, [0.52, 0.6]);
  assert.deepEqual(solo[0].n, [3, 8]);
  const all = buildRetentionSeries(retentionReport, 'training', 'ema', null);
  assert.deepEqual(all[0].median, [0.5, 0.58, 0.56]);
});

test('buildRetentionSeries: models missing from the report are skipped', () => {
  const single = report({ models: ['sface'], steps: retentionSteps() });
  const series = buildRetentionSeries(single, 'training', 'ema', null);
  assert.deepEqual(
    series.map(s => s.model),
    ['sface'],
  );
  assert.equal(series[0].loo, null); // no refsets in this fixture
});

test('retentionWeightsKinds / retentionCategories enumerate what the report holds', () => {
  assert.deepEqual(retentionWeightsKinds(retentionReport), ['ema', 'raw']);
  assert.deepEqual(retentionWeightsKinds(report({ steps: [stepEntry(1000, 0.5)] })), ['ema']);
  assert.deepEqual(retentionWeightsKinds(report({ steps: [] })), []);
  assert.deepEqual(retentionCategories(retentionReport), ['multi', 'solo', 'untagged']);
});

// ------------------------------------------------------- drift warnings (2d)

const driftSignal = (over: Partial<DriftSignal>): DriftSignal => ({
  kind: 'similarity_decline',
  model: 'arcface',
  source: 'training',
  scope: { step: 2000, is_raw: false },
  message: 'possible drift: ArcFace identity (training refs) at 2000 fell below the highest-median earlier checkpoint 1500',
  evidence: { anchor_step: 1500, diff_median: -0.04 },
  samples: ['a.jpg', 'b.jpg'],
  ...over,
});

test('driftSignals filters by model and source, cross-source signals always shown', () => {
  const doc = report({
    drift: {
      version: 1,
      signals: [
        driftSignal({}), // arcface / training
        driftSignal({ kind: 'pose_weakness', model: 'arcface', source: 'external' }),
        driftSignal({ kind: 'near_copy', model: 'sface', source: 'training' }),
        driftSignal({ kind: 'train_external_divergence', model: 'sface', source: null }),
      ],
      notes: [],
    },
  });
  assert.deepEqual(
    driftSignals(doc, 'arcface', 'training').map(s => s.kind),
    ['similarity_decline'],
  );
  // divergence has no single source -> visible under every source filter
  assert.deepEqual(
    driftSignals(doc, 'sface', 'external').map(s => s.kind),
    ['train_external_divergence'],
  );
  assert.deepEqual(driftSignals(doc, 'sface', 'training').map(s => s.kind), ['near_copy', 'train_external_divergence']);
});

test('driftSignals: missing drift block and empty signals yield empty lists', () => {
  assert.deepEqual(driftSignals(report({}), 'arcface', 'training'), []);
  assert.deepEqual(driftSignals(report({ drift: { version: 1, signals: [], notes: [] } }), 'arcface', 'training'), []);
});

test('driftHiddenCount counts everything the filter removed', () => {
  const doc = report({
    drift: {
      version: 1,
      signals: [
        driftSignal({}),
        driftSignal({ model: 'sface' }),
        driftSignal({ kind: 'pose_weakness', source: 'external' }),
      ],
      notes: [],
    },
  });
  assert.equal(driftHiddenCount(doc, 'arcface', 'training'), 2);
  assert.equal(driftHiddenCount(doc, 'sface', 'training'), 2);
  assert.equal(driftHiddenCount(doc, 'arcface', 'external'), 2);
});

test('driftKindLabel maps every shipped kind, never invents verdicts', () => {
  for (const kind of [
    'similarity_decline',
    'variance_increase',
    'train_external_divergence',
    'pose_weakness',
    'narrow_generalization',
    'near_copy',
  ] as const) {
    const label = driftKindLabel(kind);
    assert.ok(label.length > 0 && label !== kind);
    assert.ok(!label.toLowerCase().includes('best'));
    assert.ok(!label.toLowerCase().includes('confirmed'));
  }
  assert.equal(driftKindLabel('future_kind'), 'future_kind');
});

test('formatPairId shows the 1-based prompt number without touching the raw id', () => {
  assert.equal(formatPairId('step 1000 · prompt 3 · seed 42'), 'step 1000 · prompt 4 · seed 42');
  assert.equal(formatPairId('step 1000 · prompt 0 · seed 42 · raw'), 'step 1000 · prompt 1 · seed 42 · raw');
  assert.equal(formatPairId('step 2000 · seed 9'), 'step 2000 · seed 9');
  // promptIndicesInReport keeps reading the stored 0-based id
  const doc = report({
    prompt_texts: {},
    pairs: [
      {
        a: { step: 1000, is_raw: false, label: '1000' },
        b: { step: 2000, is_raw: false, label: '2000' },
        models: {
          'arcface:training': comparison({
            excluded: [{ id: 'step 1000 · prompt 7 · seed 42', reason: 'missing_at_b' }],
          }),
        },
      },
    ],
    steps: [],
  });
  assert.deepEqual(promptIndicesInReport(doc), [7]);
});

test('sampleCountsLabel speaks one vocabulary and hides zeros', () => {
  assert.equal(sampleCountsLabel({ evaluated: 22, ambiguous: 0, no_face: 0, failed: 0 }), '22 ok');
  assert.equal(
    sampleCountsLabel({ evaluated: 16, ambiguous: 6, no_face: 0, failed: 0, subject_absent: 2 }),
    '16 ok · 6 amb · 2 abs',
  );
  assert.equal(sampleCountsLabel({ evaluated: 0, ambiguous: 1, no_face: 3, failed: 1 }), '0 ok · 1 amb · 3 no-face · 1 fail');
});

test('checkpointHeadline leads with the peak and never calls it best', () => {
  const doc = report({
    steps: [stepEntry(1000, 0.55), stepEntry(1500, 0.59), stepEntry(2000, 0.57)],
    pairs: [
      {
        a: { step: 1500, is_raw: false, label: '1500' },
        b: { step: 2000, is_raw: false, label: '2000' },
        models: {
          'arcface:training': {
            n_pairs: 4,
            diff_median: -0.02,
            ci_low: -0.03,
            ci_high: -0.01,
            wins_a: 4,
            wins_b: 0,
            ties: 0,
            verdict: 'lower',
            excluded: [],
          },
        },
      },
    ],
  });
  const line = checkpointHeadline(doc, 'arcface', 'training');
  assert.ok(line);
  assert.match(line, /^Highest ArcFace median at 1500 — 0\.590 against a 0\.580 reference band/);
  assert.match(line, /real difference in favour of the peak checkpoint/);
  assert.doesNotMatch(line, /best|winner|confirmed/i);
  // latest is the peak -> no comparison wording at all
  const single = checkpointHeadline(report({ steps: [stepEntry(1000, 0.55), stepEntry(2000, 0.61)] }), 'arcface', 'training');
  assert.ok(single);
  assert.match(single, /the latest checkpoint/);
  assert.doesNotMatch(single, /tied|real difference/);
  // tied when the CI straddles zero, and null with no medians
  const tied = checkpointHeadline(
    report({
      // peak at the earlier step, latest below it, CI straddling 0
      steps: [stepEntry(1000, 0.58), stepEntry(2000, 0.57)],
      pairs: [
        {
          a: { step: 1000, is_raw: false, label: '1000' },
          b: { step: 2000, is_raw: false, label: '2000' },
          models: {
            'arcface:training': {
              n_pairs: 4,
              diff_median: 0.02,
              ci_low: -0.01,
              ci_high: 0.05,
              wins_a: 1,
              wins_b: 3,
              ties: 0,
              verdict: 'none',
              excluded: [],
            },
          },
        },
      ],
    }),
    'arcface',
    'training',
  );
  assert.match(tied ?? '', /treat them as tied/);
  assert.equal(checkpointHeadline(report({ steps: [] }), 'arcface', 'training'), null);
});

test('categoryBestMedian highlights one max per column, across checkpoints', () => {
  const steps = [
    {
      ...stepEntry(1000, 0.5),
      by_category: {
        solo: { arcface: { training: { n: 3, median: 0.71, p10: null, p25: null, p75: null, p90: null, iqr: null } } },
        multi: { arcface: { training: { n: 2, median: 0.42, p10: null, p25: null, p75: null, p90: null, iqr: null } } },
      },
    },
    {
      ...stepEntry(2000, 0.6),
      by_category: {
        solo: { arcface: { training: { n: 3, median: 0.63, p10: null, p25: null, p75: null, p90: null, iqr: null } } },
        multi: { arcface: { training: { n: 2, median: 0.47, p10: null, p25: null, p75: null, p90: null, iqr: null } } },
      },
    },
  ];
  const best = categoryBestMedian(steps, ['solo', 'multi', 'gate-no-trigger'], 'arcface', 'training');
  assert.equal(best.solo, 0.71); // earlier checkpoint wins this column
  assert.equal(best.multi, 0.47); // later checkpoint wins this one
  assert.equal(best['gate-no-trigger'], -Infinity); // no data -> nothing highlighted
});
