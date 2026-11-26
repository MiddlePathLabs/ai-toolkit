import fs from 'node:fs/promises';
import path from 'node:path';
import sqlite3 from 'sqlite3';

// Per-image triage for the Loss Report. Reads what the adaptive-lr watcher decided each
// window (loss_log.db tables written by the trainer, or loss_watch_state.json for runs that
// predate them) and rolls single-step loss spikes up per image after timestep correction.

export type Verdict = 'stuck' | 'suspect' | 'exhausted' | 'learning' | 'healthy' | 'normal';
export type AdaptiveMode = 'loss' | 'lr' | 'stats_only';

export interface TriageImage {
  path: string;
  verdict: Verdict;
  multiplier: number;
  residual: number | null;
  rank: number | null; // share of tracked residuals at or below this image's latest
  improving: boolean | null;
  windowsSeen: number | null;
  stuckWindows: number | null;
  trend: { window: number; residual: number }[];
  caption: CaptionInfo;
}

export interface CaptionInfo {
  editable: boolean;
  reason?: string; // why it can't be edited here
  current: string | null;
  proposal: string | null;
  original: string | null; // set once the caption has been changed by recaption or here
  editedAtStep: number | null; // set when changed from the Loss Report
}

export interface SpikeImage {
  path: string;
  spikes: number;
  samples: number;
  worstRatio: number;
  lastStep: number;
  meanTimestep: number | null;
  worst: Record<string, number | string | null>;
}

export interface Triage {
  adaptive: {
    state: 'off' | 'warming_up' | 'ready';
    source: 'log' | 'checkpoint' | null;
    mode: AdaptiveMode | null;
    window: number | null;
    step: number | null;
    windowSteps: number | null;
    images: number;
    counts: Partial<Record<Verdict, number>>;
    resolutionAvgs: Record<string, number>;
  };
  attention: TriageImage[]; // stuck, suspect, exhausted and learning, most urgent first
  spikes: { rows: SpikeImage[]; hasMore: boolean; weighted: boolean; hasExamples: boolean };
}

export interface TrainFlags {
  enabled: boolean;
  statsOnly: boolean;
  mode: 'loss' | 'lr';
  windowSteps: number | null;
}

export function trainFlags(jobConfig: string): TrainFlags {
  let train: Record<string, unknown> = {};
  try {
    const config = JSON.parse(jobConfig);
    train = config?.config?.process?.[0]?.train ?? {};
  } catch {
    // unreadable config: treat adaptive-lr as off
  }
  const statsOnly = Boolean(train.per_image_adaptive_lr_stats_only);
  const windowSteps = Number(train.per_image_adaptive_lr_window_steps);
  return {
    enabled: Boolean(train.per_image_adaptive_lr) || statsOnly,
    statsOnly,
    mode: String(train.per_image_adaptive_lr_mode ?? 'loss').toLowerCase() === 'lr' ? 'lr' : 'loss',
    windowSteps: Number.isFinite(windowSteps) && windowSteps > 0 ? windowSteps : null,
  };
}

const ORDER: Verdict[] = ['stuck', 'suspect', 'exhausted', 'learning'];
export const spikePageSize = 25;

function open(filename: string, mode = sqlite3.OPEN_READONLY) {
  const db = new sqlite3.Database(filename, mode);
  db.configure('busyTimeout', 5000);
  const all = <T>(sql: string, args: unknown[] = []) =>
    new Promise<T[]>((resolve, reject) => db.all(sql, args, (e, rows) => (e ? reject(e) : resolve(rows as T[]))));
  const close = () => new Promise<void>((resolve, reject) => db.close(e => (e ? reject(e) : resolve())));
  return { all, close };
}

async function readJson<T>(filename: string): Promise<T | null> {
  try {
    return JSON.parse(await fs.readFile(filename, 'utf8')) as T;
  } catch {
    return null;
  }
}

async function readText(filename: string): Promise<string | null> {
  try {
    return (await fs.readFile(filename, 'utf8')).trim();
  } catch {
    return null;
  }
}

export const PROPOSAL_SUFFIX = '.recaption_proposal.txt';
export const proposalPath = (imagePath: string) => imagePath.replace(/\.[^/.\\]+$/, '') + PROPOSAL_SUFFIX;

interface RecaptionEntry {
  status?: string;
  proposal?: string;
  original?: string | null;
  touched?: boolean;
  edited_at_step?: number;
  target?: { kind: string; path: string };
  history?: { caption: string | null; source: string; score: number | null }[];
  attempts?: number;
}
export interface RecaptionState {
  version: number;
  items: Record<string, RecaptionEntry>;
  reset_seq: number;
  resets: [number, string][];
}

interface CaptionRow { path: string; kind: string; caption_path: string }

/** For runs from before the trainer recorded caption locations: find the image's dataset in
 * the job config and mirror FileItemDTO's sidecar rule (<image stem><caption_ext>). JSON
 * datasets keep their captions in the JSON file, which this screen does not edit. */
export function fallbackCaptionTarget(imagePath: string, jobConfig: string): CaptionRow | null {
  let datasets: Record<string, unknown>[] = [];
  try {
    datasets = JSON.parse(jobConfig)?.config?.process?.[0]?.datasets ?? [];
  } catch {
    return null;
  }
  const image = path.resolve(imagePath);
  for (const dataset of datasets) {
    const source = dataset.dataset_path ?? dataset.folder_path;
    if (typeof source !== 'string' || !source) continue;
    const root = path.resolve(source);
    if (!image.startsWith(root + path.sep)) continue;
    if (/\.json$/i.test(root)) return { path: imagePath, kind: 'json', caption_path: root };
    let ext = String(dataset.caption_type ?? dataset.caption_ext ?? '.txt').trim() || '.txt';
    if (!ext.startsWith('.')) ext = '.' + ext;
    if (/[\\/]/.test(ext)) return null;
    return { path: imagePath, kind: 'sidecar', caption_path: imagePath.replace(/\.[^/.\\]+$/, '') + ext };
  }
  return null;
}

async function captionInfo(
  imagePath: string, target: CaptionRow | undefined, entry: RecaptionEntry | undefined, writable: boolean,
): Promise<CaptionInfo> {
  const proposal = entry?.status === 'proposed'
    ? (await readText(proposalPath(imagePath))) ?? entry.proposal ?? null
    : null;
  const original = entry?.touched ? entry.original ?? '' : null;
  const base = { proposal, original, editedAtStep: entry?.edited_at_step ?? null };
  if (!target) {
    return { ...base, editable: false, current: null, reason: 'The trainer has not recorded where this caption lives yet.' };
  }
  if (target.kind !== 'sidecar') {
    return { ...base, editable: false, current: null, reason: 'This caption is stored in a dataset JSON file. Edit it there.' };
  }
  const current = await readText(target.caption_path);
  if (!writable) {
    return { ...base, editable: false, current, reason: 'Stop the job to edit captions.' };
  }
  return { ...base, editable: true, current };
}

async function tableNames(all: ReturnType<typeof open>['all']) {
  const rows = await all<{ name: string }>("SELECT name FROM sqlite_master WHERE type = 'table'");
  return new Set(rows.map(row => row.name));
}

async function columnNames(all: ReturnType<typeof open>['all'], table: string) {
  const rows = await all<{ name: string }>(`PRAGMA table_info(${table})`);
  return new Set(rows.map(row => row.name));
}

async function readSpikes(all: ReturnType<typeof open>['all'], threshold: number, offset: number) {
  const tables = await tableNames(all);
  if (!tables.has('training_examples')) return { rows: [], hasMore: false, weighted: false, hasExamples: false };
  const columns = await columnNames(all, 'training_examples');
  const hasRaw = columns.has('raw_loss');
  const loss = hasRaw ? 'COALESCE(raw_loss, visual_loss)' : 'visual_loss';
  // Older rows have only the scheduler's raw timestep: scale it by the largest one seen.
  const tNorm = columns.has('t_norm')
    ? 'COALESCE(t_norm, timestep / NULLIF((SELECT MAX(timestep) FROM training_examples), 0))'
    : 'timestep / NULLIF((SELECT MAX(timestep) FROM training_examples), 0)';
  const res = columns.has('resolution') ? 'COALESCE(resolution, 0)' : '0';
  const extra = ['caption', 'timestep', 'crop_x', 'crop_y', 'crop_width', 'crop_height', 'flip_x', 'flip_y',
    'resize_width', 'resize_height'].filter(c => columns.has(c));
  const rows = await all<Record<string, number | string | null>>(`
    WITH ex AS (
      SELECT step, item, path, ${loss} AS loss, ${tNorm} AS t,
        MIN(39, MAX(0, CAST(COALESCE(${tNorm}, 0) * 40 AS INTEGER))) AS b, ${res} AS res
        ${extra.length ? ', ' + extra.join(', ') : ''}
      FROM training_examples WHERE ${loss} IS NOT NULL
    ), bucket AS (
      SELECT b, res, AVG(loss) AS mean, COUNT(*) AS n FROM ex GROUP BY b, res
    ), samples AS (
      SELECT path, COUNT(*) AS n FROM ex GROUP BY path
    ), spike AS (
      SELECT ex.*, bucket.mean AS baseline, ex.loss / bucket.mean AS ratio,
        ROW_NUMBER() OVER (PARTITION BY ex.path ORDER BY ex.loss / bucket.mean DESC, ex.step DESC) AS rn,
        COUNT(*) OVER (PARTITION BY ex.path) AS spikes,
        MAX(ex.step) OVER (PARTITION BY ex.path) AS last_step,
        AVG(ex.t) OVER (PARTITION BY ex.path) AS mean_t
      FROM ex JOIN bucket ON bucket.b = ex.b AND bucket.res = ex.res
      WHERE bucket.n >= 20 AND bucket.mean > 0 AND ex.loss > bucket.mean * ?
    )
    SELECT spike.*, samples.n AS samples FROM spike JOIN samples USING (path)
    WHERE rn = 1
    ORDER BY spikes DESC, ratio DESC, path ASC
    LIMIT ? OFFSET ?
  `, [threshold, spikePageSize + 1, offset]);
  const hasExamples = rows.length > 0 || (await all('SELECT 1 FROM training_examples LIMIT 1')).length > 0;
  const weighted = !hasRaw || (await all('SELECT 1 FROM training_examples WHERE raw_loss IS NOT NULL LIMIT 1')).length === 0;
  return {
    rows: rows.slice(0, spikePageSize).map(row => ({
      path: String(row.path),
      spikes: Number(row.spikes),
      samples: Number(row.samples),
      worstRatio: Number(row.ratio),
      lastStep: Number(row.last_step),
      meanTimestep: row.mean_t == null ? null : Number(row.mean_t),
      worst: row,
    })),
    hasMore: rows.length > spikePageSize,
    weighted,
    hasExamples,
  };
}

interface WatchState {
  verdicts?: Record<string, Verdict>;
  mult?: Record<string, number>;
  stuck_epochs?: Record<string, number>;
  confirmed_stuck?: string[];
  per_key_epoch_residual?: Record<string, number>;
}

export async function readTriage(options: {
  dbFile: string; saveRoot: string; flags: TrainFlags; writable: boolean; threshold: number; offset: number;
  jobConfig?: string;
}): Promise<Triage> {
  const { dbFile, saveRoot, flags, writable, threshold, offset, jobConfig = '{}' } = options;
  const empty: Triage = {
    adaptive: {
      state: flags.enabled ? 'warming_up' : 'off', source: null, mode: null, window: null, step: null,
      windowSteps: flags.windowSteps, images: 0, counts: {}, resolutionAvgs: {},
    },
    attention: [],
    spikes: { rows: [], hasMore: false, weighted: false, hasExamples: false },
  };
  const recaption = await readJson<RecaptionState>(path.join(saveRoot, 'recaption_state.json'));
  let db: ReturnType<typeof open> | null = null;
  try {
    await fs.access(dbFile);
    db = open(dbFile);
  } catch {
    db = null;
  }
  try {
    const tables = db ? await tableNames(db.all) : new Set<string>();
    const captions = new Map<string, CaptionRow>();
    if (db && tables.has('image_captions')) {
      for (const row of await db.all<CaptionRow>('SELECT path, kind, caption_path FROM image_captions')) {
        captions.set(row.path, row);
      }
    }

    let latest: { window: number; step: number; mode: AdaptiveMode; images: number; resolution_avgs: string | null } | undefined;
    if (db && tables.has('adaptive_lr_windows')) {
      // windows with no verdicts are warm-up windows, not "everything is healthy"
      latest = (await db.all<NonNullable<typeof latest>>(
        `SELECT window, step, mode, images, resolution_avgs FROM adaptive_lr_windows
         WHERE images > 0 ORDER BY window DESC LIMIT 1`))[0];
    }

    type Row = { path: string; verdict: Verdict; multiplier: number; residual: number | null; rank: number | null;
      improving: number | null; windows_seen: number | null; stuck_windows: number | null };
    let rows: Row[] = [];
    const trend = new Map<string, { window: number; residual: number }[]>();
    let adaptive = empty.adaptive;

    if (db && latest) {
      rows = await db.all<Row>(
        `SELECT path, verdict, multiplier, residual, rank, improving, windows_seen, stuck_windows
         FROM image_verdicts WHERE window = ?`, [latest.window]);
      const flagged = rows.filter(row => ORDER.includes(row.verdict)).map(row => row.path);
      if (flagged.length) {
        const history = await db.all<{ path: string; window: number; residual: number }>(
          `SELECT path, window, residual FROM image_verdicts
           WHERE residual IS NOT NULL AND path IN (${flagged.map(() => '?').join(',')}) ORDER BY window`, flagged);
        for (const point of history) {
          if (!trend.has(point.path)) trend.set(point.path, []);
          trend.get(point.path)!.push({ window: point.window, residual: point.residual });
        }
      }
      let resolutionAvgs: Record<string, number> = {};
      try {
        resolutionAvgs = JSON.parse(latest.resolution_avgs ?? '{}');
      } catch {
        resolutionAvgs = {};
      }
      adaptive = { ...adaptive, state: 'ready', source: 'log', mode: latest.mode, window: latest.window,
        step: latest.step, images: rows.length, resolutionAvgs };
    } else if (flags.enabled) {
      // Runs from before the trainer logged windows: the checkpoint sidecar has the verdicts.
      const state = await readJson<WatchState>(path.join(saveRoot, 'loss_watch_state.json'));
      const verdicts = state?.verdicts ?? {};
      const keys = Object.keys(verdicts);
      if (state && keys.length) {
        const byKey = new Map<string, { window: number; residual: number }[]>();
        for (const [flat, residual] of Object.entries(state.per_key_epoch_residual ?? {})) {
          const cut = flat.lastIndexOf('\x1f');
          const key = flat.slice(0, cut);
          if (!byKey.has(key)) byKey.set(key, []);
          byKey.get(key)!.push({ window: Number(flat.slice(cut + 1)), residual });
        }
        let window = 0;
        for (const [key, points] of byKey) {
          points.sort((a, b) => a.window - b.window);
          trend.set(key, points);
          window = Math.max(window, points.at(-1)?.window ?? 0);
        }
        const stuck = new Set(state.confirmed_stuck ?? []);
        rows = keys.map(key => {
          const points = trend.get(key) ?? [];
          return {
            path: key, verdict: verdicts[key], multiplier: state.mult?.[key] ?? 1,
            residual: points.at(-1)?.residual ?? null, rank: null, improving: null,
            windows_seen: points.length || null, stuck_windows: stuck.has(key) ? state.stuck_epochs?.[key] ?? null : 0,
          };
        });
        adaptive = { ...adaptive, state: 'ready', source: 'checkpoint',
          mode: flags.statsOnly ? 'stats_only' : flags.mode, window: window || null, images: rows.length };
      }
    }

    const counts: Partial<Record<Verdict, number>> = {};
    for (const row of rows) counts[row.verdict] = (counts[row.verdict] ?? 0) + 1;
    adaptive.counts = counts;

    const flaggedRows = rows
      .filter(row => ORDER.includes(row.verdict))
      .sort((a, b) => ORDER.indexOf(a.verdict) - ORDER.indexOf(b.verdict)
        || (b.stuck_windows ?? 0) - (a.stuck_windows ?? 0) || (b.residual ?? 0) - (a.residual ?? 0));
    const attention = await Promise.all(flaggedRows.map(async row => ({
      path: row.path,
      verdict: row.verdict,
      multiplier: row.multiplier,
      residual: row.residual,
      rank: row.rank,
      improving: row.improving == null ? null : Boolean(row.improving),
      windowsSeen: row.windows_seen,
      stuckWindows: row.stuck_windows,
      trend: trend.get(row.path) ?? [],
      caption: await captionInfo(row.path, captions.get(row.path) ?? fallbackCaptionTarget(row.path, jobConfig) ?? undefined,
        recaption?.items?.[row.path], writable),
    })));

    const spikes = db ? await readSpikes(db.all, threshold, offset) : empty.spikes;
    return { adaptive, attention, spikes };
  } finally {
    await db?.close();
  }
}

// ---- caption writes ---------------------------------------------------------------------

async function atomicWrite(filename: string, text: string) {
  const temporary = `${filename}.${Math.random().toString(16).slice(2, 10)}.tmp`;
  await fs.writeFile(temporary, text, 'utf8');
  await fs.rename(temporary, filename);
}

/** Where this image's caption lives. Only images this job's trainer recorded can be edited:
 * either a caption location it logged, or (older runs) an image in its adaptive-lr state
 * resolved through the job's dataset config. That confines writes to the job's own dataset. */
export async function captionTarget(
  dbFile: string, imagePath: string, saveRoot: string, jobConfig: string,
): Promise<CaptionRow | null> {
  let known = false;
  try {
    await fs.access(dbFile);
    const db = open(dbFile);
    try {
      const tables = await tableNames(db.all);
      if (tables.has('image_captions')) {
        const row = (await db.all<CaptionRow>(
          'SELECT path, kind, caption_path FROM image_captions WHERE path = ?', [imagePath]))[0];
        if (row) return row;
      }
      if (tables.has('image_verdicts')) {
        known = (await db.all('SELECT 1 FROM image_verdicts WHERE path = ? LIMIT 1', [imagePath])).length > 0;
      }
    } finally {
      await db.close();
    }
  } catch {
    // no loss log: fall through to the checkpoint sidecar
  }
  if (!known) {
    const state = await readJson<WatchState>(path.join(saveRoot, 'loss_watch_state.json'));
    known = Boolean(state?.verdicts && Object.hasOwn(state.verdicts, imagePath));
  }
  return known ? fallbackCaptionTarget(imagePath, jobConfig) : null;
}

/** Write a caption the way toolkit/recaption.py does (keeping <caption>.orig on the first
 * change), record it in recaption_state.json so `revert` still restores the original, and
 * append a reset so the resumed run judges the image from scratch instead of by the old
 * caption's loss history. Call only while the job is not running. */
export async function writeCaption(options: {
  saveRoot: string; imagePath: string; target: CaptionRow; caption: string; step: number; source: string;
}) {
  const { saveRoot, imagePath, target, caption, step, source } = options;
  const captionPath = target.caption_path;
  const stem = imagePath.replace(/\.[^/.\\]+$/, '');
  // The recorded sidecar is always <image stem><caption ext>; refuse anything else.
  if (target.kind !== 'sidecar' || !captionPath.startsWith(stem + '.') || /[\\/]/.test(captionPath.slice(stem.length))) {
    throw new Error('unsupported caption location');
  }
  const previous = await readText(captionPath);
  const backup = captionPath + '.orig';
  if (previous != null) {
    try {
      await fs.copyFile(captionPath, backup, fs.constants.COPYFILE_EXCL);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
    }
  }
  await atomicWrite(captionPath, caption);

  const statePath = path.join(saveRoot, 'recaption_state.json');
  const state: RecaptionState = (await readJson<RecaptionState>(statePath)) ?? { version: 1, items: {}, reset_seq: 0, resets: [] };
  state.items ??= {};
  state.resets ??= [];
  const entry: RecaptionEntry = state.items[imagePath] ?? {
    status: 'manual', attempts: 0, target: { kind: 'sidecar', path: captionPath }, original: previous,
    touched: false, history: [{ caption: previous, source: 'original', score: null }],
  };
  entry.touched = true;
  entry.status = 'manual';
  entry.edited_at_step = step;
  delete entry.proposal;
  entry.history = [...(entry.history ?? []), { caption, source, score: null }];
  state.items[imagePath] = entry;
  state.reset_seq = Math.max(Number(state.reset_seq) || 0, ...state.resets.map(([seq]) => seq)) + 1;
  state.resets.push([state.reset_seq, imagePath]);
  await atomicWrite(statePath, JSON.stringify(state, null, 2));

  try {
    await fs.unlink(proposalPath(imagePath));
  } catch {
    // no proposal file
  }
}
