import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import sqlite3 from 'sqlite3';
import { captionTarget, fallbackCaptionTarget, readTriage, trainFlags, writeCaption } from '../src/server/lossTriage';

async function fixture() {
  const temporaryRoot = path.resolve('..', 'temp');
  await fs.mkdir(temporaryRoot, { recursive: true });
  const folder = await fs.mkdtemp(path.join(temporaryRoot, 'loss-triage-test-'));
  const dataset = path.join(folder, 'dataset');
  await fs.mkdir(dataset);
  const image = path.join(dataset, 'bad.png');
  await fs.writeFile(image, '');
  await fs.writeFile(path.join(dataset, 'bad.txt'), 'a dog');
  const dbFile = path.join(folder, 'loss_log.db');
  const db = new sqlite3.Database(dbFile);
  const exec = (sql: string) => new Promise<void>((resolve, reject) => db.exec(sql, e => (e ? reject(e) : resolve())));
  const close = () => new Promise<void>((resolve, reject) => db.close(e => (e ? reject(e) : resolve())));
  return { folder, dataset, image, dbFile, exec, close };
}

const flagsOn = trainFlags(JSON.stringify({ config: { process: [{ train: { per_image_adaptive_lr: true } }] } }));

test('triage groups the latest window, keeps the trend, and corrects spikes for timestep', async () => {
  const f = await fixture();
  const image = f.image.replace(/'/g, "''");
  try {
    await f.exec(`
      CREATE TABLE training_examples (step INTEGER, item INTEGER, path TEXT, caption TEXT, timestep REAL,
        visual_loss REAL, raw_loss REAL, t_norm REAL, resolution INTEGER);
      -- 30 high-noise samples at loss 1.0 and 30 low-noise at 0.1 from ok.png
      WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 30)
      INSERT INTO training_examples SELECT i, 0, 'ok.png', 'c', 950, 1, 1.0, 0.95, 512 FROM n
      UNION ALL SELECT i, 1, 'ok.png', 'c', 50, 0.1, 0.1, 0.05, 512 FROM n;
      -- bad.png: 0.5 at low noise is 5x its bucket; 2.0 at high noise is only 2x
      INSERT INTO training_examples VALUES (31, 0, '${image}', 'a dog', 50, 0.05, 0.5, 0.05, 512),
        (32, 0, '${image}', 'a dog', 950, 1, 2.0, 0.95, 512);
      CREATE TABLE adaptive_lr_windows (window INTEGER PRIMARY KEY, step INTEGER, mode TEXT, images INTEGER, resolution_avgs TEXT);
      CREATE TABLE image_verdicts (window INTEGER, step INTEGER, path TEXT, verdict TEXT, multiplier REAL, residual REAL,
        rank REAL, improving INTEGER, windows_seen INTEGER, stuck_windows INTEGER);
      CREATE TABLE image_captions (path TEXT PRIMARY KEY, kind TEXT, caption_path TEXT, json_key TEXT, json_field TEXT);
      INSERT INTO adaptive_lr_windows VALUES (1, 10, 'loss', 2, '{}'), (2, 20, 'loss', 2, '{"512": 0.1, "1024": 0.2}');
      INSERT INTO image_verdicts VALUES
        (1, 10, '${image}', 'normal', 1, 0.3, 0.9, 0, 1, 0),
        (2, 20, '${image}', 'stuck', 0.5, 0.4, 1, 0, 2, 1),
        (2, 20, 'ok.png', 'healthy', 1.1, -0.1, 0.2, 0, 2, 0);
      INSERT INTO image_captions VALUES ('${image}', 'sidecar', '${path.join(f.dataset, 'bad.txt').replace(/'/g, "''")}', NULL, NULL);
    `);
    const triage = await readTriage({ dbFile: f.dbFile, saveRoot: f.folder, flags: flagsOn, writable: true, threshold: 3, offset: 0 });
    assert.equal(triage.adaptive.state, 'ready');
    assert.equal(triage.adaptive.window, 2);
    assert.deepEqual(triage.adaptive.counts, { stuck: 1, healthy: 1 });
    assert.equal(triage.attention.length, 1);
    const [bad] = triage.attention;
    assert.equal(bad.verdict, 'stuck');
    assert.deepEqual(bad.trend.map(p => p.window), [1, 2]);
    assert.equal(bad.caption.current, 'a dog');
    assert.equal(bad.caption.editable, true);
    // only the low-noise sample clears 3x its own bucket's mean
    assert.equal(triage.spikes.rows.length, 1);
    assert.equal(triage.spikes.rows[0].spikes, 1);
    assert.equal(triage.spikes.rows[0].samples, 2);
    assert.equal(triage.spikes.weighted, false);

    const locked = await readTriage({ dbFile: f.dbFile, saveRoot: f.folder, flags: flagsOn, writable: false, threshold: 3, offset: 0 });
    assert.equal(locked.attention[0].caption.editable, false);
  } finally {
    await f.close();
    await fs.rm(f.folder, { recursive: true, force: true });
  }
});

test('runs without logged windows fall back to the checkpoint sidecar, or report their state', async () => {
  const f = await fixture();
  try {
    await f.exec('CREATE TABLE steps (step INTEGER PRIMARY KEY)');
    const off = await readTriage({ dbFile: f.dbFile, saveRoot: f.folder, flags: trainFlags('{}'), writable: true, threshold: 3, offset: 0 });
    assert.equal(off.adaptive.state, 'off');
    assert.equal(off.spikes.hasExamples, false);
    const warm = await readTriage({ dbFile: f.dbFile, saveRoot: f.folder, flags: flagsOn, writable: true, threshold: 3, offset: 0 });
    assert.equal(warm.adaptive.state, 'warming_up');

    await fs.writeFile(path.join(f.folder, 'loss_watch_state.json'), JSON.stringify({
      verdicts: { [f.image]: 'stuck', 'ok.png': 'normal' }, mult: { [f.image]: 0.25 },
      confirmed_stuck: [f.image], stuck_epochs: { [f.image]: 3 },
      per_key_epoch_residual: { [`${f.image}\x1f3`]: 0.5, [`${f.image}\x1f4`]: 0.6 },
    }));
    const restored = await readTriage({ dbFile: f.dbFile, saveRoot: f.folder, flags: flagsOn, writable: true, threshold: 3, offset: 0 });
    assert.equal(restored.adaptive.source, 'checkpoint');
    assert.equal(restored.adaptive.window, 4);
    assert.equal(restored.attention[0].multiplier, 0.25);
    assert.equal(restored.attention[0].stuckWindows, 3);
    assert.equal(restored.attention[0].caption.editable, false); // no recorded caption location

    // older runs: the job's dataset config says where the sidecar is
    const jobConfig = JSON.stringify({ config: { process: [{ datasets: [{ folder_path: f.dataset, caption_ext: 'txt' }] }] } });
    const withConfig = await readTriage({ dbFile: f.dbFile, saveRoot: f.folder, flags: flagsOn, writable: true,
      threshold: 3, offset: 0, jobConfig });
    assert.equal(withConfig.attention[0].caption.editable, true);
    assert.equal(withConfig.attention[0].caption.current, 'a dog');
    assert.deepEqual(await captionTarget(f.dbFile, f.image, f.folder, jobConfig),
      { path: f.image, kind: 'sidecar', caption_path: path.join(f.dataset, 'bad.txt') });
    // an image this job never tracked can't be edited through it
    assert.equal(await captionTarget(f.dbFile, path.join(f.dataset, 'other.png'), f.folder, jobConfig), null);
    const jsonConfig = JSON.stringify({ config: { process: [{ datasets: [{ dataset_path: path.join(f.dataset, 'captions.json') }] }] } });
    assert.equal(fallbackCaptionTarget(path.join(f.dataset, 'captions.json', 'x.png'), jsonConfig)?.kind, 'json');
  } finally {
    await f.close();
    await fs.rm(f.folder, { recursive: true, force: true });
  }
});

test('a caption saved from the report keeps the original and queues a watcher reset', async () => {
  const f = await fixture();
  try {
    const captionPath = path.join(f.dataset, 'bad.txt');
    await fs.writeFile(f.image.replace(/\.png$/, '.recaption_proposal.txt'), 'a cat');
    const target = { path: f.image, kind: 'sidecar', caption_path: captionPath };
    await writeCaption({ saveRoot: f.folder, imagePath: f.image, target, caption: 'a cat', step: 40, source: 'accepted proposal' });
    await writeCaption({ saveRoot: f.folder, imagePath: f.image, target, caption: 'a grey cat', step: 41, source: 'loss report' });
    assert.equal(await fs.readFile(captionPath, 'utf8'), 'a grey cat');
    assert.equal(await fs.readFile(captionPath + '.orig', 'utf8'), 'a dog');
    const state = JSON.parse(await fs.readFile(path.join(f.folder, 'recaption_state.json'), 'utf8'));
    assert.deepEqual(state.resets, [[1, f.image], [2, f.image]]);
    assert.equal(state.reset_seq, 2);
    const entry = state.items[f.image];
    assert.equal(entry.status, 'manual');
    assert.equal(entry.touched, true);
    assert.equal(entry.original, 'a dog');
    assert.equal(entry.edited_at_step, 41);
    assert.deepEqual(entry.history.map((h: { source: string }) => h.source), ['original', 'accepted proposal', 'loss report']);
    await assert.rejects(fs.access(f.image.replace(/\.png$/, '.recaption_proposal.txt')));
    await assert.rejects(writeCaption({ saveRoot: f.folder, imagePath: f.image,
      target: { ...target, caption_path: path.join(f.folder, 'elsewhere.txt') }, caption: 'x', step: 1, source: 'loss report' }));
  } finally {
    await f.close();
    await fs.rm(f.folder, { recursive: true, force: true });
  }
});
