import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import test from 'node:test';
import sqlite3 from 'sqlite3';
import { moveQueuedJob } from '../src/server/queueOrder';
import { readLossReport } from '../src/server/lossReport';

test('moving a queued job preserves the relative order of intervening jobs', () => {
  const rows = [
    { id: 'visible-a', queue_position: 1000 },
    { id: 'hidden-a', queue_position: 2000 },
    { id: 'hidden-b', queue_position: 3000 },
    { id: 'visible-b', queue_position: 4000 },
    { id: 'visible-c', queue_position: 5000 },
  ];
  assert.deepEqual(moveQueuedJob(rows, rows[0], rows[3]), [
    { id: 'hidden-a', queue_position: 1000 },
    { id: 'hidden-b', queue_position: 2000 },
    { id: 'visible-b', queue_position: 3000 },
    { id: 'visible-a', queue_position: 4000 },
  ]);
  assert.equal(moveQueuedJob(rows, { id: rows[0].id, queue_position: 2000 }, rows[3]), null);
  assert.equal(moveQueuedJob(rows.slice(1), rows[0], rows[3]), null);
});

test('moving a job resolves tied positions in deterministic queue order', () => {
  const rows = [
    { id: 'a', queue_position: 0 },
    { id: 'b', queue_position: 0 },
    { id: 'c', queue_position: 0 },
  ];
  assert.deepEqual(moveQueuedJob(rows, rows[2], rows[0]), [
    { id: 'c', queue_position: 1 },
    { id: 'a', queue_position: 2 },
    { id: 'b', queue_position: 3 },
  ]);
});

test('loss spikes use prior step averages and a legacy loss log opens as empty', async () => {
  const temporaryRoot = path.resolve('..', 'temp');
  await fs.mkdir(temporaryRoot, { recursive: true });
  const folder = await fs.mkdtemp(path.join(temporaryRoot, 'loss-report-test-'));
  const filename = path.join(folder, 'loss_log.db');
  const db = new sqlite3.Database(filename);
  const exec = (sql: string) => new Promise<void>((resolve, reject) => db.exec(sql, error => error ? reject(error) : resolve()));
  try {
    await exec("CREATE TABLE steps (step INTEGER PRIMARY KEY)");
    assert.deepEqual(await readLossReport(filename, 3, 0), { rows: [], hasMore: false, hasExamples: false });
    await exec(`
      CREATE TABLE training_examples (step INTEGER, item INTEGER, visual_loss REAL);
      WITH RECURSIVE steps(step) AS (
        SELECT 1 UNION ALL SELECT step + 1 FROM steps WHERE step < 20
      )
      INSERT INTO training_examples SELECT step, 0, 1 FROM steps;
      INSERT INTO training_examples VALUES (21, 0, 5), (21, 1, 1), (22, 0, 1);
    `);
    const report = await readLossReport(filename, 3, 0);
    assert.equal(report.rows.length, 1);
    assert.equal(report.rows[0].step, 21);
    assert.equal(report.rows[0].baseline, 1);
    assert.equal(report.rows[0].ratio, 5);
    assert.equal((await readLossReport(filename, 6, 0)).rows.length, 0);
  } finally {
    await new Promise<void>((resolve, reject) => db.close(error => error ? reject(error) : resolve()));
    // SQLite closes its journal on connection close, leaving only the fixture database.
    await fs.unlink(filename);
    await fs.rmdir(folder);
  }
});
