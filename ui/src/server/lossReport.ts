import sqlite3 from 'sqlite3';

export interface LossExample {
  step: number;
  item: number;
  path: string;
  caption: string | null;
  timestep: number | null;
  visual_loss: number;
  crop_x: number | null;
  crop_y: number | null;
  crop_width: number | null;
  crop_height: number | null;
  flip_x: number;
  flip_y: number;
  resize_width?: number | null;
  resize_height?: number | null;
  baseline: number;
  ratio: number | null;
}

export const lossReportPageSize = 50;

export async function readLossReport(filename: string, threshold: number, offset: number) {
  const db = new sqlite3.Database(filename, sqlite3.OPEN_READONLY);
  db.configure('busyTimeout', 5000);
  function all<T>(sql: string, args: number[] = []) {
    return new Promise<T[]>((resolve, reject) =>
      db.all(sql, args, (error, rows) => error ? reject(error) : resolve(rows as T[])),
    );
  }
  try {
    const tables = await all("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'training_examples'");
    if (!tables.length) return { rows: [], hasMore: false, hasExamples: false };

    const examples = await all<LossExample>(`
      WITH step_loss AS (
        SELECT step, AVG(visual_loss) AS loss FROM training_examples
        WHERE visual_loss IS NOT NULL GROUP BY step
      ), history AS (
        SELECT step, AVG(loss) OVER prior AS baseline, COUNT(*) OVER prior AS n
        FROM step_loss
        WINDOW prior AS (ORDER BY step ROWS BETWEEN 100 PRECEDING AND 1 PRECEDING)
      )
      SELECT e.*, h.baseline, e.visual_loss / NULLIF(h.baseline, 0) AS ratio
      FROM training_examples e JOIN history h ON e.step = h.step
      WHERE h.n >= 20 AND e.visual_loss > h.baseline * ?
      ORDER BY (h.baseline = 0) DESC, ratio DESC, e.step DESC, e.item ASC
      LIMIT ? OFFSET ?
    `, [threshold, lossReportPageSize + 1, offset]);
    const hasExamples = examples.length > 0 || (await all('SELECT 1 FROM training_examples LIMIT 1')).length > 0;
    return { rows: examples.slice(0, lossReportPageSize), hasMore: examples.length > lossReportPageSize, hasExamples };
  } finally {
    await new Promise<void>((resolve, reject) => db.close(error => error ? reject(error) : resolve()));
  }
}
