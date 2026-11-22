import { NextResponse } from 'next/server';
import fs from 'node:fs/promises';
import path from 'node:path';
import prisma from '@/server/prisma';
import { getDatasetsRoot } from '@/server/settings';
import { cached } from '@/server/apiCache';

const imageExtensions = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif']);

async function firstImage(folder: string): Promise<string | null> {
  const entries = await fs.readdir(folder, { withFileTypes: true });
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (entry.name.startsWith('.') || entry.name === '_controls' ||
      (entry.isDirectory() && /^_.*_cache$/.test(entry.name))) continue;
    const file = path.join(folder, entry.name);
    if (entry.isFile() && imageExtensions.has(path.extname(file).toLowerCase())) return file;
    if (entry.isDirectory()) {
      const image = await firstImage(file);
      if (image) return image;
    }
  }
  return null;
}

export async function GET(_request: Request, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;
  const job = await prisma.job.findUnique({ where: { id: jobID }, select: { job_config: true, job_type: true } });
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  if (job.job_type !== 'train') return NextResponse.json({ image: null });

  const configuredRoot = path.resolve(await getDatasetsRoot());
  const root = await fs.realpath(configuredRoot).catch(() => null);
  if (!root) return NextResponse.json({ image: null });
  let datasets: unknown;
  try {
    datasets = JSON.parse(job.job_config)?.config?.process?.[0]?.datasets;
  } catch {
    return NextResponse.json({ image: null });
  }
  for (const dataset of Array.isArray(datasets) ? datasets : []) {
    const configuredPath = dataset?.dataset_path || dataset?.folder_path;
    if (typeof configuredPath !== 'string' || !configuredPath) continue;
    const folder = await fs.realpath(path.resolve(configuredRoot, configuredPath)).catch(() => null);
    if (!folder) continue;
    const relative = path.relative(root, folder);
    if (!relative || relative === '..' || relative.startsWith('..' + path.sep) || path.isAbsolute(relative)) continue;
    const image = await cached('dataset-thumbnail', () => firstImage(folder), 5000, folder).catch(() => null);
    if (image) return NextResponse.json({ image: path.join(configuredRoot, path.relative(root, image)) });
  }
  return NextResponse.json({ image: null });
}
