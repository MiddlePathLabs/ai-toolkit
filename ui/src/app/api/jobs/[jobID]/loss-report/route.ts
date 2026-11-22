import { NextResponse } from 'next/server';
import fs from 'node:fs/promises';
import path from 'node:path';
import prisma from '@/server/prisma';
import { getTrainingFolder } from '@/server/settings';
import { lossReportPageSize, readLossReport } from '@/server/lossReport';

export const runtime = 'nodejs';

export async function GET(request: Request, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;
  const job = await prisma.job.findUnique({ where: { id: jobID }, select: { name: true } });
  if (!job) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  const search = new URL(request.url).searchParams;
  const threshold = Number(search.get('threshold') ?? 3);
  const page = Number(search.get('page') ?? 0);
  const offset = page * lossReportPageSize;
  if (!Number.isFinite(threshold) || threshold < 1 || !Number.isSafeInteger(offset) || page < 0 || !Number.isInteger(page)) {
    return NextResponse.json({ error: 'Invalid loss threshold or page' }, { status: 400 });
  }

  const root = path.resolve(await getTrainingFolder());
  const folder = path.resolve(root, job.name);
  if (path.dirname(folder) !== root) {
    return NextResponse.json({ error: 'Invalid job directory' }, { status: 400 });
  }
  const filename = path.join(folder, 'loss_log.db');
  try {
    await fs.access(filename);
    return NextResponse.json(await readLossReport(filename, threshold, offset), {
      headers: { 'Cache-Control': 'no-store' },
    });
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
      return NextResponse.json({ rows: [], hasMore: false, hasExamples: false });
    }
    console.error('Error reading loss report:', error);
    return NextResponse.json({ error: 'Could not read the loss report' }, { status: 500 });
  }
}
