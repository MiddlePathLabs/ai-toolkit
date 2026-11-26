import { NextResponse } from 'next/server';
import path from 'node:path';
import { readTriage, spikePageSize, trainFlags } from '@/server/lossTriage';
import { jobFolder, liveStatuses } from '@/server/lossTriageJob';

export const runtime = 'nodejs';

export async function GET(request: Request, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;
  const found = await jobFolder(jobID);
  if (found.error) return found.error;
  const { job, folder } = found;

  const search = new URL(request.url).searchParams;
  const threshold = Number(search.get('threshold') ?? 3);
  const page = Number(search.get('page') ?? 0);
  if (!Number.isFinite(threshold) || threshold < 1 || !Number.isInteger(page) || page < 0) {
    return NextResponse.json({ error: 'Invalid spike threshold or page' }, { status: 400 });
  }
  try {
    const triage = await readTriage({
      dbFile: path.join(folder, 'loss_log.db'),
      saveRoot: folder,
      flags: trainFlags(job.job_config),
      writable: !liveStatuses.includes(job.status),
      threshold,
      offset: page * spikePageSize,
      jobConfig: job.job_config,
    });
    return NextResponse.json({ ...triage, jobStatus: job.status, jobStep: job.step }, {
      headers: { 'Cache-Control': 'no-store' },
    });
  } catch (error) {
    console.error('Error reading loss triage:', error);
    return NextResponse.json({ error: 'Could not read the loss report' }, { status: 500 });
  }
}
