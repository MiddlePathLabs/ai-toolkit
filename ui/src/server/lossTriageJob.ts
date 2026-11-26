import { NextResponse } from 'next/server';
import path from 'node:path';
import prisma from '@/server/prisma';
import { getTrainingFolder } from '@/server/settings';

// A job that may still be reading captions; caption edits wait until it has stopped.
export const liveStatuses = ['running', 'stopping', 'queued'];

export async function jobFolder(jobID: string) {
  const job = await prisma.job.findUnique({
    where: { id: jobID }, select: { name: true, status: true, job_config: true, step: true },
  });
  if (!job) return { error: NextResponse.json({ error: 'Job not found' }, { status: 404 }) };
  const root = path.resolve(await getTrainingFolder());
  const folder = path.resolve(root, job.name);
  if (path.dirname(folder) !== root) {
    return { error: NextResponse.json({ error: 'Invalid job directory' }, { status: 400 }) };
  }
  return { job, folder };
}
