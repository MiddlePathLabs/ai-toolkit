import { NextRequest, NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import { validateStoredConfigBeforeMutation } from '@/server/admission';
import { isJobActive } from '@/server/jobActivity';

const activeJobConflict = () =>
  NextResponse.json({ error: 'This job is already running or stopping.', code: 'job_running' }, { status: 409 });

export async function GET(request: NextRequest, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;

  const job = await prisma.job.findUnique({
    where: { id: jobID },
  });

  if (!job) {
    return NextResponse.json({ error: 'Job not found' }, { status: 404 });
  }
  if (isJobActive(job)) return activeJobConflict();

  const failure = await validateStoredConfigBeforeMutation(job.job_config, { source: 'api' });
  if (failure) return NextResponse.json(failure.body, { status: failure.status });

  // get highest queue position
  const highestQueuePosition = await prisma.job.aggregate({
    _max: {
      queue_position: true,
    },
  });
  const newQueuePosition = (highestQueuePosition._max.queue_position || 0) + 1000;

  // make sure the queue is running
  const queue = await prisma.queue.findFirst({
    where: {
      gpu_ids: job.gpu_ids,
    },
  });

  // if queue doesn't exist, create it
  if (!queue) {
    await prisma.queue.create({
      data: {
        gpu_ids: job.gpu_ids,
        is_running: false,
      },
    });
  }

  const queued = await prisma.job.updateMany({
    where: { id: jobID, status: job.status, pid: job.pid },
    data: {
      queue_position: newQueuePosition,
      status: 'queued',
      pid: null,
      stop: false,
      return_to_queue: false,
      stop_after_save: false,
      info: 'Job queued',
    },
  });
  if (queued.count === 0) return activeJobConflict();

  // Return the response immediately
  return NextResponse.json(job);
}
