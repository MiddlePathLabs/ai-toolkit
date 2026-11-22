import prisma from '../prisma';

import { Job, Queue } from '@prisma/client';
import startJob from './startJob';
import { gpusUsedBy, overlaps, splitGpuIds } from '../companionGpu';

// Jobs waiting on a GPU held by another job's second-GPU companion; logged
// once per wait instead of every poll.
const waitingForCompanionGpu = new Set<string>();

export default async function processQueue() {
  const queues: Queue[] = await prisma.queue.findMany({
    orderBy: {
      id: 'asc',
    },
  });

  for (const queue of queues) {
    if (!queue.is_running) {
      // stop any running jobs first
      const runningJobs: Job[] = await prisma.job.findMany({
        where: {
          status: 'running',
          gpu_ids: queue.gpu_ids,
        },
      });

      for (const job of runningJobs) {
        console.log(`Stopping job ${job.id} on GPU(s) ${job.gpu_ids}`);
        await prisma.job.update({
          where: { id: job.id },
          data: {
            return_to_queue: true,
            info: 'Stopping job...',
          },
        });
      }
    }
    if (queue.is_running) {
      // a GPU is busy while any running job trains on it OR runs its
      // second-GPU companion on it
      const activeJobs: Job[] = await prisma.job.findMany({
        where: {
          status: { in: ['running', 'stopping'] },
        },
      });
      const queueGpus = splitGpuIds(queue.gpu_ids);
      const busy = activeJobs.some(job => job.gpu_ids === queue.gpu_ids || overlaps(gpusUsedBy(job), queueGpus));

      if (busy) {
        // already running, nothing to do
        continue; // skip to next queue
      } else {
        // find the next job in the queue
        const nextJob: Job | null = await prisma.job.findFirst({
          where: {
            status: 'queued',
            gpu_ids: queue.gpu_ids,
          },
          orderBy: [{ queue_position: 'asc' }, { id: 'asc' }],
        });
        if (nextJob) {
          // its companion GPU must be free too (no job training or helping there)
          const needed = gpusUsedBy(nextJob);
          const blocker = activeJobs.find(job => overlaps(gpusUsedBy(job), needed));
          if (blocker) {
            if (!waitingForCompanionGpu.has(nextJob.id)) {
              waitingForCompanionGpu.add(nextJob.id);
              console.log(
                `Job ${nextJob.id} waits: its second GPU is in use by job ${blocker.id} (GPU(s) ${[...gpusUsedBy(blocker)].join(',')})`,
              );
              await prisma.job.updateMany({
                where: { id: nextJob.id, status: 'queued' },
                data: { info: 'Waiting for the second GPU to be free' },
              });
            }
            continue;
          }
          waitingForCompanionGpu.delete(nextJob.id);
          console.log(`Starting job ${nextJob.id} on GPU(s) ${nextJob.gpu_ids}`);
          await startJob(nextJob.id, { expectedQueuePosition: nextJob.queue_position });
        } else {
          // no more jobs, stop the queue
          console.log(`No more jobs in queue for GPU(s) ${queue.gpu_ids}, stopping queue`);
          await prisma.queue.update({
            where: { id: queue.id },
            data: { is_running: false },
          });
        }
      }
    }
  }
}
