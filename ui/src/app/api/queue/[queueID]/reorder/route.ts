import { NextResponse } from 'next/server';
import prisma from '@/server/prisma';
import { invalidateCache } from '@/server/apiCache';
import { moveQueuedJob, type QueuedPosition } from '@/server/queueOrder';

function isPosition(value: unknown): value is QueuedPosition {
  if (!value || typeof value !== 'object') return false;
  const row = value as Partial<QueuedPosition>;
  return typeof row.id === 'string' && row.id.length > 0 && Number.isSafeInteger(row.queue_position);
}

class QueueChanged extends Error {}

export async function POST(request: Request, { params }: { params: Promise<{ queueID: string }> }) {
  const { queueID } = await params;
  const move = await request.json().catch(() => null);
  if (!isPosition(move?.source) || !isPosition(move?.target)) {
    return NextResponse.json({ error: 'Choose two queued jobs on the same GPU queue.' }, { status: 400 });
  }
  const { source, target } = move as { source: QueuedPosition; target: QueuedPosition };
  try {
    const updates = await prisma.$transaction(async transaction => {
      const where = { gpu_ids: queueID, status: 'queued' };
      const rows = await transaction.job.findMany({
        where,
        orderBy: [{ queue_position: 'asc' }, { id: 'asc' }],
        select: { id: true, queue_position: true },
      });
      const updates = moveQueuedJob(rows, source, target);
      if (updates === null) throw new QueueChanged();
      const positions = new Map(rows.map(row => [row.id, row.queue_position]));
      for (const row of updates) {
        const result = await transaction.job.updateMany({
          where: { ...where, id: row.id, queue_position: positions.get(row.id) },
          data: { queue_position: row.queue_position },
        });
        if (result.count !== 1) throw new QueueChanged();
      }
      return updates;
    });
    invalidateCache('jobs-active');
    return NextResponse.json({ updates });
  } catch (error) {
    const code = (error as { code?: string }).code;
    if (error instanceof QueueChanged || code === 'P2034' || code === 'P2028' || code === 'P1008') {
      invalidateCache('jobs-active');
      return NextResponse.json({ error: 'The queue changed. Refresh and try again.' }, { status: 409 });
    }
    console.error('Error reordering queue:', error);
    return NextResponse.json({ error: 'Could not reorder the queue.' }, { status: 500 });
  }
}
