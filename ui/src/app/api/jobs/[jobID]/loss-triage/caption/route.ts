import { NextResponse } from 'next/server';
import path from 'node:path';
import { captionTarget, writeCaption } from '@/server/lossTriage';
import { jobFolder, liveStatuses } from '@/server/lossTriageJob';

export const runtime = 'nodejs';

export async function POST(request: Request, { params }: { params: Promise<{ jobID: string }> }) {
  const { jobID } = await params;
  const found = await jobFolder(jobID);
  if (found.error) return found.error;
  const { job, folder } = found;
  if (liveStatuses.includes(job.status)) {
    return NextResponse.json({ error: 'Stop the job before editing captions.' }, { status: 409 });
  }

  let body: { path?: unknown; caption?: unknown; source?: unknown };
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: 'Invalid request' }, { status: 400 });
  }
  if (typeof body.path !== 'string' || typeof body.caption !== 'string') {
    return NextResponse.json({ error: 'Invalid request' }, { status: 400 });
  }
  const caption = body.caption.trim();
  if (!caption) return NextResponse.json({ error: 'The caption is empty.' }, { status: 400 });
  const source = ['loss report', 'accepted proposal', 'restored original'].includes(String(body.source))
    ? String(body.source) : 'loss report';

  const target = await captionTarget(path.join(folder, 'loss_log.db'), body.path, folder, job.job_config);
  if (!target) {
    return NextResponse.json({ error: 'This image is not part of the job.' }, { status: 404 });
  }
  if (target.kind !== 'sidecar') {
    return NextResponse.json({ error: 'This caption is stored in a dataset JSON file. Edit it there.' }, { status: 409 });
  }
  try {
    await writeCaption({ saveRoot: folder, imagePath: body.path, target, caption, step: job.step, source });
    return NextResponse.json({ ok: true });
  } catch (error) {
    console.error('Error writing caption:', error);
    return NextResponse.json({ error: 'Could not write the caption.' }, { status: 500 });
  }
}
