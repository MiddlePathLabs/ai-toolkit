// GET /api/identity-eval/status?jobId= -- worker liveness, live progress and
// results (complete or partial). The UI polls this while a run is active.
// ?subject=N (subjects mode) serves the per-subject v4 view of v5 results
// (subjectView mirror) so every panel consumer works unchanged. Results that
// are subjects-mode always resolve to a subject (see resolveSubjectId): a v5
// document has no pooled numbers, so it is never served raw.
import { NextRequest, NextResponse } from 'next/server';
import path from 'path';
import {
  getIdentityJobContext,
  parseSubjectParam,
  readJsonFile,
  readRunState,
  pidAlive,
  resolveSubjectId,
  type SelectionDocument,
} from '@/server/identityEval';
import { subjectView, type IdentityResultsV5, type IdentitySamplePick } from '@/utils/identityEval';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

export async function GET(request: NextRequest) {
  const jobId = request.nextUrl.searchParams.get('jobId');
  if (!jobId) return NextResponse.json({ error: 'jobId is required' }, { status: 400 });
  const context = await getIdentityJobContext(jobId);
  if (!context) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  const requested = parseSubjectParam(request.nextUrl.searchParams.get('subject'));

  const state = await readRunState(context.identityDir);
  const running = Boolean(state && pidAlive(state.pid));
  const [progress, rawResults, refs, selection] = await Promise.all([
    readJsonFile<Record<string, unknown>>(context.progressPath),
    readJsonFile<Record<string, unknown>>(context.resultsPath),
    readJsonFile<Record<string, unknown>>(context.refsPath),
    readJsonFile<Record<string, unknown>>(path.join(context.identityDir, 'selection.json')),
  ]);
  const subject = resolveSubjectId(requested, rawResults, selection as SelectionDocument | null);
  let results = rawResults;
  if (subject !== null && rawResults) {
    const picks = ((selection as { sample_picks?: Record<string, IdentitySamplePick> } | null)?.sample_picks) ?? {};
    results = subjectView(rawResults as unknown as IdentityResultsV5, subject, picks) as unknown as Record<string, unknown>;
  }
  return NextResponse.json({
    running,
    state,
    progress,
    results,
    subject,
    models: (refs as { models?: unknown } | null)?.models ?? null,
    selection: selection ?? { version: 1, training_refs: {}, external_refs: {} },
  });
}
