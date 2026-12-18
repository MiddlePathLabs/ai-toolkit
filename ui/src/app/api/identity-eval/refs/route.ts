// GET  /api/identity-eval/refs?jobId=  -- reference state (discovered refs,
//       per-image face status, models, saved selection). Runs discovery on
//       first open and when ?refresh=1; otherwise serves the cached refs.json.
// POST /api/identity-eval/refs        -- multipart: add external reference
//       images (content-addressed, deduped). JSON: save selection updates
//       (exclusions, face picks) or remove external refs; removal re-runs
//       discovery so statuses stay in sync.
import { NextRequest, NextResponse } from 'next/server';
import fsp from 'fs/promises';
import path from 'path';
import {
  confirmedSubjectIds,
  getIdentityJobContext,
  getIdentityModelsDir,
  mutateSelectionFile,
  readJsonFile,
  runIdentityWorker,
  writeJsonFile,
  sha256Hex,
  type IdentityJobContext,
  type SelectionDocument,
} from '@/server/identityEval';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';
export const maxDuration = 1200;

const REF_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp']);

async function runDiscovery(context: IdentityJobContext) {
  const modelsDir = await getIdentityModelsDir();
  const result = await runIdentityWorker([
    '--command', 'refs',
    '--job-name', context.job.name,
    '--output-root', context.trainingFolder,
    '--device-mode', 'cpu', // discovery is light and must never fight a training run
    '--models-dir', modelsDir,
  ]);
  if (!result.ok) {
    const message = result.timedOut
      ? 'reference discovery timed out'
      : `reference discovery failed: ${String(result.result ?? result.stderr).slice(0, 500)}`;
    return { error: message as string };
  }
  return { error: null };
}

async function loadState(context: IdentityJobContext) {
  const refs = await readJsonFile<Record<string, unknown>>(context.refsPath);
  const selection = await readJsonFile<Record<string, unknown>>(path.join(context.identityDir, 'selection.json'));
  // multi-subject proposal (written by discovery; absent until then)
  const subjectsProposal = await readJsonFile<Record<string, unknown>>(context.subjectsPath);
  return {
    refs,
    selection: selection ?? { version: 1, training_refs: {}, external_refs: {} },
    subjectsProposal,
  };
}

export async function GET(request: NextRequest) {
  const jobId = request.nextUrl.searchParams.get('jobId');
  const refresh = request.nextUrl.searchParams.get('refresh') === '1';
  if (!jobId) return NextResponse.json({ error: 'jobId is required' }, { status: 400 });
  const context = await getIdentityJobContext(jobId);
  if (!context) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  let state = await loadState(context);
  if (refresh || !state.refs) {
    const { error } = await runDiscovery(context);
    if (error) {
      // serve any previous state along with the error so the panel stays usable
      const previous = state.refs ? state : await loadState(context);
      return NextResponse.json({ error, ...previous }, { status: 500 });
    }
    state = await loadState(context);
  }
  return NextResponse.json(state);
}

interface RefEntryUpdate {
  excluded?: boolean;
  face_index?: number | null;
  // multi-subject: confirmed per-face subject assignments (face_index -> subject id)
  face_subjects?: Record<string, number>;
}

interface SelectionUpdate {
  jobId: string;
  trainingRefs?: Record<string, RefEntryUpdate>;
  externalRefs?: Record<string, RefEntryUpdate>;
  // Phase 2e: per-generated-sample subject-face picks + user twin marks,
  // keyed by sample filename (never a path -- no traversal surface);
  // subject_absent marks "the subject is not in this picture"
  samplePicks?: Record<string, { face_index?: number | null; twin_confirmed?: number[]; subject_absent?: boolean; subject?: number | null }>;
  // multi-subject: confirm the proposal (activates subjects mode) + names
  subjects?: { confirmed?: boolean; subjects?: { id: number; name?: string | null }[] };
  removeExternal?: string[];
}

export async function POST(request: NextRequest) {
  const contentType = request.headers.get('content-type') ?? '';

  if (contentType.includes('multipart/form-data')) {
    const form = await request.formData();
    const jobId = String(form.get('jobId') ?? '');
    const context = await getIdentityJobContext(jobId);
    if (!context) return NextResponse.json({ error: 'Job not found' }, { status: 404 });
    const files = form.getAll('files').filter((f): f is File => f instanceof File);
    if (files.length === 0) return NextResponse.json({ error: 'No files provided' }, { status: 400 });
    await fsp.mkdir(context.externalDir, { recursive: true });
    const saved: string[] = [];
    const duplicates: string[] = [];
    for (const file of files) {
      const buffer = Buffer.from(await file.arrayBuffer());
      if (buffer.length === 0) continue;
      const ext = path.extname(file.name).toLowerCase();
      const name = `${sha256Hex(buffer)}${REF_EXTENSIONS.has(ext) ? ext : '.jpg'}`;
      const target = path.join(context.externalDir, name);
      try {
        await fsp.access(target);
        duplicates.push(name);
      } catch {
        await fsp.writeFile(target, buffer);
      }
      saved.push(name);
    }
    const { error } = await runDiscovery(context);
    const state = await loadState(context);
    if (error) return NextResponse.json({ error, ...state }, { status: 500 });
    return NextResponse.json({ added: saved, duplicates, ...state });
  }

  let body: SelectionUpdate;
  try {
    body = (await request.json()) as SelectionUpdate;
  } catch {
    return NextResponse.json({ error: 'Invalid JSON body' }, { status: 400 });
  }
  if (!body?.jobId) return NextResponse.json({ error: 'jobId is required' }, { status: 400 });
  const context = await getIdentityJobContext(body.jobId);
  if (!context) return NextResponse.json({ error: 'Job not found' }, { status: 404 });

  if (Array.isArray(body.removeExternal) && body.removeExternal.length > 0) {
    const removed: string[] = [];
    for (const name of body.removeExternal) {
      if (!/^[a-f0-9]{64}\.(jpg|jpeg|png|webp)$/i.test(name)) continue; // sha256 names only, no traversal
      try {
        await fsp.rm(path.join(context.externalDir, name));
        removed.push(name);
      } catch {
        // already gone
      }
    }
    const { error } = await runDiscovery(context);
    const state = await loadState(context);
    if (error) return NextResponse.json({ error, ...state }, { status: 500 });
    return NextResponse.json({ removed, ...state });
  }

  // Face assignments may only name a subject the proposal or the confirmation
  // knows about: an invented id would build a reference set (and a "subject")
  // no view can ever select. Without either source we fall back to the range
  // check alone.
  const [currentSelection, proposal] = await Promise.all([
    readJsonFile<SelectionDocument>(path.join(context.identityDir, 'selection.json')),
    readJsonFile<{ subjects?: { id?: unknown }[] }>(context.subjectsPath),
  ]);
  const knownSubjectIds = new Set<number>([
    ...confirmedSubjectIds(currentSelection),
    ...(proposal?.subjects ?? [])
      .filter(entry => entry && Number.isInteger(entry.id))
      .map(entry => entry.id as number),
  ]);

  // selection update: sanitized merges applied inside a serialized
  // read-merge-write transaction per job (concurrent pick saves must not
  // erase one another -- see mutateSelectionFile)
  const sanitize = (entries: Record<string, RefEntryUpdate> | undefined) => {
    const out: Record<string, RefEntryUpdate> = {};
    for (const [key, value] of Object.entries(entries ?? {})) {
      if (!value || typeof value !== 'object') continue;
      const clean: RefEntryUpdate = {};
      if (typeof value.excluded === 'boolean') clean.excluded = value.excluded;
      if (value.face_index === null || (Number.isInteger(value.face_index) && (value.face_index as number) >= 0 && (value.face_index as number) <= 32)) {
        clean.face_index = value.face_index as number | null;
      }
      if (value.face_subjects && typeof value.face_subjects === 'object') {
        const mapping: Record<string, number> = {};
        for (const [faceIndex, subjectId] of Object.entries(value.face_subjects)) {
          const fi = Number(faceIndex);
          if (!Number.isInteger(fi) || fi < 0 || fi > 32) continue;
          if (!Number.isInteger(subjectId) || (subjectId as number) < 0 || (subjectId as number) > 64) continue;
          if (knownSubjectIds.size > 0 && !knownSubjectIds.has(subjectId as number)) continue;
          mapping[String(fi)] = subjectId as number;
        }
        // an explicitly empty map clears the overrides ("reset to proposal");
        // dropping it would skip an entry that holds nothing else and leave
        // the old override on disk
        if (Object.keys(mapping).length > 0 || Object.keys(value.face_subjects).length === 0) clean.face_subjects = mapping;
      }
      if (Object.keys(clean).length > 0) out[key] = clean;
    }
    return out;
  };

  // Subject confirmation: ids are small ints, names are short plain text.
  // Sent wholesale by the UI; absent means "leave the section untouched".
  const sanitizeSubjects = (update: SelectionUpdate['subjects'] | undefined) => {
    if (!update || typeof update !== 'object') return undefined;
    const out: { confirmed: boolean; subjects: { id: number; name: string | null }[] } = {
      confirmed: update.confirmed === true,
      subjects: [],
    };
    const seen = new Set<number>();
    for (const entry of update.subjects ?? []) {
      if (!entry || typeof entry !== 'object') continue;
      if (!Number.isInteger(entry.id) || (entry.id as number) < 0 || (entry.id as number) > 64) continue;
      if (seen.has(entry.id as number)) continue;
      seen.add(entry.id as number);
      let name: string | null = null;
      if (typeof entry.name === 'string') {
        const trimmed = entry.name.replace(/[\x00-\x1f\x7f]/g, '').trim().slice(0, 60);
        name = trimmed.length > 0 ? trimmed : null;
      }
      out.subjects.push({ id: entry.id as number, name });
    }
    return out;
  };

  // Sample picks are keyed by bare filename; reject anything carrying a
  // path (the UI only sends basename keys, but the API must not trust that).
  const sanitizeSamplePicks = (entries: SelectionUpdate['samplePicks'] | undefined) => {
    const out: NonNullable<SelectionUpdate['samplePicks']> = {};
    for (const [key, value] of Object.entries(entries ?? {})) {
      if (!/^[^\\/:*?"<>|]{1,200}$/.test(key)) continue;
      if (!value || typeof value !== 'object') continue;
      const clean: { face_index?: number | null; twin_confirmed?: number[]; subject_absent?: boolean; subject?: number | null } = {};
      // multi-subject scope: which subject this pick/absent mark addresses
      if (value.subject === null || (Number.isInteger(value.subject) && (value.subject as number) >= 0 && (value.subject as number) <= 64)) {
        clean.subject = value.subject as number | null;
      }
      if (value.subject_absent === true) {
        // an absent mark cannot coexist with a subject face or twin marks
        clean.subject_absent = true;
        out[key] = clean;
        continue;
      }
      if (value.face_index === null || (Number.isInteger(value.face_index) && (value.face_index as number) >= 0 && (value.face_index as number) <= 32)) {
        clean.face_index = value.face_index as number | null;
      }
      if (Array.isArray(value.twin_confirmed)) {
        const marks = [...new Set(value.twin_confirmed.filter((n): n is number => Number.isInteger(n) && n >= 0 && n <= 32))].sort((a, b) => a - b);
        if (marks.length > 0) clean.twin_confirmed = marks;
      }
      if (Object.keys(clean).length > 0) out[key] = clean;
    }
    return out;
  };

  const trainingRefs = sanitize(body.trainingRefs);
  const externalRefs = sanitize(body.externalRefs);
  const samplePicks = sanitizeSamplePicks(body.samplePicks);
  const subjects = sanitizeSubjects(body.subjects);
  const selection = await mutateSelectionFile(path.join(context.identityDir, 'selection.json'), current => ({
    ...current,
    version: 1,
    training_refs: { ...current.training_refs, ...trainingRefs },
    external_refs: { ...current.external_refs, ...externalRefs },
    sample_picks: { ...(current.sample_picks ?? {}), ...samplePicks },
    ...(subjects ? { subjects } : {}),
  }));
  return NextResponse.json({ selection });
}
