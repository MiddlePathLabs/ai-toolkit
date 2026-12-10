import { NextResponse } from 'next/server';
import { readFile } from 'fs/promises';
import path from 'path';
import { TOOLKIT_ROOT } from '@/paths';

// Training option guide data: toolkit/option_registry.json, the same file
// testing/test_option_registry.py checks against the config classes. Read from
// disk per request so registry edits show up without a UI rebuild.
export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const REGISTRY_PATH = path.join(TOOLKIT_ROOT, 'toolkit', 'option_registry.json');

export async function GET() {
  try {
    const text = await readFile(REGISTRY_PATH, 'utf8');
    return NextResponse.json(JSON.parse(text), { headers: { 'Cache-Control': 'no-store' } });
  } catch (e: any) {
    return NextResponse.json({ error: e?.message || String(e) }, { status: 500 });
  }
}
