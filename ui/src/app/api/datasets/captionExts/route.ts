import { NextResponse } from 'next/server';
import fs from 'fs';
import path from 'path';
import { getDatasetsRoot } from '@/server/settings';

// Lists the caption variants that exist in a dataset, so the UI can offer them.
// A caption variant is any sidecar file named `<media stem>.<ext>`, e.g. for
// `img.png`: `img.txt` -> "txt", `img.h3.txt` -> "h3.txt", `img.idea.txt` -> "idea.txt".
// The trainer reads `stem + caption_ext`, so any ext returned here works as caption_ext.

const MEDIA_EXTS = new Set([
  '.png', '.jpg', '.jpeg', '.webp', '.mp4', '.avi', '.mov', '.mkv', '.wmv', '.m4v', '.flv', '.mp3', '.wav', '.flac', '.ogg',
]);
// Sidecars that are never captions.
const IGNORED_EXTS = new Set(['safetensors', 'npz', 'npy', 'pt', 'pth', 'mask.png']);

type DirScan = { media: string[]; others: string[] };

async function scan(dir: string, out: DirScan[]): Promise<void> {
  const entries = await fs.promises.readdir(dir, { withFileTypes: true });
  const media: string[] = [];
  const others: string[] = [];
  const subdirs: string[] = [];
  for (const entry of entries) {
    const name = entry.name;
    if (name.startsWith('.')) continue;
    if (entry.isDirectory()) {
      if (name === '_controls') continue;
      subdirs.push(path.join(dir, name));
    } else if (entry.isFile()) {
      if (MEDIA_EXTS.has(path.extname(name).toLowerCase())) media.push(name);
      else others.push(name);
    }
  }
  out.push({ media, others });
  await Promise.all(subdirs.map(d => scan(d, out)));
}

export async function POST(request: Request) {
  let body: any;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: 'invalid body' }, { status: 400 });
  }
  const datasetsRoot = await getDatasetsRoot();

  let folder: string;
  if (typeof body?.folderPath === 'string' && body.folderPath.trim() !== '') {
    folder = path.resolve(body.folderPath);
  } else if (typeof body?.datasetName === 'string' && body.datasetName.trim() !== '') {
    folder = path.resolve(datasetsRoot, body.datasetName);
  } else {
    return NextResponse.json({ error: 'datasetName or folderPath is required' }, { status: 400 });
  }
  if (!folder.startsWith(datasetsRoot + path.sep)) {
    return NextResponse.json({ error: 'folder must be inside the datasets folder' }, { status: 403 });
  }

  const dirs: DirScan[] = [];
  try {
    await scan(folder, dirs);
  } catch (e: any) {
    if (e?.code === 'ENOENT') return NextResponse.json({ error: 'folder not found' }, { status: 404 });
    console.error('Error scanning caption exts:', e);
    return NextResponse.json({ error: 'failed to scan folder' }, { status: 500 });
  }

  let total = 0;
  const counts = new Map<string, { count: number; spellings: Map<string, number> }>();
  for (const { media, others } of dirs) {
    total += media.length;
    if (others.length === 0) continue;
    const stems = new Set(media.map(n => n.slice(0, n.length - path.extname(n).length)));
    for (const name of others) {
      // Longest media stem that prefixes the name wins (shortest ext), so `a.b.txt`
      // next to `a.b.png` is "txt", not "b.txt".
      let ext: string | null = null;
      for (let i = name.length - 1; i > 0; i--) {
        if (name[i] !== '.') continue;
        if (stems.has(name.slice(0, i))) {
          ext = name.slice(i + 1);
          break;
        }
      }
      if (!ext || IGNORED_EXTS.has(ext.toLowerCase())) continue;
      // `img.TXT` and `img.txt` are one variant; report it under its most common spelling
      const key = ext.toLowerCase();
      const entry = counts.get(key) || { count: 0, spellings: new Map<string, number>() };
      entry.count += 1;
      entry.spellings.set(ext, (entry.spellings.get(ext) || 0) + 1);
      counts.set(key, entry);
    }
  }

  const exts = Array.from(counts.entries())
    .map(([key, { count, spellings }]) => {
      let ext = key;
      let best = -1;
      for (const [spelling, n] of spellings) {
        if (n > best || (n === best && spelling === key)) {
          ext = spelling;
          best = n;
        }
      }
      return { ext, count };
    })
    .sort((a, b) => b.count - a.count || a.ext.localeCompare(b.ext));
  return NextResponse.json({ total, exts });
}
