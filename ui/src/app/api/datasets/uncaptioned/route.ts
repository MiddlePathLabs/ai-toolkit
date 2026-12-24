import { NextResponse } from 'next/server';
import path from 'path';
import { getDatasetsRoot } from '@/server/settings';
import { findMediaRecursively, findUncaptioned, resolveDatasetFolder } from '@/server/datasetMedia';

// Lists the media files that still need a caption for one caption variant. Same
// { root, images } shape as listImages: root + images[i] is the absolute path.
export async function POST(request: Request) {
  let body: any;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: 'invalid body' }, { status: 400 });
  }
  const folder = resolveDatasetFolder(await getDatasetsRoot(), body?.datasetName);
  if (!folder) {
    return NextResponse.json({ error: 'Invalid dataset name' }, { status: 400 });
  }
  const ext = typeof body?.ext === 'string' ? body.ext : 'txt';
  if (/[\\/]/.test(ext)) {
    return NextResponse.json({ error: 'Invalid caption extension' }, { status: 400 });
  }
  try {
    const root = folder + path.sep;
    const blank = await findUncaptioned(await findMediaRecursively(folder), ext);
    return NextResponse.json({ root, images: blank.map(p => p.slice(root.length)) });
  } catch (error: any) {
    if (error?.code === 'ENOENT') return NextResponse.json({ error: 'folder not found' }, { status: 404 });
    console.error('Error finding uncaptioned files:', error);
    return NextResponse.json({ error: 'Failed to process request' }, { status: 500 });
  }
}
