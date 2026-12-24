import fs from 'fs';
import path from 'path';

const MEDIA_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.webp', '.mp4', '.avi', '.mov', '.mkv', '.wmv', '.m4v', '.flv', '.mp3', '.wav', '.flac', '.ogg'];
// open files at once while checking captions
const CHECK_CONCURRENCY = 64;

/** The folder of a dataset by name, or null unless it is a direct child of the datasets root. */
export function resolveDatasetFolder(datasetsRoot: string, datasetName: unknown): string | null {
  if (typeof datasetName !== 'string' || datasetName.trim() === '') return null;
  const folder = path.resolve(datasetsRoot, datasetName);
  // rejects "..", absolute paths, and the root itself
  if (path.dirname(folder) !== datasetsRoot || folder === datasetsRoot) return null;
  return folder;
}

/** Recursively finds every media file (image, video, audio) in a folder; absolute paths. */
export async function findMediaRecursively(dir: string, visited: Set<string> = new Set()): Promise<string[]> {
  // realpath guard so symlink cycles can't recurse forever
  const real = await fs.promises.realpath(dir).catch(() => dir);
  if (visited.has(real)) return [];
  visited.add(real);

  let results: string[] = [];

  // withFileTypes avoids a separate stat per entry — a big win on large datasets.
  // Async readdir yields between directories so other requests aren't blocked.
  const entries = await fs.promises.readdir(dir, { withFileTypes: true });

  const subdirs: string[] = [];
  for (const entry of entries) {
    const name = entry.name;
    if (name.startsWith('.')) continue;
    const itemPath = path.join(dir, name);

    let isDir = entry.isDirectory();
    let isFile = entry.isFile();
    if (entry.isSymbolicLink()) {
      // follow symlinks; broken links are skipped
      const stat = await fs.promises.stat(itemPath).catch(() => null);
      isDir = !!stat?.isDirectory();
      isFile = !!stat?.isFile();
    }

    if (isDir) {
      if (name === '_controls') continue;
      subdirs.push(itemPath);
    } else if (isFile && MEDIA_EXTENSIONS.includes(path.extname(name).toLowerCase())) {
      results.push(itemPath);
    }
  }

  // Recurse into subdirectories concurrently.
  const nested = await Promise.all(subdirs.map(subdir => findMediaRecursively(subdir, visited)));
  for (const list of nested) {
    results = results.concat(list);
  }

  return results;
}

/** The media files with no caption for `captionExt`: no caption file, or one that is empty or only whitespace. */
export async function findUncaptioned(mediaPaths: string[], captionExt: string): Promise<string[]> {
  const ext = (captionExt || 'txt').replace(/^\.+/, '').trim() || 'txt';
  const blank: boolean[] = new Array(mediaPaths.length).fill(false);
  let next = 0;
  const worker = async () => {
    while (next < mediaPaths.length) {
      const i = next++;
      const captionPath = mediaPaths[i].replace(/\.[^/.]+$/, '') + '.' + ext;
      try {
        blank[i] = (await fs.promises.readFile(captionPath, 'utf-8')).trim() === '';
      } catch (err: any) {
        // an unreadable caption file is not a missing one
        blank[i] = err?.code === 'ENOENT';
      }
    }
  };
  await Promise.all(Array.from({ length: Math.min(CHECK_CONCURRENCY, mediaPaths.length) }, worker));
  return mediaPaths.filter((_, i) => blank[i]);
}
