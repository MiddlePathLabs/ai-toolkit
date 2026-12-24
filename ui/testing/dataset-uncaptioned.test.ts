import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { findMediaRecursively, findUncaptioned, resolveDatasetFolder } from '../src/server/datasetMedia';

test('finds media with a missing, empty or whitespace-only caption for the chosen variant', async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'aitk-uncaptioned-'));
  try {
    const write = (name: string, text = '') => {
      fs.mkdirSync(path.dirname(path.join(dir, name)), { recursive: true });
      fs.writeFileSync(path.join(dir, name), text);
    };
    for (const n of ['done.png', 'missing.jpg', 'empty.webp', 'spaces.mp4', 'a.b.png', 'sub/missing.wav']) write(n);
    write('done.txt', 'a caption');
    write('done.h3.txt', ' ');
    write('empty.txt');
    write('spaces.txt', ' \r\n\t');
    write('a.b.txt', 'dotted name');
    write('_controls/c.png');
    write('.hidden.png');

    const names = async (ext: string) =>
      (await findUncaptioned(await findMediaRecursively(dir), ext)).map(p => path.relative(dir, p)).sort();
    const blank = ['empty.webp', 'missing.jpg', 'spaces.mp4', path.join('sub', 'missing.wav')];
    assert.deepEqual(await names('txt'), blank);
    assert.deepEqual(await names('.txt'), blank);
    assert.equal((await names('h3.txt')).length, 6);
    assert.deepEqual(await findUncaptioned([], 'txt'), []);
  } finally {
    fs.rmSync(dir, { recursive: true });
  }
});

test('a dataset name must be a direct child of the datasets root', () => {
  const root = path.resolve('/data/sets');
  assert.equal(resolveDatasetFolder(root, 'cats'), path.join(root, 'cats'));
  for (const bad of ['', ' ', '..', '.', 'a/b', '../sets', '/etc', undefined, 3]) {
    assert.equal(resolveDatasetFolder(root, bad), null);
  }
});
