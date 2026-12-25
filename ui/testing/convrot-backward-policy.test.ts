export {};

const assert = require('node:assert/strict');
const test = require('node:test');
const Module = require('module');
const path = require('path');

// sucrase-node transpiles TS but does not resolve tsconfig "paths" aliases.
const srcDir = path.resolve(__dirname, '..', 'src');
const origResolveFilename = Module._resolveFilename;
Module._resolveFilename = function (request: string, parent: any, ...rest: any[]) {
  if (typeof request === 'string' && request.startsWith('@/')) {
    request = path.join(srcDir, request.slice(2));
  }
  return origResolveFilename.call(this, request, parent, ...rest);
};

const {
  getBackwardOptions,
  getBackwardWarning,
  getInt8BackwardBlockReason,
  keepSupportedBackward,
} = require('../src/app/jobs/new/convrotBackwardPolicy');
const { buildModelArchChange } = require('../src/app/jobs/new/utils');

const krea = { arch: 'krea2', quantize: true, qtype: 'convrot8', convrot8_backward: 'w8a8_cuda' as const };

test('the fast backward is allowed only on Krea 2 with native 8bit convrot', () => {
  assert.equal(getInt8BackwardBlockReason(krea), null);
  assert.equal(getInt8BackwardBlockReason({ ...krea, arch: 'krea2:turbo', compile: true }), null);
  assert.match(getInt8BackwardBlockReason({ ...krea, arch: 'flux' }), /Krea 2/);
  assert.match(getInt8BackwardBlockReason({ ...krea, qtype: 'convrot4' }), /8bit convrot/);
  assert.match(getInt8BackwardBlockReason({ ...krea, quantize: false }), /8bit convrot/);
  assert.match(getInt8BackwardBlockReason({ ...krea, convrot8_backend: 'comfy_kitchen' }), /native/);
});

test('an unsupported mode is cleared, a supported one kept', () => {
  assert.equal(keepSupportedBackward(krea), 'w8a8_cuda');
  assert.equal(keepSupportedBackward({ ...krea, qtype: 'qfloat8' }), undefined);
});

test('the old w8a8 mode is shown only when already set, with a warning', () => {
  const values = (current?: 'native' | 'w8a8') => getBackwardOptions(current).map((o: { value: string }) => o.value);
  assert.deepEqual(values(), ['native', 'w8a8_cuda']);
  assert.deepEqual(values('w8a8'), ['native', 'w8a8_cuda', 'w8a8']);
  assert.equal(getBackwardWarning(krea), null);
  assert.match(getBackwardWarning({ ...krea, convrot8_backward: 'w8a8', compile: true }), /Compile Model/);
});

test('switching models keeps the mode between Krea 2 variants and drops it elsewhere', () => {
  const job: any = { config: { process: [{ model: krea, datasets: [] }] } };
  const archs: any = [{ name: 'krea2' }, { name: 'krea2:turbo' }, { name: 'flux' }];
  const after = (arch: string) => buildModelArchChange(archs, 'krea2', arch, job).config.process[0].model;
  assert.equal(after('krea2:turbo').convrot8_backward, 'w8a8_cuda');
  assert.equal(after('flux').convrot8_backward, undefined);
  assert.equal('convrot8_backward' in JSON.parse(JSON.stringify(after('flux'))), false);
});
