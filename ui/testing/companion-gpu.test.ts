const assert = require('node:assert/strict');
const test = require('node:test');

const { companionOf, companionGpuOf, gpusUsedBy, overlaps } = require('../cron/companionGpu');

const cfg = (companion: any) => JSON.stringify({ config: { process: [{ companion }] } });

test('companion GPU is read only for active modes', () => {
  assert.equal(companionGpuOf(cfg({ mode: 'previews', gpu: '1' })), '1');
  assert.equal(companionGpuOf(cfg({ mode: 'helper_previews', gpu: 2 })), '2');
  assert.equal(companionGpuOf(cfg({ mode: 'off', gpu: '1' })), null);
  assert.equal(companionGpuOf(cfg({ mode: 'bogus', gpu: '1' })), null);
  assert.equal(companionGpuOf(cfg({ mode: 'helper', gpu: '' })), null);
  assert.equal(companionGpuOf(cfg(undefined)), null);
  assert.equal(companionGpuOf('not json'), null);
});

test('companionOf returns the normalized mode with the GPU', () => {
  assert.deepEqual(companionOf(cfg({ mode: 'Helper_Previews', gpu: ' 1 ' })), { gpu: '1', mode: 'helper_previews' });
  assert.equal(companionOf(cfg({ mode: 'off', gpu: '1' })), null);
});

test('a job occupies its own GPUs plus its companion GPU', () => {
  const used = gpusUsedBy({ gpu_ids: '0', job_config: cfg({ mode: 'helper', gpu: '1' }) });
  assert.deepEqual([...used].sort(), ['0', '1']);
  assert.ok(overlaps(used, ['1']));
  assert.ok(!overlaps(used, ['2']));
  const solo = gpusUsedBy({ gpu_ids: '1', job_config: cfg(undefined) });
  assert.deepEqual([...solo], ['1']);
});
