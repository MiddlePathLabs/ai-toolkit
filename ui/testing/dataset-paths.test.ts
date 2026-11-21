import assert from 'node:assert/strict';
import path from 'node:path';
import test from 'node:test';
import { datasetPathDiagnostic } from '../src/helpers/datasetPaths';

test('reports both conflicting fields on the affected dataset without overwriting the submitted path', () => {
  const dataset = { folder_path: 'datasets/original', dataset_path: 'datasets/explicit-edit' };
  const config = { config: { process: [{}, { datasets: [null, dataset] }] } };
  const diagnostic = datasetPathDiagnostic(config);

  assert.equal(diagnostic?.valid, false);
  assert.deepEqual(diagnostic.diagnostics[0].fields, [
    'config.process[1].datasets[1].folder_path',
    'config.process[1].datasets[1].dataset_path',
  ]);
  assert.equal(dataset.dataset_path, 'datasets/explicit-edit');
});

test('accepts single path keys and equivalent spellings', () => {
  const datasets = [
    { folder_path: 'datasets/original' },
    { dataset_path: 'datasets/imported' },
    { folder_path: 'datasets/nested/../original/', dataset_path: 'datasets/original' },
    ...(path.sep === '\\' ? [{ folder_path: 'X:/Data/Subject', dataset_path: 'x:\\data\\subject' }] : []),
  ];
  assert.equal(datasetPathDiagnostic({ config: { process: [{ datasets }] } }), undefined);
});
