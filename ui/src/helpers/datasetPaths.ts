import path from 'node:path';
import type { AdmissionResult } from '@/server/admission';

const comparablePath = (value: string) => {
  const normalized = path.normalize(value);
  const root = path.parse(normalized).root;
  const separator = path.sep === '\\' ? /\\+$/ : /\/+$/;
  const trimmed = root + normalized.slice(root.length).replace(separator, '');
  return path.sep === '\\' ? trimmed.toLowerCase() : trimmed;
};

const field = (value: unknown, key: string): unknown =>
  value !== null && typeof value === 'object' && key in value
    ? (value as Record<string, unknown>)[key]
    : undefined;

export const datasetPathDiagnostic = (config: unknown): AdmissionResult | undefined => {
  const processes = field(field(config, 'config'), 'process');
  if (!Array.isArray(processes)) return;
  for (const [processIndex, process] of processes.entries()) {
    const datasets = field(process, 'datasets');
    if (!Array.isArray(datasets)) continue;
    for (const [datasetIndex, dataset] of datasets.entries()) {
      const folderPath = field(dataset, 'folder_path');
      const datasetPath = field(dataset, 'dataset_path');
      if (
        typeof folderPath === 'string' &&
        typeof datasetPath === 'string' &&
        comparablePath(folderPath) !== comparablePath(datasetPath)
      ) {
        const datasetField = `config.process[${processIndex}].datasets[${datasetIndex}]`;
        return {
          valid: false,
          diagnostics: [
            {
              rule_id: 'admission.dataset_path_conflict',
              severity: 'error',
              fields: [`${datasetField}.folder_path`, `${datasetField}.dataset_path`],
              reason: 'folder_path and dataset_path point to different locations.',
              remedy: 'Keep one path key, or set both to the same path.',
              phase: 'static',
            },
          ],
          deferred: [],
          source: 'api',
        };
      }
    }
  }
};
