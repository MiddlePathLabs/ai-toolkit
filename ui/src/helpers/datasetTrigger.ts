const normalizePath = (p: string) =>
  p.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();

export interface DatasetTrigger {
  trigger: string;
  // the class DOP swaps the trigger for, null when the job has DOP off or no class
  dopClass: string | null;
}

const lookupClass = (map: any, trigger: string): string | null => {
  for (const [key, value] of Object.entries(map ?? {})) {
    if (key.trim().toLowerCase() === trigger.toLowerCase()) return `${value ?? ''}`.trim() || null;
  }
  return null;
};

// Same precedence as dop_class_for in toolkit/recaption.py, read from a raw job config.
const findDopClass = (process: any, dataset: any, trigger: string): string | null => {
  const train = process.train ?? {};
  const isolation = process.identity_isolation ?? {};
  const isolationDop = isolation.dop_enabled ?? ['dop_only', 'full'].includes(isolation.preset);
  if (!train.diff_output_preservation && !isolationDop) return null;
  const isolationActive =
    isolationDop ||
    isolation.preset === 'full' ||
    isolation.fused_captions ||
    isolation.composites ||
    isolation.balance_subjects;
  const subjects: any[] = isolationActive ? (isolation.subjects ?? []) : [];
  if (subjects.length > 0) {
    const subject = subjects.find(s => `${s?.trigger ?? ''}`.trim().toLowerCase() === trigger.toLowerCase());
    return `${subject?.class_name ?? ''}`.trim() || null;
  }
  const ownMap = dataset.dop_trigger_map;
  const map = ownMap && Object.keys(ownMap).length > 0 ? ownMap : train.dop_trigger_map;
  return lookupClass(map, trigger) ?? (`${train.diff_output_preservation_class ?? ''}`.trim() || null);
};

// Trigger word and DOP class of the most recently updated training job that trains on
// datasetPath (or a folder inside it). A dataset-level trigger_word wins over the process one.
export const findDatasetTrigger = (jobs: any[], datasetPath: string): DatasetTrigger | null => {
  const target = normalizePath(datasetPath);
  const sorted = [...jobs].sort(
    (a, b) => new Date(b.updated_at ?? 0).getTime() - new Date(a.updated_at ?? 0).getTime(),
  );
  for (const job of sorted) {
    let config: any;
    try {
      config = JSON.parse(job.job_config);
    } catch {
      continue;
    }
    for (const process of config?.config?.process ?? []) {
      for (const dataset of process?.datasets ?? []) {
        if (typeof dataset?.folder_path !== 'string') continue;
        const folder = normalizePath(dataset.folder_path);
        if (folder !== target && !folder.startsWith(`${target}/`)) continue;
        const trigger = `${dataset.trigger_word ?? process.trigger_word ?? ''}`.trim();
        if (trigger) return { trigger, dopClass: findDopClass(process, dataset, trigger) };
      }
    }
  }
  return null;
};
