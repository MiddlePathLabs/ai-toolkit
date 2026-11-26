// Second-GPU companion (toolkit/companion.py): a training job can start one
// extra process on another GPU (training helper and/or preview renderer).
// The queue keys jobs by their own gpu_ids, so the companion's GPU has to be
// accounted for separately: a job whose companion runs on GPU N occupies N
// for as long as the job runs.

export const COMPANION_MODES = ['off', 'helper', 'previews', 'helper_previews'] as const;
export type CompanionMode = (typeof COMPANION_MODES)[number];

const splitGpuIds = (value: string | null | undefined): string[] =>
  `${value ?? ''}`
    .split(',')
    .map(part => part.trim())
    .filter(part => part !== '');

/** The companion a job config claims ({ gpu, mode }), or null when it has none. */
export const companionOf = (
  jobConfig: string | null | undefined,
): { gpu: string; mode: Exclude<CompanionMode, 'off'> } | null => {
  if (!jobConfig) return null;
  try {
    const parsed = JSON.parse(jobConfig);
    const companion = parsed?.config?.process?.[0]?.companion;
    if (!companion || typeof companion !== 'object') return null;
    const mode = `${companion.mode ?? 'off'}`.toLowerCase();
    if (mode === 'off' || !COMPANION_MODES.includes(mode as CompanionMode)) return null;
    const gpu = `${companion.gpu ?? ''}`.trim();
    return gpu === '' ? null : { gpu, mode: mode as Exclude<CompanionMode, 'off'> };
  } catch {
    return null;
  }
};

/** The companion GPU a job config claims, or null when it has none. */
export const companionGpuOf = (jobConfig: string | null | undefined): string | null =>
  companionOf(jobConfig)?.gpu ?? null;

/** Every GPU a job occupies while it runs: its own plus its companion's. */
export const gpusUsedBy = (job: { gpu_ids: string; job_config: string }): Set<string> => {
  const used = new Set(splitGpuIds(job.gpu_ids));
  const companion = companionGpuOf(job.job_config);
  if (companion !== null) used.add(companion);
  return used;
};

export const overlaps = (a: Set<string>, b: Iterable<string>): boolean => {
  for (const gpu of b) if (a.has(gpu)) return true;
  return false;
};

export { splitGpuIds };
