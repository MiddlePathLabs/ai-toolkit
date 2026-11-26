'use client';

import { useEffect, useState } from 'react';
import type { Job } from '@prisma/client';
import type { AdaptiveMode, SpikeImage, Triage, TriageImage, Verdict } from '@/server/lossTriage';
import { apiClient } from '@/utils/api';
import { encodeFilePathForUrl, getFilename, isImage } from '@/utils/basic';

type Report = Triage & { jobStatus: string; jobStep: number };
const button = 'rounded border border-gray-600 px-3 py-1.5 hover:bg-gray-800 disabled:opacity-40 disabled:hover:bg-transparent';
const primary = 'rounded bg-blue-600 px-3 py-1.5 font-medium text-white hover:bg-blue-500 disabled:opacity-40';
const link = 'text-blue-300 hover:underline';

const GROUPS: { verdict: Verdict; title: string; blurb: string; tone: string }[] = [
  { verdict: 'stuck', title: 'Needs a look', tone: 'border-amber-500/60 bg-amber-500/10 text-amber-200',
    blurb: 'These images stay among the hardest and are not getting easier. That is usually a caption that does not match the image.' },
  { verdict: 'suspect', title: 'Watching', tone: 'border-sky-500/50 bg-sky-500/10 text-sky-200',
    blurb: 'Unusually hard, but too early to tell whether they are improving. Nothing to do yet.' },
  { verdict: 'exhausted', title: 'Mined out', tone: 'border-violet-500/50 bg-violet-500/10 text-violet-200',
    blurb: 'Learned well early, then plateaued. Training eases off them to limit overbaking.' },
  { verdict: 'learning', title: 'Hard but improving', tone: 'border-emerald-500/50 bg-emerald-500/10 text-emerald-200',
    blurb: 'Still harder than most, but their loss is falling. Leave them alone.' },
];

const pct = (value: number) => `${Math.round(value * 100)}%`;
const times = (value: number) => `×${value.toFixed(value < 0.2 ? 2 : 1).replace(/\.0$/, '')}`;

function why(image: TriageImage) {
  const harder = image.rank != null ? `harder than ${pct(image.rank)} of tracked images` : 'among the hardest images';
  switch (image.verdict) {
    case 'stuck': {
      const span = image.stuckWindows ? ` for ${image.stuckWindows} window${image.stuckWindows === 1 ? '' : 's'}` : '';
      return `Confirmed stuck${span}: ${harder}, and its loss is not falling.`;
    }
    case 'suspect':
      return `An outlier: ${harder}, with too little history to see a trend yet.`;
    case 'exhausted':
      return 'Improved a lot early on, then flattened out while still on the hard side.';
    case 'learning':
      return `Its loss is falling, though it is still ${harder}.`;
    default:
      return '';
  }
}

function effect(mode: AdaptiveMode | null, multiplier: number) {
  if (mode === 'stats_only') {
    return multiplier === 1 ? 'Stats-only run: nothing was changed.'
      : `Stats-only run: nothing was changed. A live run would weight it ${times(multiplier)}.`;
  }
  if (multiplier === 1) return 'Training has not changed its weight.';
  const verb = multiplier < 1 ? 'turned down' : 'turned up';
  // 0.1 is the watcher's default stuck_floor
  const floor = multiplier <= 0.1 ? ', the lowest setting, so it barely trains now' : '';
  return mode === 'lr'
    ? `Updates from steps that include it are ${verb} to ${times(multiplier)}${floor}.`
    : `Training has already ${verb} its loss to ${times(multiplier)}${floor}.`;
}

function nextStep(image: TriageImage) {
  if (image.verdict === 'stuck') {
    return image.caption.proposal
      ? 'Compare the proposed caption with the current one. Accept it, edit it, or fix the caption yourself.'
      : 'Check the caption: does it describe what is actually in the image? If not, fix it. If the image itself is broken or off-topic, remove it from the dataset.';
  }
  if (image.verdict === 'suspect') return 'No action needed. Open it if it looks out of place in this dataset.';
  if (image.verdict === 'exhausted') return 'No action needed. If samples look overbaked, give this image fewer repeats.';
  return 'No action needed.';
}

function Sparkline({ points }: { points: { window: number; residual: number }[] }) {
  if (points.length < 2) return null;
  const width = 96;
  const height = 28;
  const values = points.map(p => p.residual);
  const lo = Math.min(0, ...values);
  const hi = Math.max(0, ...values);
  const span = hi - lo || 1;
  const x = (i: number) => (i / (points.length - 1)) * (width - 4) + 2;
  const y = (v: number) => height - 2 - ((v - lo) / span) * (height - 4);
  const d = points.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(p.residual).toFixed(1)}`).join(' ');
  // compare the first and last quarter, not two single (noisy) windows
  const quarter = Math.max(1, Math.floor(points.length / 4));
  const mean = (list: number[]) => list.reduce((a, b) => a + b, 0) / list.length;
  const first = mean(values.slice(0, quarter));
  const last = mean(values.slice(-quarter));
  const change = (last - first) / (Math.abs(first) || 1);
  return (
    <figure className="flex items-center gap-2 text-xs text-gray-400">
      <svg width={width} height={height} role="img"
        aria-label={`Difficulty over ${points.length} windows, from ${first.toFixed(3)} to ${last.toFixed(3)}`}>
        <line x1={0} x2={width} y1={y(0)} y2={y(0)} stroke="currentColor" strokeOpacity={0.35} strokeDasharray="2 3" />
        <path d={d} fill="none" stroke="currentColor" strokeWidth={1.5} className="text-gray-200" />
      </svg>
      <figcaption>{change <= -0.1 ? 'falling' : change >= 0.1 ? 'rising' : 'flat'} over {points.length} windows</figcaption>
    </figure>
  );
}

function Thumb({ path, size = 'h-28 w-28' }: { path: string; size?: string }) {
  const original = `/api/img/${encodeFilePathForUrl(path)}`;
  if (!isImage(path)) {
    return <a className={`${link} ${size} flex items-center justify-center rounded bg-gray-900 text-xs`} href={original}
      target="_blank" rel="noreferrer">Open file</a>;
  }
  return (
    <a href={original} target="_blank" rel="noreferrer" className={`${size} shrink-0 overflow-hidden rounded bg-gray-900`}
      title="Open the full image">
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img src={`/api/img/${encodeFilePathForUrl(path, 'thumb=1')}`} alt={getFilename(path)} className="h-full w-full object-contain" />
    </a>
  );
}

function CaptionPanel({ image, jobID, adaptiveStep, onSaved }: {
  image: TriageImage; jobID: string; adaptiveStep: number | null; onSaved: () => void;
}) {
  const { caption } = image;
  const [draft, setDraft] = useState<string | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string>();

  async function save(text: string, source: string) {
    setSaving(true);
    setError(undefined);
    try {
      await apiClient.post(`/api/jobs/${jobID}/loss-triage/caption`, { path: image.path, caption: text, source });
      setDraft(null);
      onSaved();
    } catch (e) {
      const message = (e as { response?: { data?: { error?: string } } }).response?.data?.error;
      setError(message ?? 'Could not save the caption.');
    } finally {
      setSaving(false);
    }
  }

  const waiting = caption.editedAtStep != null && (adaptiveStep == null || adaptiveStep <= caption.editedAtStep);
  return (
    <div className="space-y-2">
      {waiting && (
        <p className="rounded border border-emerald-600/50 bg-emerald-600/10 px-2 py-1 text-emerald-200">
          Caption changed here. When the job resumes, this image is judged from scratch with the new caption.
        </p>
      )}
      {draft != null ? (
        <div className="space-y-2">
          <label className="block text-xs text-gray-400" htmlFor={`caption-${image.path}`}>Caption</label>
          <textarea id={`caption-${image.path}`} className="min-h-24 w-full rounded border border-gray-600 bg-gray-900 p-2"
            value={draft} onChange={event => setDraft(event.target.value)} />
          <div className="flex flex-wrap gap-2">
            <button className={primary} disabled={saving || !draft.trim()} onClick={() => save(draft, 'loss report')}>
              {saving ? 'Saving…' : 'Save caption'}
            </button>
            <button className={button} disabled={saving} onClick={() => setDraft(null)}>Cancel</button>
          </div>
        </div>
      ) : (
        <>
          <div>
            <p className="text-xs text-gray-400">Current caption</p>
            <p className={`whitespace-pre-wrap break-words ${expanded ? '' : 'line-clamp-4'}`}>
              {caption.current ?? <span className="text-gray-500">No caption file.</span>}
            </p>
            {Math.max(caption.current?.length ?? 0, caption.proposal?.length ?? 0) > 320 && (
              <button className={`${link} text-xs`} onClick={() => setExpanded(!expanded)}>
                {expanded ? 'Show less' : 'Show full caption'}
              </button>
            )}
          </div>
          {caption.proposal && (
            <div className="rounded border border-blue-500/40 bg-blue-500/10 p-2">
              <p className="text-xs text-blue-200">Proposed by auto-recaption</p>
              <p className={`whitespace-pre-wrap break-words ${expanded ? '' : 'line-clamp-4'}`}>{caption.proposal}</p>
            </div>
          )}
          {caption.editable ? (
            <div className="flex flex-wrap gap-2">
              {caption.proposal && (
                <>
                  <button className={primary} disabled={saving} onClick={() => save(caption.proposal!, 'accepted proposal')}>
                    Accept proposal
                  </button>
                  <button className={button} disabled={saving} onClick={() => setDraft(caption.proposal)}>Edit proposal</button>
                </>
              )}
              <button className={caption.proposal ? button : primary} disabled={saving}
                onClick={() => setDraft(caption.current ?? '')}>Edit caption</button>
              {caption.original != null && caption.original !== caption.current && caption.original.trim() && (
                <button className={button} disabled={saving} onClick={() => save(caption.original!, 'restored original')}>
                  Restore original
                </button>
              )}
            </div>
          ) : (
            caption.reason && <p className="text-xs text-gray-400">{caption.reason}</p>
          )}
        </>
      )}
      {error && <p role="alert" className="text-red-300">{error}</p>}
    </div>
  );
}

function ImageCard({ image, mode, jobID, adaptiveStep, onSaved }: {
  image: TriageImage; mode: AdaptiveMode | null; jobID: string; adaptiveStep: number | null; onSaved: () => void;
}) {
  const [open, setOpen] = useState(image.verdict === 'stuck');
  const actionable = image.verdict === 'stuck' || image.caption.proposal != null;
  return (
    <li className="rounded border border-gray-700 bg-gray-900/40 p-3">
      <div className="flex flex-col gap-3 sm:flex-row">
        <Thumb path={image.path} />
        <div className="min-w-0 flex-1 space-y-1.5">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h4 className="break-all font-medium" title={image.path}>{getFilename(image.path)}</h4>
            <Sparkline points={image.trend} />
          </div>
          <p>{why(image)}</p>
          <p className="text-gray-400">{effect(mode, image.multiplier)}</p>
          <p className={actionable ? 'font-medium text-amber-100' : 'text-gray-300'}>{nextStep(image)}</p>
          {!open && (
            <button className={`${link} text-left`} onClick={() => setOpen(true)}>Show caption</button>
          )}
        </div>
      </div>
      {open && (
        <div className="mt-3 border-t border-gray-800 pt-3">
          <CaptionPanel image={image} jobID={jobID} adaptiveStep={adaptiveStep} onSaved={onSaved} />
        </div>
      )}
    </li>
  );
}

function Summary({ report }: { report: Report }) {
  const { adaptive } = report;
  if (adaptive.state === 'off') {
    return (
      <div className="rounded border border-gray-700 p-3">
        <p className="font-medium">Per-image adaptive LR is off for this job.</p>
        <p className="text-gray-400">
          Without it there are no per-image verdicts, only the loss spikes below. Turn on per-image adaptive LR
          in the training settings. Choose stats-only to get verdicts without changing training.
        </p>
      </div>
    );
  }
  if (adaptive.state === 'warming_up') {
    return (
      <div className="rounded border border-gray-700 p-3">
        <p className="font-medium">Adaptive LR is warming up.</p>
        <p className="text-gray-400">
          It needs a few windows of history{adaptive.windowSteps ? ` (${adaptive.windowSteps} steps each)` : ''} before it can
          tell a hard image from an unlucky step. Verdicts appear here after the first ones close.
        </p>
      </div>
    );
  }
  const modeText = adaptive.mode === 'stats_only'
    ? 'Stats-only: it is watching, and nothing is being turned down.'
    : adaptive.mode === 'lr'
      ? 'It scales the update of steps that include a flagged image.'
      : 'It scales the loss of flagged images.';
  const healthy = (adaptive.counts.healthy ?? 0) + (adaptive.counts.normal ?? 0);
  const res = Object.entries(adaptive.resolutionAvgs).map(([k, v]) => [Number(k), v] as const)
    .filter(([k, v]) => k > 0 && v > 0).sort((a, b) => a[0] - b[0]);
  let resNote: string | null = null;
  if (res.length > 1) {
    const worst = res.reduce((a, b) => (b[1] > a[1] ? b : a));
    const best = res.reduce((a, b) => (b[1] < a[1] ? b : a));
    const gap = worst[1] / best[1] - 1;
    if (gap >= 0.15) {
      resNote = `${worst[0]}px loss is ${pct(gap)} above ${best[0]}px across all images. That comes from the resolution tier, not from any one image's caption.`;
    }
  }
  const stuck = adaptive.counts.stuck ?? 0;
  return (
    <div className="space-y-2 rounded border border-gray-700 p-3">
      <p className="font-medium">
        {stuck ? `${stuck} image${stuck === 1 ? ' needs' : 's need'} a look.` : 'No images need attention right now.'}
        <span className="font-normal text-gray-400">
          {' '}{adaptive.images} tracked{adaptive.window != null ? ` · window ${adaptive.window}` : ''}
          {adaptive.step != null ? ` · step ${adaptive.step.toLocaleString()}` : ''} · {healthy} healthy
        </span>
      </p>
      <p className="text-gray-400">{modeText}</p>
      {adaptive.source === 'checkpoint' && (
        <p className="text-gray-400">
          These verdicts are from the last checkpoint save. Runs started with this version update them every window.
        </p>
      )}
      {resNote && <p className="text-gray-300">{resNote}</p>}
      {['running', 'stopping', 'queued'].includes(report.jobStatus) && report.attention.length > 0 && (
        <p className="text-gray-400">Caption edits unlock once the job is stopped.</p>
      )}
    </div>
  );
}

function noiseLabel(t: number | null) {
  if (t == null) return '—';
  if (t >= 0.7) return 'high noise';
  if (t <= 0.3) return 'low noise';
  return 'mid noise';
}

function SpikeDetail({ row }: { row: SpikeImage }) {
  const w = row.worst as Record<string, number | null> & { caption?: string | null };
  const { crop_x: x, crop_y: y, crop_width: width, crop_height: height, resize_width: rw, resize_height: rh } = w;
  const original = `/api/img/${encodeFilePathForUrl(row.path)}`;
  return (
    <div className="flex flex-col gap-3 border-t border-gray-800 pt-3 sm:flex-row">
      {isImage(row.path) && x != null && y != null && width && height && rw && rh ? (
        <figure className="shrink-0 space-y-1">
          <div className="relative overflow-hidden bg-black" style={{ aspectRatio: width / height, width: Math.min(192, 192 * width / height) }}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={original} alt="Crop trained at the worst spike" className="absolute max-w-none" style={{
              left: `${-100 * x / width}%`, top: `${-100 * y / height}%`,
              width: `${100 * rw / width}%`, height: `${100 * rh / height}%`,
              transform: `scale(${w.flip_x ? -1 : 1}, ${w.flip_y ? -1 : 1})`,
            }} />
          </div>
          <figcaption className="text-xs text-gray-400">Crop trained at the worst spike</figcaption>
        </figure>
      ) : <Thumb path={row.path} />}
      <div className="min-w-0 space-y-1">
        <p className="break-all text-gray-400">{row.path}</p>
        <p>Worst at step {Number(w.step).toLocaleString()}: {times(row.worstRatio)} the usual loss at that noise level.</p>
        <p className="whitespace-pre-wrap break-words">{w.caption || 'No caption recorded.'}</p>
      </div>
    </div>
  );
}

function Spikes({ report, threshold, setThreshold, page, setPage }: {
  report: Report; threshold: number; setThreshold: (v: number) => void; page: number; setPage: (v: number) => void;
}) {
  const [selected, setSelected] = useState<string>();
  const { spikes } = report;
  const flagged = new Set(report.attention.filter(a => a.verdict === 'stuck').map(a => a.path));
  return (
    <section aria-labelledby="spikes-title" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 id="spikes-title" className="text-base font-medium">One-off loss spikes</h3>
        <label className="flex items-center gap-2 text-gray-300">
          Spike threshold
          <select className="rounded border border-gray-600 bg-gray-900 px-2 py-1.5" value={threshold}
            onChange={event => { setPage(0); setThreshold(Number(event.target.value)); }}>
            {[1.5, 2, 3, 5, 10].map(value => <option key={value} value={value}>{value}×</option>)}
          </select>
        </label>
      </div>
      <p className="text-gray-400">
        Single steps where an image&apos;s loss was well above the usual loss at the same noise level and resolution.
        One spike is usually chance. An image that spikes repeatedly, mostly at low or mid noise, is worth opening.
        {spikes.weighted && ' This run was logged before raw loss was recorded, so values include SNR and adaptive-LR weighting.'}
      </p>
      {spikes.rows.length === 0 ? (
        <p className="text-gray-400">{spikes.hasExamples
          ? 'No spikes at this threshold.'
          : 'No per-image losses recorded. Turn on "Record per-image loss" for a still-image run.'}</p>
      ) : (
        <ul className="divide-y divide-gray-800 rounded border border-gray-700">
          {spikes.rows.map(row => (
            <li key={row.path} className="p-3">
              <button type="button" className="flex w-full flex-wrap items-baseline justify-between gap-x-4 gap-y-1 text-left"
                aria-expanded={selected === row.path} onClick={() => setSelected(selected === row.path ? undefined : row.path)}>
                <span className="break-all text-blue-300">{getFilename(row.path)}</span>
                <span className="tabular-nums text-gray-300">
                  {row.spikes} of {row.samples} sample{row.samples === 1 ? '' : 's'} · worst {times(row.worstRatio)} · {noiseLabel(row.meanTimestep)}
                </span>
              </button>
              <p className="mt-1 text-xs text-gray-400">
                {flagged.has(row.path) ? 'Adaptive LR also flags this image as stuck. Start with this one.'
                  : row.spikes === 1 ? 'A single spike. Probably chance.'
                  : row.meanTimestep != null && row.meanTimestep >= 0.7 ? 'Mostly at high noise, where loss swings a lot. Usually not a data problem.'
                  : 'Repeated spikes. Worth opening.'}
              </p>
              {selected === row.path && <div className="mt-3"><SpikeDetail row={row} /></div>}
            </li>
          ))}
        </ul>
      )}
      {(page > 0 || spikes.hasMore) && (
        <nav aria-label="Spike pages" className="flex items-center gap-3">
          <button className={button} disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
          <span>Page {page + 1}</span>
          <button className={button} disabled={!spikes.hasMore} onClick={() => setPage(page + 1)}>Next</button>
        </nav>
      )}
    </section>
  );
}

export default function JobLossReport({ job }: { job: Job }) {
  const [report, setReport] = useState<Report>();
  const [threshold, setThreshold] = useState(3);
  const [page, setPage] = useState(0);
  const [revision, setRevision] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(false);
    apiClient.get<Report>(`/api/jobs/${job.id}/loss-triage`, { params: { threshold, page }, signal: controller.signal })
      .then(({ data }) => { if (!controller.signal.aborted) setReport(data); })
      .catch(() => { if (!controller.signal.aborted) setError(true); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [job.id, threshold, page, revision]);

  const refresh = () => setRevision(value => value + 1);
  return (
    <section aria-label="Per-image loss report" className="mx-auto max-w-4xl space-y-6 text-sm text-gray-200">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-lg font-medium">Image triage</h2>
        <button className={button} onClick={refresh} disabled={loading}>{loading ? 'Loading…' : 'Refresh'}</button>
      </div>
      {error && <p role="alert" className="text-red-300">Could not load the loss report. Try refreshing.</p>}
      {!report && loading && <p role="status">Loading loss report…</p>}
      {report && (
        <>
          <Summary report={report} />
          {GROUPS.map(group => {
            const images = report.attention.filter(image => image.verdict === group.verdict);
            if (!images.length) return null;
            return (
              <section key={group.verdict} aria-labelledby={`group-${group.verdict}`} className="space-y-3">
                <div className={`rounded border px-3 py-2 ${group.tone}`}>
                  <h3 id={`group-${group.verdict}`} className="font-medium">{group.title} · {images.length}</h3>
                  <p className="text-gray-300">{group.blurb}</p>
                </div>
                <ul className="space-y-3">
                  {images.map(image => (
                    <ImageCard key={image.path} image={image} mode={report.adaptive.mode} jobID={job.id}
                      adaptiveStep={report.adaptive.step} onSaved={refresh} />
                  ))}
                </ul>
              </section>
            );
          })}
          <Spikes report={report} threshold={threshold} setThreshold={setThreshold} page={page} setPage={setPage} />
        </>
      )}
    </section>
  );
}
