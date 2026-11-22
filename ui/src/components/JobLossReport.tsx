'use client';

import { useEffect, useState } from 'react';
import type { Job } from '@prisma/client';
import type { LossExample } from '@/server/lossReport';
import { apiClient } from '@/utils/api';
import { encodeFilePathForUrl, getFilename, isImage } from '@/utils/basic';

type Report = { rows: LossExample[]; hasMore: boolean; hasExamples: boolean };
const button = 'rounded border border-gray-600 px-3 py-1.5 hover:bg-gray-800 disabled:opacity-40';

function ImagePresentation({ example }: { example: LossExample }) {
  const { path, crop_x: x, crop_y: y, crop_width: width, crop_height: height,
    resize_width: resizedWidth, resize_height: resizedHeight, flip_x, flip_y } = example;
  const original = `/api/img/${encodeFilePathForUrl(path)}`;
  const link = 'text-blue-300 hover:underline';
  if (!isImage(path)) {
    return <a className={link} href={original} target="_blank" rel="noreferrer">Open source file</a>;
  }

  return (
    <figure className="shrink-0 space-y-1">
      {x != null && y != null && width && height && resizedWidth && resizedHeight ? (
        <>
          <div className="relative overflow-hidden bg-black" style={{
            aspectRatio: width / height,
            width: Math.min(192, 192 * width / height),
          }}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={original} alt="Recorded crop and flips" className="absolute max-w-none" style={{
              left: `${-100 * x / width}%`,
              top: `${-100 * y / height}%`,
              width: `${100 * resizedWidth / width}%`,
              height: `${100 * resizedHeight / height}%`,
              transform: `scale(${flip_x ? -1 : 1}, ${flip_y ? -1 : 1})`,
            }} />
          </div>
          <figcaption className="text-xs text-gray-400">Crop and flip preview</figcaption>
        </>
      ) : (
        <>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={`/api/img/${encodeFilePathForUrl(path, 'thumb=1')}`}
            alt={getFilename(path)} className="h-32 w-32 object-contain" />
          <figcaption className="text-xs text-gray-400">Original image · crop preview unavailable</figcaption>
        </>
      )}
      <a className={link} href={original} target="_blank" rel="noreferrer">Open original</a>
    </figure>
  );
}

export default function JobLossReport({ job }: { job: Job }) {
  const [report, setReport] = useState<Report>();
  const [threshold, setThreshold] = useState(3);
  const [page, setPage] = useState(0);
  const [revision, setRevision] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(false);
  const [selected, setSelected] = useState<LossExample>();

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(false);
    setSelected(undefined);
    apiClient.get<Report>(`/api/jobs/${job.id}/loss-report`, {
      params: { threshold, page },
      signal: controller.signal,
    }).then(({ data }) => {
      if (!controller.signal.aborted) setReport(data);
    }).catch(() => {
      if (!controller.signal.aborted) setError(true);
    }).finally(() => {
      if (!controller.signal.aborted) setLoading(false);
    });
    return () => controller.abort();
  }, [job.id, threshold, page, revision]);

  const rows = report?.rows ?? [];
  return (
    <section aria-label="Per-image loss report" className="space-y-4 text-sm text-gray-200">
      <div className="flex flex-wrap items-center gap-3">
        <label className="flex items-center gap-2">
          Spike threshold
          <select
            className="rounded border border-gray-600 bg-gray-900 px-2 py-1.5"
            value={threshold}
            onChange={event => {
              setPage(0);
              setThreshold(Number(event.target.value));
            }}
          >
            {[1.5, 2, 3, 5, 10].map(value => <option key={value} value={value}>{value}×</option>)}
          </select>
        </label>
        <button className={button} onClick={() => setRevision(value => value + 1)}>Refresh</button>
      </div>
      <p className="text-gray-400">
        Weighted visual loss compared with up to 100 preceding recorded steps. At least 20 are required.
        The value includes configured sample and SNR weighting and any inverted-mask prior term.
      </p>
      {loading ? <p role="status">Loading loss report…</p> : error ? (
        <p role="alert" className="text-red-300">Could not load the loss report. Try refreshing.</p>
      ) : rows.length === 0 ? (
        <p>{report?.hasExamples
          ? 'No spikes on this page at the selected threshold.'
          : 'No image losses recorded. Recording requires an eligible still-image run with Record per-image loss enabled.'}</p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left">
            <thead className="border-b border-gray-700 text-gray-400">
              <tr>{['Step', 'Image', 'Visual loss', 'Earlier mean', 'Spike', 'Timestep'].map(label => (
                <th className={`px-3 py-2 font-medium ${['Earlier mean', 'Timestep'].includes(label) ? 'hidden sm:table-cell' : ''}`}
                  key={label} scope="col">{label}</th>
              ))}</tr>
            </thead>
            <tbody>
              {rows.map(row => (
                <tr key={`${row.step}-${row.item}`} className="border-b border-gray-800 tabular-nums">
                  <td className="px-3 py-2">{row.step}</td>
                  <td className="px-3 py-2">
                    <button
                      type="button"
                      className="text-left text-blue-300 hover:underline"
                      onClick={() => setSelected(row)}
                      title={row.path}
                    >{getFilename(row.path)}</button>
                  </td>
                  <td className="px-3 py-2">{row.visual_loss.toPrecision(4)}</td>
                  <td className="hidden px-3 py-2 sm:table-cell">{row.baseline.toPrecision(4)}</td>
                  <td className="px-3 py-2">{row.ratio == null ? 'Zero baseline' : `${row.ratio.toFixed(2)}×`}</td>
                  <td className="hidden px-3 py-2 sm:table-cell">{row.timestep?.toPrecision(4) ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {!loading && !error && (page > 0 || report?.hasMore) && (
        <nav aria-label="Loss report pages" className="flex items-center gap-3">
          <button className={button} disabled={page === 0} onClick={() => setPage(value => value - 1)}>Previous</button>
          <span>Page {page + 1}</span>
          <button className={button} disabled={!report?.hasMore} onClick={() => setPage(value => value + 1)}>Next</button>
        </nav>
      )}
      {selected && (
        <div className="space-y-3 border-t border-gray-700 pt-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="break-all font-medium">{getFilename(selected.path)} · Step {selected.step}</h2>
            <button className={button} onClick={() => setSelected(undefined)}>Close details</button>
          </div>
          <div className="flex flex-col gap-4 sm:flex-row">
            <ImagePresentation example={selected} />
            <div className="min-w-0 space-y-2">
              <p className="break-all text-gray-400">{selected.path}</p>
              <p className="sm:hidden">Timestep {selected.timestep?.toPrecision(4) ?? '—'} · Earlier mean {selected.baseline.toPrecision(4)}</p>
              <p>Crop {selected.crop_width ?? '—'} × {selected.crop_height ?? '—'} at
                ({selected.crop_x ?? '—'}, {selected.crop_y ?? '—'}).
                {' '}Flips {selected.flip_x ? 'horizontal' : ''}{selected.flip_x && selected.flip_y ? ' and ' : ''}
                {selected.flip_y ? 'vertical' : ''}{!selected.flip_x && !selected.flip_y ? 'none' : ''}.</p>
              <p className="whitespace-pre-wrap break-words">{selected.caption || 'No caption recorded.'}</p>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
