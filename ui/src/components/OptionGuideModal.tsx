'use client';

import { useEffect, useMemo, useState } from 'react';
import { Modal } from '@/components/Modal';
import { apiClient } from '@/utils/api';

// Per-model training option guide. Data: toolkit/option_registry.json via
// /api/option-help; testing/test_option_registry.py keeps its defaults in step
// with the config classes, so nothing here restates a default.

type OptionStatus = 'recommended' | 'measured' | 'experimental' | 'standard';

interface OptionConflict {
  path?: string;
  note?: string;
}

interface OptionEvidence {
  kind: 'commit' | 'test' | 'doc' | 'code' | 'measurement';
  ref?: string;
  note?: string;
}

interface OptionEntry {
  path: string;
  group: string;
  type: string;
  range?: string;
  default: unknown;
  default_note?: string;
  effective_defaults?: { when: Record<string, unknown>; value: unknown }[];
  models: string[];
  origin: 'fork' | 'upstream';
  what: string;
  when: string;
  model_notes?: Record<string, string>;
  requires?: string[];
  conflicts: OptionConflict[];
  status: OptionStatus;
  evidence: OptionEvidence[];
}

interface OptionRegistry {
  statuses: Record<OptionStatus, string>;
  groups: { id: string; label: string; description: string }[];
  options: OptionEntry[];
}

const STATUS_ORDER: OptionStatus[] = ['recommended', 'measured', 'experimental', 'standard'];

const STATUS_CLASSES: Record<OptionStatus, string> = {
  recommended: 'bg-green-900/60 text-green-300 ring-green-700',
  measured: 'bg-blue-900/60 text-blue-300 ring-blue-700',
  experimental: 'bg-amber-900/60 text-amber-300 ring-amber-700',
  standard: 'bg-gray-800 text-gray-300 ring-gray-600',
};

const formatValue = (value: unknown): string => {
  if (value === undefined) return 'unset';
  if (value === null) return 'null';
  if (typeof value === 'string') return value === '' ? '""' : value;
  return JSON.stringify(value);
};

const formatWhen = (when: Record<string, unknown>): string =>
  Object.entries(when)
    .map(([k, v]) => `${k}: ${formatValue(v)}`)
    .join(', ');

// Value the open job sets for a registry path. datasets.* reads the first dataset.
const valueInJob = (process: any, optionPath: string): unknown => {
  if (!process) return undefined;
  let node: any = process;
  for (const part of optionPath.split('.')) {
    if (part === 'datasets' && node === process) {
      node = Array.isArray(process.datasets) ? process.datasets[0] : undefined;
    } else {
      node = node != null && typeof node === 'object' ? node[part] : undefined;
    }
    if (node === undefined) return undefined;
  }
  return node;
};

export const baseArch = (arch: string | undefined | null): string => (arch ? arch.split(':')[0] : '');

function StatusBadge({ status, title }: { status: OptionStatus; title?: string }) {
  return (
    <span
      title={title}
      className={`inline-flex items-center rounded px-1.5 py-0.5 text-[11px] font-medium ring-1 ring-inset ${STATUS_CLASSES[status]}`}
    >
      {status}
    </span>
  );
}

function OptionCard({
  option,
  arch,
  statuses,
  jobValue,
  onJump,
}: {
  option: OptionEntry;
  arch: string;
  statuses: Record<OptionStatus, string>;
  jobValue: unknown;
  onJump: (path: string) => void;
}) {
  const modelNote = option.model_notes?.[arch];
  const effective = (option.effective_defaults || []).filter(e => !('arch' in e.when) || e.when.arch === arch);
  const setInJob = jobValue !== undefined && JSON.stringify(jobValue) !== JSON.stringify(option.default);
  return (
    <div id={`opt-${option.path}`} className="rounded-md border border-gray-800 bg-gray-950/40 p-3 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <code className="font-mono text-gray-100">{option.path}</code>
        <StatusBadge status={option.status} title={statuses[option.status]} />
        {option.origin === 'fork' && <span className="text-[11px] text-gray-500">fork</span>}
        <span className="ml-auto text-xs text-gray-400">
          default <code className="font-mono text-gray-200">{formatValue(option.default)}</code>
          {setInJob && (
            <>
              {' · '}this job <code className="font-mono text-amber-200">{formatValue(jobValue)}</code>
            </>
          )}
        </span>
      </div>
      <p className="mt-1.5 text-gray-200">{option.what}</p>
      <p className="mt-1 text-gray-400">
        <span className="text-gray-500">When: </span>
        {option.when}
      </p>
      {modelNote && <p className="mt-1 text-gray-300">{modelNote}</p>}
      <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 text-xs">
        <dt className="text-gray-500">Type</dt>
        <dd className="text-gray-300">
          {option.type}
          {option.range ? ` · ${option.range}` : ''}
        </dd>
        {(option.default_note || effective.length > 0) && (
          <>
            <dt className="text-gray-500">Default</dt>
            <dd className="text-gray-300">
              {option.default_note && <div>{option.default_note}</div>}
              {effective.map((e, i) => (
                <div key={i}>
                  {formatValue(e.value)} when {formatWhen(e.when)}
                </div>
              ))}
            </dd>
          </>
        )}
        {option.requires && option.requires.length > 0 && (
          <>
            <dt className="text-gray-500">Needs</dt>
            <dd className="text-gray-300">{option.requires.join('; ')}</dd>
          </>
        )}
        {option.conflicts.length > 0 && (
          <>
            <dt className="text-red-400/80">Conflicts</dt>
            <dd className="text-gray-300">
              <ul className="space-y-0.5">
                {option.conflicts.map((c, i) => (
                  <li key={i}>
                    {c.path && (
                      <button
                        type="button"
                        className="font-mono text-red-300 hover:underline"
                        onClick={() => onJump(c.path!)}
                      >
                        {c.path}
                      </button>
                    )}
                    {c.path && c.note ? ': ' : ''}
                    {c.note}
                  </li>
                ))}
              </ul>
            </dd>
          </>
        )}
        <dt className="text-gray-500">Evidence</dt>
        <dd className="text-gray-300">
          {option.evidence.length === 0 ? (
            <span className="text-gray-500">none recorded</span>
          ) : (
            <ul className="space-y-0.5">
              {option.evidence.map((e, i) => (
                <li key={i}>
                  <span className="text-gray-500">{e.kind}</span>{' '}
                  {e.ref && <code className="font-mono text-gray-200">{e.ref}</code>}
                  {e.ref && e.note ? ' · ' : ''}
                  {e.note}
                </li>
              ))}
            </ul>
          )}
        </dd>
      </dl>
    </div>
  );
}

export default function OptionGuideModal({
  isOpen,
  onClose,
  arch,
  archOptions,
  process,
}: {
  isOpen: boolean;
  onClose: () => void;
  arch: string;
  archOptions: { value: string; label: string }[];
  process?: any;
}) {
  const [registry, setRegistry] = useState<OptionRegistry | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedArch, setSelectedArch] = useState(baseArch(arch));
  const [query, setQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<OptionStatus | 'all'>('all');
  const [modelOnly, setModelOnly] = useState(false);

  useEffect(() => {
    if (isOpen) setSelectedArch(baseArch(arch));
  }, [isOpen, arch]);

  useEffect(() => {
    if (!isOpen) return;
    let cancelled = false;
    apiClient
      .get<OptionRegistry & { error?: string }>('/api/option-help')
      .then(res => {
        if (cancelled) return;
        if (res.data.error) setError(res.data.error);
        else {
          setRegistry(res.data);
          setError(null);
        }
      })
      .catch(e => !cancelled && setError(e?.response?.data?.error || e?.message || String(e)));
    return () => {
      cancelled = true;
    };
  }, [isOpen]);

  const visible = useMemo(() => {
    if (!registry) return [];
    const q = query.trim().toLowerCase();
    return registry.options.filter(o => {
      const forModel = o.models.includes(selectedArch);
      if (!forModel && (modelOnly || !o.models.includes('*'))) return false;
      if (statusFilter !== 'all' && o.status !== statusFilter) return false;
      if (!q) return true;
      return [o.path, o.what, o.when, o.model_notes?.[selectedArch] || ''].some(s => s.toLowerCase().includes(q));
    });
  }, [registry, selectedArch, query, statusFilter, modelOnly]);

  const archLabel = archOptions.find(a => a.value === selectedArch)?.label || selectedArch || 'all models';

  const jump = (target: string) => {
    if (!visible.some(o => o.path === target)) {
      setQuery('');
      setStatusFilter('all');
      setModelOnly(false);
    }
    setTimeout(
      () => document.getElementById(`opt-${target}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' }),
      0,
    );
  };

  return (
    <Modal isOpen={isOpen} onClose={onClose} title={`Option guide · ${archLabel}`} size="xl">
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <select
          aria-label="Model"
          value={selectedArch}
          onChange={e => setSelectedArch(e.target.value)}
          className="rounded-md bg-gray-800 px-2 py-1 text-gray-200"
        >
          {archOptions.map(a => (
            <option key={a.value} value={a.value}>
              {a.label}
            </option>
          ))}
        </select>
        <input
          aria-label="Search options"
          type="search"
          value={query}
          onChange={e => setQuery(e.target.value)}
          placeholder="Search, e.g. compile"
          className="min-w-[10rem] flex-1 rounded-md bg-gray-800 px-2 py-1 text-gray-200 placeholder-gray-500"
        />
        <select
          aria-label="Status"
          value={statusFilter}
          onChange={e => setStatusFilter(e.target.value as OptionStatus | 'all')}
          className="rounded-md bg-gray-800 px-2 py-1 text-gray-200"
        >
          <option value="all">All statuses</option>
          {STATUS_ORDER.map(s => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
        <label className="flex items-center gap-1.5 text-gray-300">
          <input type="checkbox" checked={modelOnly} onChange={e => setModelOnly(e.target.checked)} />
          Model-specific only
        </label>
      </div>
      {registry && (
        <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-gray-400">
          {STATUS_ORDER.map(s => (
            <span key={s} className="flex items-center gap-1.5">
              <StatusBadge status={s} />
              {registry.statuses[s]}
            </span>
          ))}
        </div>
      )}
      <div className="mt-3 max-h-[65vh] overflow-y-auto pr-1">
        {error && <p className="text-sm text-red-400">Could not load the option guide: {error}</p>}
        {!error && !registry && <p className="text-sm text-gray-400">Loading…</p>}
        {registry && visible.length === 0 && (
          <p className="text-sm text-gray-400">No options match. Clear the search or status filter.</p>
        )}
        {registry &&
          registry.groups.map(group => {
            const items = visible.filter(o => o.group === group.id);
            if (items.length === 0) return null;
            return (
              <section key={group.id} className="mb-4">
                <h4 className="text-sm font-semibold text-gray-100">{group.label}</h4>
                <p className="mb-2 text-xs text-gray-500">{group.description}</p>
                <div className="space-y-2">
                  {items.map(o => (
                    <OptionCard
                      key={o.path}
                      option={o}
                      arch={selectedArch}
                      statuses={registry.statuses}
                      jobValue={valueInJob(process, o.path)}
                      onJump={jump}
                    />
                  ))}
                </div>
              </section>
            );
          })}
      </div>
    </Modal>
  );
}
