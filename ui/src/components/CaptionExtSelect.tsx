'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { apiClient } from '@/utils/api';
import { CreatableSelectInput } from '@/components/formInputs';
import { SelectOption } from '@/types';

export type CaptionExtInfo = { ext: string; count: number };

const BASE_EXTS = ['txt', 'json', 'caption'];

const normExt = (ext: string) => (ext || '').replace(/^\.+/, '').trim();

/**
 * Fetches the caption variants that exist in a dataset (`img.txt`, `img.h3.txt`, ...).
 * Pass a dataset name (dataset page) or an absolute folder path (training config).
 */
export function useCaptionExts(target: { datasetName?: string; folderPath?: string }, refreshToken = 0) {
  const { datasetName, folderPath } = target;
  const [exts, setExts] = useState<CaptionExtInfo[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const reqId = useRef(0);

  const refresh = useCallback(() => {
    if (!datasetName && !folderPath) {
      setExts([]);
      setTotal(0);
      return;
    }
    const id = ++reqId.current;
    setLoading(true);
    apiClient
      .post('/api/datasets/captionExts', folderPath ? { folderPath } : { datasetName })
      .then((res: any) => {
        if (id !== reqId.current) return;
        setExts(res.data.exts || []);
        setTotal(res.data.total || 0);
      })
      .catch(() => {
        if (id !== reqId.current) return;
        setExts([]);
        setTotal(0);
      })
      .finally(() => {
        if (id === reqId.current) setLoading(false);
      });
  }, [datasetName, folderPath]);

  useEffect(() => {
    refresh();
  }, [refresh, refreshToken]);

  return { exts, total, loading, refresh };
}

type Props = {
  value: string;
  onChange: (value: string) => void;
  datasetName?: string;
  folderPath?: string;
  label?: string;
  className?: string;
  docKey?: string;
  /** Bump to re-scan (e.g. after a caption job finishes). */
  refreshToken?: number;
};

/**
 * Caption extension picker that lists the caption variants found in the dataset,
 * with how many media files have each one, plus the common defaults and a custom entry.
 */
export default function CaptionExtSelect({
  value,
  onChange,
  datasetName,
  folderPath,
  label,
  className,
  docKey,
  refreshToken = 0,
}: Props) {
  const { exts, total, loading, refresh } = useCaptionExts({ datasetName, folderPath }, refreshToken);

  const options: SelectOption[] = useMemo(() => {
    const found = new Map(exts.map(e => [e.ext, e.count]));
    const order = [...exts.map(e => e.ext), ...BASE_EXTS.filter(e => !found.has(e))];
    const current = normExt(value);
    if (current && !order.includes(current)) order.push(current);
    return order.map(ext => {
      const count = found.get(ext);
      return {
        value: ext,
        label: count !== undefined ? `${ext}  (${count}/${total})` : `${ext}  (none)`,
      };
    });
  }, [exts, total, value]);

  return (
    <div className={className}>
      <div className="flex items-end gap-1">
        <CreatableSelectInput
          className="flex-1 min-w-0"
          label={label}
          docKey={docKey}
          value={normExt(value)}
          onChange={v => onChange(normExt(v))}
          options={options}
        />
        <button
          type="button"
          onClick={refresh}
          title="Rescan the dataset for caption variants (e.g. img.txt, img.h3.txt)"
          className="shrink-0 h-[38px] px-2 rounded-md text-gray-400 hover:text-gray-100 hover:bg-gray-700"
        >
          <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
        </button>
      </div>
    </div>
  );
}
