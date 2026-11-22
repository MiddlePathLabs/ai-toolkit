'use client';

import { useEffect, useRef, useState } from 'react';
import { apiClient } from '@/utils/api';
import { encodeFilePathForUrl } from '@/utils/basic';

export default function QueueDatasetThumbnail({ jobId, name }: { jobId: string; name: string }) {
  const cell = useRef<HTMLSpanElement>(null);
  const [image, setImage] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const element = cell.current;
    if (!element) return;
    const controller = new AbortController();
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      apiClient.get<{ image: string | null }>(`/api/jobs/${jobId}/dataset-thumbnail`, {
        signal: controller.signal,
      }).then(({ data }) => {
        if (!controller.signal.aborted) setImage(data.image);
      }).catch(() => {});
    });
    observer.observe(element);
    return () => {
      controller.abort();
      observer.disconnect();
    };
  }, [jobId]);

  return (
    <span ref={cell} className="inline-flex h-10 w-12 items-center justify-center align-middle">
      {image && !failed ? (
        <a href={`/api/img/${encodeFilePathForUrl(image)}`} target="_blank" rel="noreferrer"
          aria-label={`Open a dataset image for ${name}`}>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={`/api/img/${encodeFilePathForUrl(image, 'thumb=1')}`} alt=""
            onError={() => setFailed(true)} className="h-10 w-12 rounded object-contain" />
        </a>
      ) : <span className="text-gray-500" aria-label="No image preview">—</span>}
    </span>
  );
}
