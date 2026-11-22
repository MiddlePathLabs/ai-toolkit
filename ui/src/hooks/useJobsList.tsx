'use client';

import { useEffect, useRef, useState } from 'react';
import { Job } from '@prisma/client';
import { apiClient } from '@/utils/api';
import usePollLoop from '@/hooks/usePollLoop';

type UseJobsListProps = {
  onlyActive?: boolean;
  reloadInterval?: number | null;
  job_type?: string | null;
};

export default function useJobsList({
  onlyActive = false,
  reloadInterval = null,
  job_type = null,
}: UseJobsListProps = {}) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [status, setStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');
  const requestRef = useRef<AbortController | undefined>(undefined);

  const refreshJobs = (force = false) => {
    if (requestRef.current && !force) return;
    requestRef.current?.abort();
    const request = new AbortController();
    requestRef.current = request;
    setStatus('loading');
    const params: Record<string, string> = {};
    if (job_type) {
      params.job_type = job_type;
    }
    if (onlyActive) {
      params.only_active = 'true';
    }
    return apiClient
      .get('/api/jobs', { params, signal: request.signal })
      .then(res => res.data)
      .then(data => {
        if (request.signal.aborted) return;
        if (data.error) {
          console.log('Error fetching jobs:', data.error);
          setStatus('error');
        } else {
          setJobs(data.jobs);
          setStatus('success');
        }
      })
      .catch(error => {
        if (request.signal.aborted) return;
        console.error('Error fetching jobs:', error);
        setStatus('error');
      })
      .finally(() => {
        if (requestRef.current === request) requestRef.current = undefined;
      });
  };
  useEffect(() => () => {
    requestRef.current?.abort();
    requestRef.current = undefined;
  }, []);
  usePollLoop(refreshJobs, reloadInterval);

  return { jobs, setJobs, status, refreshJobs };
}
