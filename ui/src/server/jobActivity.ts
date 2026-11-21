import type { Job } from '@prisma/client';

export const isProcessAlive = (pid: number): boolean => {
  if (!Number.isSafeInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return typeof error === 'object' && error !== null && 'code' in error && error.code === 'EPERM';
  }
};

export const isJobActive = ({ status, pid }: Pick<Job, 'status' | 'pid'>): boolean =>
  status === 'running' || status === 'stopping' ||
  // The stop route may mark a row stopped while its process is still shutting down.
  (status === 'stopped' && pid !== null && isProcessAlive(pid));
