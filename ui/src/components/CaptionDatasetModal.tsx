'use client';
import React, { useState, useEffect, useRef } from 'react';
import { Modal } from '@/components/Modal';
import { createGlobalState } from 'react-global-hooks';
import { useFromNull } from '@/hooks/useFromNull';
import { CaptionJobConfig } from '@/types';
import { defaultCaptionJobConfig } from '@/helpers/captionJobConfig';
import { objectCopy } from '@/utils/basic';
import { useNestedState } from '@/utils/hooks';
import { isMac } from '@/helpers/basic';
import useGPUInfo from '@/hooks/useGPUInfo';
import { apiClient } from '@/utils/api';
import { v4 as uuidv4 } from 'uuid';
import { startJob } from '@/utils/jobs';
import { startQueue } from '@/utils/queue';
import CaptionSimpleJob from '@/components/CaptionSimpleJob';
import AdvancedConfigEditor from '@/components/AdvancedConfigEditor';
import { SelectInput } from '@/components/formInputs';
import { Loader2 } from 'lucide-react';

export interface CaptionDatasetModalState {
  datasetPath: string;
  jobId?: string | null;
  cloneId?: string | null;
  defaultCaptionExt?: string;
  // re-caption just these files; settings start from this dataset's last caption job
  onlyFiles?: string[] | null;
  onClose?: () => void;
}

export const captionDatasetModalState = createGlobalState<CaptionDatasetModalState | null>(null);

export const openCaptionDatasetModal = (
  datasetPath: string,
  onClose?: () => void,
  options?: {
    jobId?: string | null;
    cloneId?: string | null;
    defaultCaptionExt?: string;
    onlyFiles?: string[] | null;
  },
) => {
  captionDatasetModalState.set({
    datasetPath,
    onClose,
    jobId: options?.jobId ?? null,
    cloneId: options?.cloneId ?? null,
    defaultCaptionExt: options?.defaultCaptionExt,
    onlyFiles: options?.onlyFiles?.length ? options.onlyFiles : null,
  });
};

const applyOnlyFiles = (config: CaptionJobConfig, datasetPath: string, onlyFiles: string[]) => {
  const caption = config.config.process[0].caption;
  caption.path_to_caption = datasetPath;
  caption.only_files = [...onlyFiles];
  caption.recaption = true;
  return config;
};

const normalizePath = (p: string) =>
  p.replace(/\\/g, '/').replace(/\/+$/, '').toLowerCase();

// Trigger word of the most recently updated training job that trains on datasetPath
// (or a folder inside it). A dataset-level trigger_word wins over the process one.
export const findDatasetTriggerWord = (jobs: any[], datasetPath: string): string | null => {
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
        if (trigger) return trigger;
      }
    }
  }
  return null;
};

export const CaptionDatasetModal: React.FC = () => {
  const [modalInfo, setModalInfo] = captionDatasetModalState.use();
  const [jobConfig, setJobConfig] = useNestedState<CaptionJobConfig>(objectCopy(defaultCaptionJobConfig));
  const [gpuIDs, setGpuIDs] = useState<string | null>(null);
  const [existingJobName, setExistingJobName] = useState<string | null>(null);
  const [hasLoadedExistingJob, setHasLoadedExistingJob] = useState(false);
  const { gpuList, isGPUInfoLoaded } = useGPUInfo();
  const [activeTab, setActiveTab] = useState<'simple' | 'advanced'>('simple');
  const [rawYamlValid, setRawYamlValid] = useState(true);
  const [rawYaml, setRawYaml] = useState<string | undefined>();
  const open = modalInfo !== null;
  const isSavingRef = useRef(false);
  const [isSaving, setIsSaving] = useState(false);
  const showGPUSelect = !isMac();
  const onlyFiles = modalInfo?.onlyFiles ?? null;
  const isLoadingExistingJob = !!(modalInfo?.jobId || modalInfo?.cloneId || onlyFiles) && !hasLoadedExistingJob;
  const showLoadingOverlay = isLoadingExistingJob || isSaving;

  useFromNull(() => {
    // reset the state
    setJobConfig(objectCopy(defaultCaptionJobConfig));
    setActiveTab('simple');
    setRawYaml(undefined);
    setRawYamlValid(true);
    setExistingJobName(null);
    // set the path_to_caption
    if (modalInfo?.datasetPath) {
      setJobConfig(modalInfo.datasetPath, 'config.process[0].caption.path_to_caption');
    }
    // default the caption extension to the current header selection. Editing it
    // here only changes this job, not the header (separate state).
    if (modalInfo?.defaultCaptionExt) {
      setJobConfig(modalInfo.defaultCaptionExt, 'config.process[0].caption.caption_extension');
    }
    if (modalInfo?.onlyFiles) {
      setJobConfig([...modalInfo.onlyFiles], 'config.process[0].caption.only_files');
      setJobConfig(true, 'config.process[0].caption.recaption');
    }
  }, [modalInfo]);

  // fresh caption job: prefill the trigger word from the latest training job using this dataset
  useEffect(() => {
    if (!modalInfo?.datasetPath || modalInfo.jobId || modalInfo.cloneId || modalInfo.onlyFiles) return;
    const datasetPath = modalInfo.datasetPath;
    let cancelled = false;
    apiClient
      .get('/api/jobs', { params: { job_type: 'train' } })
      .then(res => {
        if (cancelled) return;
        const trigger = findDatasetTriggerWord(res.data?.jobs ?? [], datasetPath);
        if (trigger) setJobConfig(trigger, 'config.process[0].caption.trigger_word');
      })
      .catch(error => console.error('Error looking up trigger word:', error));
    return () => {
      cancelled = true;
    };
  }, [modalInfo]);

  // single-file re-caption: start from the settings of this dataset's last caption job
  useEffect(() => {
    if (!modalInfo?.onlyFiles || modalInfo.jobId || modalInfo.cloneId) return;
    const { datasetPath, onlyFiles: files } = modalInfo;
    apiClient
      .get('/api/jobs', { params: { job_ref: datasetPath } })
      .then(res => res.data)
      .then(data => {
        if (!data || data.job_type !== 'caption' || !data.job_config) return;
        const previous = JSON.parse(data.job_config) as CaptionJobConfig;
        if (!previous?.config?.process?.[0]?.caption) return;
        setGpuIDs(data.gpu_ids);
        setJobConfig(applyOnlyFiles(previous, datasetPath, files));
      })
      .catch(error => console.error('Error fetching last caption job:', error))
      .finally(() => setHasLoadedExistingJob(true));
  }, [modalInfo]);

  // clone existing caption job
  useEffect(() => {
    if (modalInfo?.cloneId) {
      apiClient
        .get(`/api/jobs?id=${modalInfo.cloneId}`)
        .then(res => res.data)
        .then(data => {
          setGpuIDs(data.gpu_ids);
          const newJobConfig = JSON.parse(data.job_config);
          newJobConfig.config.name = `${newJobConfig.config.name}_copy`;
          setJobConfig(newJobConfig);
        })
        .catch(error => console.error('Error fetching caption job:', error))
        .finally(() => setHasLoadedExistingJob(true));
    }
  }, [modalInfo?.cloneId]);

  // load existing caption job for editing
  useEffect(() => {
    if (modalInfo?.jobId) {
      apiClient
        .get(`/api/jobs?id=${modalInfo.jobId}`)
        .then(res => res.data)
        .then(data => {
          setGpuIDs(data.gpu_ids);
          setExistingJobName(data.name);
          setJobConfig(JSON.parse(data.job_config));
        })
        .catch(error => console.error('Error fetching caption job:', error))
        .finally(() => setHasLoadedExistingJob(true));
    }
  }, [modalInfo?.jobId]);

  useEffect(() => {
    if (isGPUInfoLoaded) {
      if (gpuIDs === null && gpuList.length > 0) {
        setGpuIDs(`${gpuList[0].index}`);
      }
    }
  }, [gpuList, isGPUInfoLoaded]);

  const handleClose = () => {
    if (modalInfo?.onClose) {
      modalInfo.onClose();
    }
    setHasLoadedExistingJob(false);
    setModalInfo(null);
  };

  const saveJob = async () => {
    if (isSavingRef.current) return;
    if (!rawYamlValid) {
      alert('The YAML editor has syntax errors. Fix them before adding this job to the queue.');
      return;
    }
    if (!modalInfo?.datasetPath) {
      alert('Dataset path is missing. Please try again.');
      return;
    }
    isSavingRef.current = true;
    setIsSaving(true);

    const isEdit = !!modalInfo.jobId;
    // the Advanced tab can rewrite the config; keep a single-file run single-file
    const configToSave = modalInfo.onlyFiles
      ? applyOnlyFiles(objectCopy(jobConfig), modalInfo.datasetPath, modalInfo.onlyFiles)
      : jobConfig;

    apiClient
      .post('/api/jobs', {
        id: isEdit ? modalInfo.jobId : null,
        name: isEdit && existingJobName ? existingJobName : uuidv4(),
        gpu_ids: gpuIDs,
        job_config: configToSave,
        ...(activeTab === 'advanced' && rawYaml !== undefined && !modalInfo.onlyFiles ? { raw_yaml: rawYaml } : {}),
        job_type: 'caption',
        job_ref: modalInfo.datasetPath,
      })
      .then(async res => {
        const jobId = res.data.id;
        await startJob(jobId);
        // start the queue as well
        await startQueue(gpuIDs || '');
        isSavingRef.current = false;
        setIsSaving(false);
        handleClose();
      })
      .catch(error => {
        if (error.response?.data?.code === 'job_running') {
          alert(error.response.data.error);
        } else if (error.response?.status === 409) {
          alert('A caption job for this dataset already exists. Please check your jobs list.');
        } else {
          alert('Failed to save job. Please try again.');
        }
        console.log('Error saving training:', error);
        isSavingRef.current = false;
        setIsSaving(false);
      });
  };

  const tabButtonClass = (tab: 'simple' | 'advanced') =>
    `px-4 py-2 text-sm font-medium border-b-2 transition-colors ${
      activeTab === tab
        ? 'border-blue-500 text-blue-400'
        : 'border-transparent text-gray-400 hover:text-gray-200 hover:border-gray-600'
    }`;

  return (
    <Modal
      isOpen={open}
      onClose={handleClose}
      title={onlyFiles ? (onlyFiles.length === 1 ? 'Re-caption Image' : `Re-caption ${onlyFiles.length} Files`) : 'Caption Dataset'}
      size={activeTab === 'advanced' ? 'xl' : 'lg'}
    >
      <div className="relative space-y-4 text-gray-200">
        {onlyFiles && (
          <p className="text-sm text-gray-400 break-all">
            Replaces the caption for {onlyFiles.length === 1 ? onlyFiles[0].replace(/^.*[\\/]/, '') : `${onlyFiles.length} files`}.
            Settings start from this dataset&apos;s last caption job.
          </p>
        )}
        {showLoadingOverlay && (
          <div className="absolute -left-6 -right-6 -top-4 -bottom-4 z-10 flex items-center justify-center backdrop-blur-sm bg-gray-900/40">
            <Loader2 className="w-10 h-10 text-blue-400 animate-spin" />
          </div>
        )}
        <div className="flex items-center border-b border-gray-700 -mt-2">
          <button type="button" className={tabButtonClass('simple')} onClick={() => setActiveTab('simple')}>
            Simple
          </button>
          <button type="button" className={tabButtonClass('advanced')} onClick={() => setActiveTab('advanced')}>
            Advanced
          </button>
          <div className="flex-1" />
          {activeTab === 'advanced' && showGPUSelect && (
            <div className="pb-2">
              <SelectInput
                value={`${gpuIDs}`}
                onChange={value => setGpuIDs(value)}
                options={gpuList.map((gpu: any) => ({ value: `${gpu.index}`, label: `GPU #${gpu.index}` }))}
              />
            </div>
          )}
        </div>
        <form
          onSubmit={e => {
            e.preventDefault();
            saveJob();
          }}
        >
          {activeTab === 'simple' ? (
            <CaptionSimpleJob
              jobConfig={jobConfig}
              setJobConfig={setJobConfig}
              gpuIDs={gpuIDs}
              setGpuIDs={setGpuIDs}
              gpuList={gpuList}
              showGPUSelect={showGPUSelect}
            />
          ) : (
            <div className="h-[60vh] mt-2">
              <AdvancedConfigEditor
                config={jobConfig}
                setConfig={setJobConfig}
                onRawChange={setRawYaml}
                onValidationChange={valid => setRawYamlValid(valid)}
              />
            </div>
          )}

          <div className="mt-6 flex justify-end space-x-3">
            <button
              type="button"
              className="rounded-md bg-gray-700 px-4 py-2 text-gray-200 hover:bg-gray-600 focus:outline-none focus:ring-2 focus:ring-gray-500"
              onClick={handleClose}
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={!rawYamlValid || isSaving}
              className="rounded-md bg-blue-600 px-4 py-2 text-white hover:bg-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              Add to Queue
            </button>
          </div>
        </form>
      </div>
    </Modal>
  );
};
