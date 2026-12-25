'use client';
import { useEffect, useMemo } from 'react';
import {
  ModelArch,
  quantizationOptions,
  defaultQtype,
  jobTypeOptions,
  resumeModeOptions,
  SampleTags,
  getPromptBoxFormat,
} from './options';
import { useModelArchs } from '@/extensions/modelArchs';
import { defaultCompileOptions, defaultDatasetConfig } from './jobConfig';
import { GroupedSelectOption, JobConfig, SelectOption } from '@/types';
import { objectCopy, tagsToObj, objToTags } from '@/utils/basic';
import {
  TextInput,
  TextAreaInput,
  SelectInput,
  Checkbox,
  FormGroup,
  NumberInput,
  SliderInput,
  CreatableSelectInput,
  AdvancedFold,
} from '@/components/formInputs';
import Card from '@/components/Card';
import CaptionExtSelect from '@/components/CaptionExtSelect';
import IdentityIsolationPanel from '@/components/IdentityIsolationPanel';
import { X, Copy, Wand2, SquareDashed, Info } from 'lucide-react';
import { openDoc } from '@/components/DocModal';
import { openUpsamplePromptsModal, toAspectRatio } from '@/components/UpsamplePromptsModal';
import { openPromptBoxEditor } from '@/components/PromptBoxEditorModal';
import AddSingleImageModal, { openAddImageModal } from '@/components/AddSingleImageModal';
import SampleControlImage from '@/components/SampleControlImage';
import { FlipHorizontal2, FlipVertical2 } from 'lucide-react';
import { buildModelArchChange } from './utils';
import { IoFlaskSharp } from 'react-icons/io5';
import { isMac } from '@/helpers/basic';
import {
  depthModelOptions,
  getDepthToggleUpdates,
  isLowVramLocked,
} from './depthUiPolicy';
import {
  getBackwardOptions,
  getBackwardWarning,
  getInt8BackwardBlockReason,
  isKrea2,
  keepSupportedBackward,
} from './convrotBackwardPolicy';
type Props = {
  jobConfig: JobConfig;
  setJobConfig: (value: any, key?: string) => void;
  status: 'idle' | 'validating' | 'saving' | 'success' | 'error';
  handleSubmit: (event: React.FormEvent<HTMLFormElement>) => void;
  runId: string | null;
  gpuIDs: string | null;
  setGpuIDs: (value: string | null) => void;
  gpuList: any;
  datasetOptions: any;
  isLoading?: boolean;
};

const isDev = process.env.NODE_ENV === 'development';

function csvList(value?: string[] | null): string {
  return (value ?? []).join(', ');
}

function parseCsvList(value: string): string[] {
  return value.split(',').map(s => s.trim()).filter(Boolean);
}

// Auto recaption only rewrites photo datasets; keep in sync with
// dataset_recaption_block_reason in toolkit/recaption.py.
function isPhotoDataset(dataset: { do_audio?: boolean | null; num_frames?: number | null }): boolean {
  return !dataset.do_audio && (dataset.num_frames ?? 1) <= 1;
}


export default function SimpleJob({
  jobConfig,
  setJobConfig,
  handleSubmit,
  status,
  runId,
  gpuIDs,
  setGpuIDs,
  gpuList,
  datasetOptions,
  isLoading,
}: Props) {
  const { archs: modelArchs, groupedModelOptions } = useModelArchs();
  const modelArch = useMemo(() => {
    return modelArchs.find(a => a.name === jobConfig.config.process[0].model.arch) as ModelArch;
  }, [modelArchs, jobConfig.config.process[0].model.arch]);
  const modelConfig = jobConfig.config.process[0].model;
  const int8BackwardBlocked = getInt8BackwardBlockReason(modelConfig);
  const backwardWarning = getBackwardWarning(modelConfig);
  // archs whose prompts carry boxes get the prompt box editor
  const promptBoxFormat = getPromptBoxFormat(modelArch);

  const jobType = useMemo(() => {
    return jobTypeOptions.find(j => j.value === jobConfig.config.process[0].type);
  }, [jobConfig.config.process[0].type]);

  const weightNoise = jobConfig.config.process[0].train.weight_noise;
  const gradientNoise = jobConfig.config.process[0].train.gradient_noise;
  const trainConfig = jobConfig.config.process[0].train;
  const adaptiveLrEnabled = Boolean(trainConfig.per_image_adaptive_lr || trainConfig.per_image_adaptive_lr_stats_only);
  const recaptionConfig = trainConfig.per_image_adaptive_lr_recaption;
  // cached embeddings can't encode a new caption mid-run, so proposals are forced
  const recaptionProposalsForced = Boolean(
    trainConfig.cache_text_embeddings ||
      jobConfig.config.process[0].datasets.some(
        dataset => 'cache_text_embeddings' in dataset && dataset.cache_text_embeddings,
      ),
  );
  // Stats Only defaults to proposals; only an explicit false applies captions live
  const recaptionStatsOnly = Boolean(trainConfig.per_image_adaptive_lr_stats_only);
  const recaptionProposalsChecked =
    recaptionProposalsForced ||
    (recaptionStatsOnly ? recaptionConfig?.proposals_only !== false : Boolean(recaptionConfig?.proposals_only));

  const depthConfig = jobConfig.config.process[0].depth_consistency;
  const depthEnabled = (depthConfig?.loss_weight ?? 0) > 0;
  const normalConfig = jobConfig.config.process[0].normal_id;
  const normalEnabled = (normalConfig?.loss_weight ?? 0) > 0;
  const bodyProportionConfig = jobConfig.config.process[0].body_proportion;
  const bodyProportionEnabled = (bodyProportionConfig?.loss_weight ?? 0) > 0;
  const faceIdConfig = jobConfig.config.process[0].face_id;
  const faceIdEnabled = (faceIdConfig?.identity_loss_weight ?? 0) > 0;
  const subjectMaskConfig = jobConfig.config.process[0].subject_mask;
  const subjectMaskEnabled = subjectMaskConfig?.enabled ?? false;
  const bodyShapeConfig = jobConfig.config.process[0].body_shape;
  const bodyShapeEnabled = (bodyShapeConfig?.loss_weight ?? 0) > 0;
  const vaeAnchorConfig = jobConfig.config.process[0].vae_anchor;
  const vaeAnchorEnabled = (vaeAnchorConfig?.loss_weight ?? 0) > 0;
  // a positive per-dataset override activates the anchor on its own, and then
  // the Flux 2 checkpoint path is required even with the global weight at 0
  const anyDatasetVaeAnchorWeight = jobConfig.config.process[0].datasets.some(
    dataset => (dataset.vae_anchor_loss_weight ?? 0) > 0,
  );
  // any activation path (not just the Enable checkbox) requires Low VRAM off;
  // dataset-only activation would otherwise submit low_vram: true and die in
  // trainer preflight
  useEffect(() => {
    if (vaeAnchorEnabled || anyDatasetVaeAnchorWeight) {
      if (jobConfig.config.process[0].model.low_vram) {
        setJobConfig(false, 'config.process[0].model.low_vram');
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [vaeAnchorEnabled, anyDatasetVaeAnchorWeight]);
  const globalLossSplit = jobConfig.config.process[0].train.loss_split;
  const globalSplitUi =
    globalLossSplit === undefined ? 'auto' : globalLossSplit === null ? 'off' : 'diffusion_depth';

  const disableSections = useMemo(() => {
    let sections: string[] = [];
    if (modelArch?.disableSections) {
      sections = sections.concat(modelArch.disableSections);
    }
    if (jobType?.disableSections) {
      sections = sections.concat(jobType.disableSections);
    }
    return sections;
  }, [modelArch, jobType]);

  const isVideoModel = !!(modelArch?.group === 'video');
  const isAudioModel = !!(modelArch?.group === 'audio');
  // text-generating models: samples are media in, text out (no size)
  const isLlmModel = !!(modelArch?.group === 'llm');

  const taggedSampleArr: Record<string, any>[] | null = useMemo(() => {
    if (!modelArch) return null;
    if (!modelArch.sampleTags) return null;
    if (!jobConfig.config.process[0].sample.samples) return null;
    let sampleArr: any[] = [];
    for (let i = 0; i < jobConfig.config.process[0].sample.samples.length; i++) {
      const taggedPrompt = jobConfig.config.process[0].sample.samples[i].prompt;
      const tagsObj = tagsToObj(taggedPrompt);
      sampleArr.push(tagsObj);
    }
    return sampleArr;
  }, [modelArch, jobConfig.config.process[0].sample.samples]);

  const modelArchTagSections: SampleTags[] | null = useMemo(() => {
    if (!modelArch?.sampleTags) return null;
    const maxPerGroup = 5;
    let sections: SampleTags[] = [];
    let subSection: SampleTags = {};
    for (const [tagKey, tag] of Object.entries(modelArch.sampleTags)) {
      if ((tag.full && Object.keys(subSection).length > 0) || Object.keys(subSection).length >= maxPerGroup) {
        // reset the sub section build if the next tag is full or max per group is reached
        sections.push(subSection);
        subSection = {};
      }
      subSection[tagKey] = tag;
      if (tag.full) {
        // if the tag is full, push the section immediately and reset the sub section build
        sections.push(subSection);
        subSection = {};
      }
    }
    if (Object.keys(subSection).length > 0) {
      sections.push(subSection);
    }
    return sections.length > 0 ? sections : null;
  }, [modelArch]);

  const numTopCards = useMemo(() => {
    let count = 4; // job settings, model config, target config, save config
    if (modelArch?.additionalSections?.includes('model.multistage')) {
      count += 1; // add multistage card
    }
    if (!disableSections.includes('model.quantize')) {
      count += 1; // add quantization card
    }
    if (!disableSections.includes('slider')) {
      count += 1; // add slider card
    }
    return count;
  }, [modelArch, disableSections]);

  let topBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 xl:grid-cols-4 gap-6';

  if (numTopCards == 5) {
    topBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5 gap-6';
  }
  if (numTopCards == 6) {
    topBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-3 2xl:grid-cols-6 gap-6';
  }

  const numTrainingCols = useMemo(() => {
    let count = 4;
    if (!disableSections.includes('train.diff_output_preservation')) {
      count += 1;
    }
    return count;
  }, [disableSections]);

  let trainingBarClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6';

  if (numTrainingCols == 5) {
    trainingBarClass = 'grid grid-cols-1 md:grid-cols-3 lg:grid-cols-5 gap-6';
  }

  const transformerQuantizationOptions: GroupedSelectOption[] | SelectOption[] = useMemo(() => {
    const hasARA = modelArch?.accuracyRecoveryAdapters && Object.keys(modelArch.accuracyRecoveryAdapters).length > 0;
    if (!hasARA) {
      return quantizationOptions;
    }
    let newQuantizationOptions = [
      {
        label: 'Standard',
        options: [quantizationOptions[0], quantizationOptions[1]],
      },
    ];

    // add ARAs if they exist for the model
    let ARAs: SelectOption[] = [];
    if (modelArch.accuracyRecoveryAdapters) {
      for (const [label, value] of Object.entries(modelArch.accuracyRecoveryAdapters)) {
        ARAs.push({ value, label });
      }
    }
    if (ARAs.length > 0) {
      newQuantizationOptions.push({
        label: 'Accuracy Recovery Adapters',
        options: ARAs,
      });
    }

    let additionalQuantizationOptions: SelectOption[] = [];
    // add the quantization options if they are not already included
    for (let i = 2; i < quantizationOptions.length; i++) {
      const option = quantizationOptions[i];
      additionalQuantizationOptions.push(option);
    }
    if (additionalQuantizationOptions.length > 0) {
      newQuantizationOptions.push({
        label: 'Additional Quantization Options',
        options: additionalQuantizationOptions,
      });
    }
    return newQuantizationOptions;
  }, [modelArch]);

  const showGPUSelect = !isMac();

  // Second-GPU companion (toolkit/companion.py)
  const companion = jobConfig.config.process[0].companion;
  const companionMode = companion?.mode ?? 'off';
  const companionGpu = `${companion?.gpu ?? ''}`;
  const companionTrains = companionMode === 'helper' || companionMode === 'helper_previews';
  const companionRenders = companionMode === 'previews' || companionMode === 'helper_previews';
  const secondGpuOptions = (gpuList ?? []).filter((gpu: any) => `${gpu.index}` !== `${gpuIDs}`);
  const companionNotes: string[] = [];
  if (companionMode !== 'off') {
    if (companionGpu === `${gpuIDs}`) {
      companionNotes.push('The second GPU must differ from the training GPU.');
    }
    const train = jobConfig.config.process[0].train as any;
    if (companionTrains) {
      if ((train.batch_size ?? 1) !== 1) companionNotes.push('Training helper needs Batch Size 1.');
      if ((train.gradient_accumulation ?? 1) !== 1 || (train.gradient_accumulation_steps ?? 1) !== 1) {
        companionNotes.push('Training helper needs Gradient Accumulation 1.');
      }
      if (train.ema_config?.use_ema) companionNotes.push('Training helper needs EMA off.');
    }
    if (companionRenders) {
      if (!jobConfig.config.process[0].network) companionNotes.push('Previews offload needs a LoRA/LoKr network.');
      if (train.disable_sampling) companionNotes.push('Sampling is disabled, so there is nothing to offload.');
    }
  }

  const validationConfig = jobConfig.config.process[0].train.validation_config;

  let numDatasetCols = 4;
  let numSampleTopCols = 4;
  let datasetStyleClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6';
  let sampleTopStyleClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6';
  if (isVideoModel) {
    numSampleTopCols += 1;
  }
  if (isAudioModel) {
    numDatasetCols -= 1;
    numSampleTopCols -= 1;
  }
  if (isLlmModel) {
    numSampleTopCols -= 1;
  }
  if (numDatasetCols == 3) {
    datasetStyleClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6';
  }
  if (numSampleTopCols == 5) {
    sampleTopStyleClass = 'grid grid-cols-1 md:grid-cols-3 lg:grid-cols-5 gap-6';
  }
  if (numSampleTopCols == 3) {
    sampleTopStyleClass = 'grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6';
  }
  return (
    <>
      <form
        onSubmit={handleSubmit}
        className={`space-y-8 relative ${isLoading ? 'pointer-events-none opacity-50' : ''}`}
      >
        {isLoading && (
          <div className="absolute inset-0 z-50 flex items-center justify-center">
            <div className="flex flex-col items-center gap-3">
              <div className="h-8 w-8 animate-spin rounded-full border-4 border-gray-400 border-t-blue-500" />
              <span className="text-sm text-gray-400">Loading...</span>
            </div>
          </div>
        )}
        <div className={topBarClass}>
          <Card title="Job">
            <TextInput
              label="Training Name"
              value={jobConfig.config.name}
              docKey="config.name"
              onChange={value => setJobConfig(value, 'config.name')}
              placeholder="Enter training name"
              disabled={runId !== null}
              required
            />
            {showGPUSelect && (
              <SelectInput
                label="GPU ID"
                value={`${gpuIDs}`}
                docKey="gpuids"
                onChange={value => setGpuIDs(value)}
                options={gpuList.map((gpu: any) => ({ value: `${gpu.index}`, label: `GPU #${gpu.index}` }))}
              />
            )}
            {showGPUSelect && secondGpuOptions.length > 0 && (
              <>
                <SelectInput
                  label="Second GPU"
                  value={companionMode === 'off' ? '' : companionGpu}
                  docKey="config.process[0].companion.gpu"
                  className="pt-2"
                  onChange={value => {
                    if (!value) {
                      setJobConfig(undefined, 'config.process[0].companion');
                    } else {
                      setJobConfig(
                        {
                          mode: companionMode === 'off' ? 'previews' : companionMode,
                          gpu: value,
                          ...(companion?.frac !== undefined ? { frac: companion.frac } : {}),
                          ...(companion?.preview_qtype ? { preview_qtype: companion.preview_qtype } : {}),
                        },
                        'config.process[0].companion',
                      );
                    }
                  }}
                  options={[
                    { value: '', label: 'None' },
                    ...secondGpuOptions.map((gpu: any) => ({
                      value: `${gpu.index}`,
                      label: `GPU #${gpu.index}${gpu.name ? ` - ${gpu.name}` : ''}`,
                    })),
                  ]}
                />
                {companionMode !== 'off' && (
                  <>
                    <SelectInput
                      label="Use second GPU for"
                      value={companionMode}
                      docKey="config.process[0].companion.mode"
                      className="pt-2"
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].companion.mode');
                        // a training helper has to use the training quantization
                        if (value !== 'previews') setJobConfig(undefined, 'config.process[0].companion.preview_qtype');
                      }}
                      options={[
                        { value: 'previews', label: 'Previews (training never pauses to sample)' },
                        { value: 'helper', label: 'Training helper (faster training)' },
                        { value: 'helper_previews', label: 'Helper + previews' },
                      ]}
                    />
                    {companionMode === 'previews' && (
                      <SelectInput
                        label="Preview quantization"
                        value={companion?.preview_qtype ?? ''}
                        docKey="config.process[0].companion.preview_qtype"
                        className="pt-2"
                        onChange={value =>
                          setJobConfig(value || undefined, 'config.process[0].companion.preview_qtype')
                        }
                        options={[
                          { value: '', label: 'Same as training' },
                          ...quantizationOptions.filter(option => option.value !== ''),
                        ]}
                      />
                    )}
                    {companionTrains && (
                      <NumberInput
                        label="Helper share"
                        value={companion?.frac ?? 0.5}
                        docKey="config.process[0].companion.frac"
                        className="pt-2"
                        onChange={value => setJobConfig(value ?? 0.5, 'config.process[0].companion.frac')}
                        min={0.25}
                        max={0.75}
                      />
                    )}
                    {companionNotes.length > 0 && (
                      <div className="pt-2 text-xs text-amber-400 space-y-1">
                        {companionNotes.map(note => (
                          <p key={note}>{note}</p>
                        ))}
                      </div>
                    )}
                  </>
                )}
              </>
            )}
            {disableSections.includes('trigger_word') ? null : (
              <TextInput
                label="Trigger Word"
                value={jobConfig.config.process[0].trigger_word || ''}
                docKey="config.process[0].trigger_word"
                onChange={(value: string | null) => {
                  if (value?.trim() === '') {
                    value = null;
                  }
                  setJobConfig(value, 'config.process[0].trigger_word');
                }}
                placeholder=""
                required
              />
            )}
          </Card>

          {/* Model Configuration Section */}
          <Card title="Model">
            <SelectInput
              label="Model Architecture"
              value={jobConfig.config.process[0].model.arch}
              docKey="config.process[0].model.arch"
              onChange={value => {
                const candidate = buildModelArchChange(
                  modelArchs,
                  jobConfig.config.process[0].model.arch,
                  value,
                  jobConfig,
                );
                if (candidate) setJobConfig(candidate);
              }}
              options={groupedModelOptions}
            />
            <TextInput
              label="Name or Path"
              value={jobConfig.config.process[0].model.name_or_path}
              docKey="config.process[0].model.name_or_path"
              onChange={(value: string | null) => {
                if (value?.trim() === '') {
                  value = null;
                }
                setJobConfig(value, 'config.process[0].model.name_or_path');
              }}
              placeholder=""
              required
            />
            {modelArch?.additionalSections?.includes('model.model_kwargs.instruction') && (
              <TextAreaInput
                label="LLM Prompt"
                className="pt-2"
                rows={2}
                docKey="model.model_kwargs.instruction"
                value={jobConfig.config.process[0].model.model_kwargs?.instruction ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.instruction')}
                placeholder="Describe this in detail."
                required
              />
            )}
            {modelArch?.additionalSections?.includes('model.assistant_lora_path') && (
              <TextInput
                label="Training Adapter Path"
                value={jobConfig.config.process[0].model.assistant_lora_path ?? ''}
                docKey="config.process[0].model.assistant_lora_path"
                onChange={(value: string | undefined) => {
                  if (value?.trim() === '') {
                    value = undefined;
                  }
                  setJobConfig(value, 'config.process[0].model.assistant_lora_path');
                }}
                placeholder=""
              />
            )}
            {modelArch?.additionalSections?.includes('model.unconditional_lora_path') && (
              <TextInput
                label="Unconditional Adapter Path"
                value={jobConfig.config.process[0].model.unconditional_lora_path ?? ''}
                docKey="config.process[0].model.unconditional_lora_path"
                onChange={(value: string | undefined) => {
                  if (value?.trim() === '') {
                    value = undefined;
                  }
                  setJobConfig(value, 'config.process[0].model.unconditional_lora_path');
                }}
                placeholder=""
              />
            )}
            {modelArch?.customModelSelectOptions?.map(customOption =>
              customOption.type === 'checkbox' ? (
                <Checkbox
                  key={customOption.label}
                  label={customOption.label}
                  checked={customOption.getValue(jobConfig)}
                  doc={customOption.doc}
                  onChange={value => customOption.onChange(value, jobConfig, setJobConfig)}
                />
              ) : (
                <SelectInput
                  key={customOption.label}
                  label={customOption.label}
                  value={customOption.getValue(jobConfig) ?? ''}
                  doc={customOption.doc}
                  onChange={value => customOption.onChange(value, jobConfig, setJobConfig)}
                  options={customOption.options}
                />
              ),
            )}
            {modelArch?.modelNotes && (
              <div className="pt-2">
                <button
                  type="button"
                  onClick={() => {
                    const gateUrl = modelArch.gateUrl as string;
                    openDoc({
                      title: `Notes - ${modelArch.label}`,
                      description: <div className="space-y-3">{modelArch.modelNotes}</div>,
                    });
                  }}
                  className="w-full flex items-center gap-2 rounded-md bg-blue-950/60 border border-blue-800 px-3 py-2 text-sm text-blue-200 hover:bg-blue-900/60 text-left"
                >
                  <Info className="w-4 h-4 shrink-0 text-blue-400" />
                  <span>Model notes</span>
                </button>
              </div>
            )}
            {modelArch?.gateUrl && (
              <div className="pt-2">
                <button
                  type="button"
                  onClick={() => {
                    const gateUrl = modelArch.gateUrl as string;
                    openDoc({
                      title: 'Gated Model',
                      description: (
                        <div className="space-y-3">
                          <p>
                            This model is gated on Huggingface. Before you can use it, you will need to accept the model
                            terms on the model page:
                          </p>
                          <p>
                            <a
                              href={gateUrl}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-blue-400 hover:text-blue-300 underline"
                            >
                              {gateUrl}
                            </a>
                          </p>
                          <p>
                            You will also need to create a Huggingface{' '}
                            <a
                              href="https://huggingface.co/settings/tokens"
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-blue-400 hover:text-blue-300 underline"
                            >
                              read token
                            </a>{' '}
                            and add it on the{' '}
                            <a href="/settings" className="text-blue-400 hover:text-blue-300 underline">
                              settings page
                            </a>
                            .
                          </p>
                        </div>
                      ),
                    });
                  }}
                  className="w-full flex items-center gap-2 rounded-md bg-yellow-950/60 border border-yellow-800 px-3 py-2 text-sm text-yellow-200 hover:bg-yellow-900/60 text-left"
                >
                  <Info className="w-4 h-4 shrink-0 text-yellow-400" />
                  <span>
                    Gated model. <span className="underline">Learn more.</span>
                  </span>
                </button>
              </div>
            )}
            {modelArch?.additionalSections?.includes('model.low_vram') && (
              <FormGroup label="Options">
                <Checkbox
                  label="Low VRAM"
                  checked={jobConfig.config.process[0].model.low_vram}
                  onChange={value => setJobConfig(value, 'config.process[0].model.low_vram')}
                  disabled={isLowVramLocked(
                    depthEnabled || normalEnabled || bodyProportionEnabled || faceIdEnabled || bodyShapeEnabled || vaeAnchorEnabled
                  )}
                />
              </FormGroup>
            )}
            {modelArch?.additionalSections?.includes('model.model_kwargs.kv_cache') && (
              <Checkbox
                label="KV Cache"
                docKey="model.model_kwargs.kv_cache"
                checked={jobConfig.config.process[0].model.model_kwargs.kv_cache || false}
                onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.kv_cache')}
              />
            )}
            {modelArch?.additionalSections?.includes('model.qie.match_target_res') && (
              <Checkbox
                label="Match Target Res"
                docKey="model.qie.match_target_res"
                checked={jobConfig.config.process[0].model.model_kwargs.match_target_res}
                onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.match_target_res')}
              />
            )}
            {modelArch?.additionalSections?.includes('model.layer_offloading') && !isMac() && (
              <>
                <Checkbox
                  label={
                    <>
                      Layer Offloading <IoFlaskSharp className="inline text-yellow-500" name="Experimental" />{' '}
                    </>
                  }
                  checked={jobConfig.config.process[0].model.layer_offloading || false}
                  onChange={value => setJobConfig(value, 'config.process[0].model.layer_offloading')}
                  docKey="model.layer_offloading"
                />
                {jobConfig.config.process[0].model.layer_offloading && (
                  <div className="pt-2">
                    <SliderInput
                      label="Transformer Offload %"
                      value={Math.round(
                        (jobConfig.config.process[0].model.layer_offloading_transformer_percent ?? 1) * 100,
                      )}
                      onChange={value =>
                        setJobConfig(value * 0.01, 'config.process[0].model.layer_offloading_transformer_percent')
                      }
                      min={0}
                      max={100}
                      step={1}
                    />
                    <SliderInput
                      label="Text Encoder Offload %"
                      value={Math.round(
                        (jobConfig.config.process[0].model.layer_offloading_text_encoder_percent ?? 1) * 100,
                      )}
                      onChange={value =>
                        setJobConfig(value * 0.01, 'config.process[0].model.layer_offloading_text_encoder_percent')
                      }
                      min={0}
                      max={100}
                      step={1}
                    />
                  </div>
                )}
              </>
            )}
            <AdvancedFold hint="VAE and text encoder paths">
              <TextInput
                label="VAE Path"
                docKey="model.vae_path"
                value={jobConfig.config.process[0].model.vae_path ?? ''}
                onChange={value =>
                  setJobConfig(value.trim() === '' ? undefined : value, 'config.process[0].model.vae_path')
                }
                placeholder="optional"
              />
              <TextInput
                label="Text Encoder Path"
                className="pt-2"
                docKey="model.te_name_or_path"
                value={jobConfig.config.process[0].model.te_name_or_path ?? ''}
                onChange={value =>
                  setJobConfig(value.trim() === '' ? undefined : value, 'config.process[0].model.te_name_or_path')
                }
                placeholder="optional"
              />
              <TextInput
                label="Extras Path"
                className="pt-2"
                docKey="model.extras_name_or_path"
                value={jobConfig.config.process[0].model.extras_name_or_path ?? ''}
                onChange={value =>
                  setJobConfig(value.trim() === '' ? undefined : value, 'config.process[0].model.extras_name_or_path')
                }
                placeholder="optional"
              />
            </AdvancedFold>
          </Card>
          {disableSections.includes('model.quantize') ? null : (
            <Card title="Quantize / Compile">
              <SelectInput
                label="Transformer"
                value={jobConfig.config.process[0].model.quantize ? jobConfig.config.process[0].model.qtype : ''}
                onChange={value => {
                  const quantize = value !== '';
                  if (value === '') {
                    setJobConfig(false, 'config.process[0].model.quantize');
                    value = defaultQtype;
                  } else {
                    setJobConfig(true, 'config.process[0].model.quantize');
                  }
                  setJobConfig(value, 'config.process[0].model.qtype');
                  const model = jobConfig.config.process[0].model;
                  if (model.convrot8_backward !== keepSupportedBackward({ ...model, quantize, qtype: value })) {
                    setJobConfig(undefined, 'config.process[0].model.convrot8_backward');
                  }
                }}
                options={transformerQuantizationOptions}
              />
              {((isKrea2(modelConfig.arch) && !isMac()) || (modelConfig.convrot8_backward ?? 'native') !== 'native') && (
                <>
                  <SelectInput
                    label="ConvRot8 Backward"
                    docKey="model.convrot8_backward"
                    value={modelConfig.convrot8_backward ?? 'native'}
                    // stays usable when a loaded config holds a mode it can't run, so it can be reset
                    disabled={int8BackwardBlocked !== null && (modelConfig.convrot8_backward ?? 'native') === 'native'}
                    onChange={value =>
                      setJobConfig(
                        value === 'native' ? undefined : value,
                        'config.process[0].model.convrot8_backward',
                      )
                    }
                    options={
                      int8BackwardBlocked === null
                        ? getBackwardOptions(modelConfig.convrot8_backward)
                        : getBackwardOptions(modelConfig.convrot8_backward).filter(
                            option => option.value === 'native' || option.value === modelConfig.convrot8_backward,
                          )
                    }
                  />
                  {(int8BackwardBlocked ?? backwardWarning) && (
                    <div className="text-xs text-gray-400">{int8BackwardBlocked ?? backwardWarning}</div>
                  )}
                </>
              )}
              {!disableSections.includes('model.quantize_te') && !isLlmModel && (
                <SelectInput
                  label="Text Encoder"
                  value={
                    jobConfig.config.process[0].model.quantize_te ? jobConfig.config.process[0].model.qtype_te : ''
                  }
                  onChange={value => {
                    if (value === '') {
                      setJobConfig(false, 'config.process[0].model.quantize_te');
                      value = defaultQtype;
                    } else {
                      setJobConfig(true, 'config.process[0].model.quantize_te');
                    }
                    setJobConfig(value, 'config.process[0].model.qtype_te');
                  }}
                  options={quantizationOptions}
                />
              )}
{jobConfig.config.process[0].model.quantize && (
                <TextInput
                  label="Quantize Exclude"
                  className="pt-2"
                  docKey="model.quantize_exclude"
                  value={csvList(jobConfig.config.process[0].model.quantize_kwargs?.exclude)}
                  onChange={value =>
                    setJobConfig(parseCsvList(value), 'config.process[0].model.quantize_kwargs.exclude')
                  }
                  placeholder="layer name fragments"
                />
              )}
                            {!isLlmModel && (
                <>
                  <FormGroup label="Compile Options">
                    <></>
                  </FormGroup>
                  <Checkbox
                    label="Compile Model"
                    className="pt-2"
                    docKey="model.compile"
                    checked={jobConfig.config.process[0].model.compile || false}
                    onChange={value => {
                      setJobConfig(value, 'config.process[0].model.compile');
                      if (value) {
                        for (const key in defaultCompileOptions) {
                          setJobConfig((defaultCompileOptions as any)[key], `config.process[0].model.${key}`);
                        }
                      } else {
                        for (const key in defaultCompileOptions) {
                          setJobConfig(undefined, `config.process[0].model.${key}`);
                        }
                        setJobConfig(undefined, 'config.process[0].model.compile_mode');
                        setJobConfig(undefined, 'config.process[0].model.compile_fullgraph');
                        setJobConfig(undefined, 'config.process[0].model.compile_dynamic');
                        setJobConfig(undefined, 'config.process[0].model.cache_size_limit');
                      }
                    }}
                  />
                </>
              )}
{jobConfig.config.process[0].model.compile && (
                <>
                  <SelectInput
                    label="Compile Mode"
                    className="pt-2"
                    docKey="model.compile_mode"
                    value={jobConfig.config.process[0].model.compile_mode ?? 'default'}
                    onChange={value => setJobConfig(value, 'config.process[0].model.compile_mode')}
                    options={[
                      { value: 'default', label: 'Default' },
                      { value: 'lite', label: 'Lite' },
                      { value: 'reduce-overhead', label: 'Reduce Overhead' },
                      { value: 'max-autotune', label: 'Max Autotune' },
                      { value: 'max-autotune-no-cudagraphs', label: 'Max Autotune (no CUDA graphs)' },
                    ]}
                  />
                  <Checkbox
                    label="Compile Fullgraph"
                    className="pt-2"
                    docKey="model.compile_fullgraph"
                    checked={jobConfig.config.process[0].model.compile_fullgraph || false}
                    onChange={value => setJobConfig(value, 'config.process[0].model.compile_fullgraph')}
                  />
                  <Checkbox
                    label="Compile Dynamic"
                    className="pt-2"
                    docKey="model.compile_dynamic"
                    checked={(jobConfig.config.process[0].model.compile_dynamic ?? true) !== false}
                    onChange={value => setJobConfig(value, 'config.process[0].model.compile_dynamic')}
                  />
                  <NumberInput
                    label="Compile Cache Limit"
                    className="pt-2"
                    docKey="model.cache_size_limit"
                    value={jobConfig.config.process[0].model.cache_size_limit ?? null}
                    onChange={value => setJobConfig(value, 'config.process[0].model.cache_size_limit')}
                    placeholder="default"
                    min={1}
                    allowEmpty
                  />
                </>
              )}
            </Card>
          )}
          {modelArch?.additionalSections?.includes('model.multistage') && (
            <Card title="Multistage">
              <FormGroup label="Stages to Train" docKey={'model.multistage'}>
                <Checkbox
                  label="High Noise"
                  checked={jobConfig.config.process[0].model.model_kwargs?.train_high_noise || false}
                  onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.train_high_noise')}
                />
                <Checkbox
                  label="Low Noise"
                  checked={jobConfig.config.process[0].model.model_kwargs?.train_low_noise || false}
                  onChange={value => setJobConfig(value, 'config.process[0].model.model_kwargs.train_low_noise')}
                />
              </FormGroup>
              <NumberInput
                label="Switch Every"
                value={jobConfig.config.process[0].train.switch_boundary_every}
                onChange={value => setJobConfig(value, 'config.process[0].train.switch_boundary_every')}
                placeholder="eg. 1"
                docKey={'train.switch_boundary_every'}
                min={1}
                required
              />
            </Card>
          )}
          <Card title="Target">
            <SelectInput
              label="Target Type"
              value={jobConfig.config.process[0].network?.type ?? 'lora'}
              onChange={value => setJobConfig(value, 'config.process[0].network.type')}
              options={[
                { value: 'lora', label: 'LoRA' },
                { value: 'lokr', label: 'LoKr' },
              ]}
            />
            {jobConfig.config.process[0].network?.type == 'lokr' && (
              <SelectInput
                label="LoKr Factor"
                value={`${jobConfig.config.process[0].network?.lokr_factor ?? -1}`}
                onChange={value => setJobConfig(parseInt(value), 'config.process[0].network.lokr_factor')}
                options={[
                  { value: '-1', label: 'Auto' },
                  { value: '4', label: '4' },
                  { value: '8', label: '8' },
                  { value: '16', label: '16' },
                  { value: '32', label: '32' },
                ]}
              />
            )}
            {jobConfig.config.process[0].network?.type == 'lora' && (
              <>
                <NumberInput
                  label="Linear Rank"
                  value={jobConfig.config.process[0].network.linear}
                  onChange={value => {
                    console.log('onChange', value);
                    setJobConfig(value, 'config.process[0].network.linear');
                    setJobConfig(value, 'config.process[0].network.linear_alpha');
                  }}
                  placeholder="eg. 16"
                  min={0}
                  max={1024}
                  required
                />
                {disableSections.includes('network.conv') ? null : (
                  <NumberInput
                    label="Conv Rank"
                    value={jobConfig.config.process[0].network.conv}
                    onChange={value => {
                      console.log('onChange', value);
                      setJobConfig(value, 'config.process[0].network.conv');
                      setJobConfig(value, 'config.process[0].network.conv_alpha');
                    }}
                    placeholder="eg. 16"
                    min={0}
                    max={1024}
                  />
                )}
              </>
            )}
            <TextInput
              label="Warm Start from LoRA Weights"
              className="pt-2"
              value={jobConfig.config.process[0].network?.pretrained_lora_path ?? ''}
              docKey="network.pretrained_lora_path"
              onChange={value =>
                setJobConfig(
                  value.trim() === '' ? undefined : value,
                  'config.process[0].network.pretrained_lora_path',
                )
              }
              placeholder="path/to/lora.safetensors"
            />
            <AdvancedFold hint="layer filters, dropout">
              <TextInput
                label="Train Only Layers"
                docKey="network.only_if_contains"
                value={csvList(jobConfig.config.process[0].network?.network_kwargs?.only_if_contains)}
                onChange={value =>
                  setJobConfig(parseCsvList(value), 'config.process[0].network.network_kwargs.only_if_contains')
                }
                placeholder="proj_out, ..."
              />
              <TextInput
                label="Ignore Layers"
                className="pt-2"
                docKey="network.ignore_if_contains"
                value={csvList(jobConfig.config.process[0].network?.network_kwargs?.ignore_if_contains)}
                onChange={value =>
                  setJobConfig(parseCsvList(value), 'config.process[0].network.network_kwargs.ignore_if_contains')
                }
                placeholder="ff_i.experts, ff_i.gate"
              />
              <NumberInput
                label="Dropout"
                className="pt-2"
                docKey="network.dropout"
                value={jobConfig.config.process[0].network?.dropout ?? null}
                onChange={value => setJobConfig(value, 'config.process[0].network.dropout')}
                placeholder="off"
                min={0}
                max={1}
                allowEmpty
              />
              <Checkbox
                label="Transformer Only"
                className="pt-2"
                docKey="network.transformer_only"
                checked={jobConfig.config.process[0].network?.transformer_only ?? true}
                onChange={value => setJobConfig(value, 'config.process[0].network.transformer_only')}
              />
            </AdvancedFold>
          </Card>
          {!disableSections.includes('slider') && (
            <Card title="Slider">
              <TextInput
                label="Target Class"
                className=""
                value={jobConfig.config.process[0].slider?.target_class ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].slider.target_class')}
                placeholder="eg. person"
              />
              <TextInput
                label="Positive Prompt"
                className=""
                value={jobConfig.config.process[0].slider?.positive_prompt ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].slider.positive_prompt')}
                placeholder="eg. person who is happy"
              />
              <TextInput
                label="Negative Prompt"
                className=""
                value={jobConfig.config.process[0].slider?.negative_prompt ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].slider.negative_prompt')}
                placeholder="eg. person who is sad"
              />
              <TextInput
                label="Anchor Class"
                className=""
                value={jobConfig.config.process[0].slider?.anchor_class ?? ''}
                onChange={value => setJobConfig(value, 'config.process[0].slider.anchor_class')}
                placeholder=""
              />
            </Card>
          )}
          <Card title="Save">
            <SelectInput
              label="Resume Mode"
              docKey="train.resume_mode"
              value={jobConfig.config.process[0].train.resume_mode ?? 'auto'}
              onChange={value => setJobConfig(value, 'config.process[0].train.resume_mode')}
              options={resumeModeOptions}
            />
            <p className="mb-2 text-xs text-gray-400">
              Auto resumes a complete matching raw checkpoint: Exact in the supported CPU scope, otherwise Continue.
              Continue restores weights, optimizer, scheduler, EMA, counters and global RNG, but restarts data traversal.
              Existing checkpoints require complete raw training state; fresh outputs start normally. Exact also restores
              data order under its stricter CPU constraints. Weights only resets training state and starts at step 0.
            </p>
            <SelectInput
              label="Data Type"
              value={jobConfig.config.process[0].save.dtype}
              onChange={value => setJobConfig(value, 'config.process[0].save.dtype')}
              options={[
                { value: 'bf16', label: 'BF16' },
                { value: 'fp16', label: 'FP16' },
                { value: 'fp32', label: 'FP32' },
              ]}
            />
            <NumberInput
              label="Save Every"
              value={jobConfig.config.process[0].save.save_every}
              onChange={value => setJobConfig(value, 'config.process[0].save.save_every')}
              placeholder="eg. 250"
              min={1}
              required
            />
            <NumberInput
              label="Max Step Saves to Keep"
              value={jobConfig.config.process[0].save.max_step_saves_to_keep}
              onChange={value => setJobConfig(value, 'config.process[0].save.max_step_saves_to_keep')}
              placeholder="eg. 4"
              min={1}
              required
            />
            <AdvancedFold hint="format, Hugging Face">
              <SelectInput
                label="Save Format"
                docKey="save.save_format"
                value={jobConfig.config.process[0].save.save_format}
                onChange={value => setJobConfig(value, 'config.process[0].save.save_format')}
                options={[
                  { value: 'diffusers', label: 'Diffusers' },
                  { value: 'safetensors', label: 'Safetensors' },
                ]}
              />
              <Checkbox
                label="Push to Hub"
                className="pt-2"
                docKey="save.push_to_hub"
                checked={jobConfig.config.process[0].save.push_to_hub}
                onChange={value => setJobConfig(value, 'config.process[0].save.push_to_hub')}
              />
              {jobConfig.config.process[0].save.push_to_hub && (
                <>
                  <TextInput
                    label="Hub Repo ID"
                    className="pt-2"
                    docKey="save.hf_repo_id"
                    value={jobConfig.config.process[0].save.hf_repo_id ?? ''}
                    onChange={value =>
                      setJobConfig(value.trim() === '' ? undefined : value, 'config.process[0].save.hf_repo_id')
                    }
                    placeholder="username/model-name"
                  />
                  <Checkbox
                    label="Private Repo"
                    className="pt-2"
                    docKey="save.hf_private"
                    checked={jobConfig.config.process[0].save.hf_private || false}
                    onChange={value => setJobConfig(value, 'config.process[0].save.hf_private')}
                  />
                </>
              )}
            </AdvancedFold>
          </Card>
        </div>
        <div>
          <Card title="Training">
            <div className={trainingBarClass}>
              <div>
                <NumberInput
                  label="Batch Size"
                  value={jobConfig.config.process[0].train.batch_size}
                  onChange={value => setJobConfig(value, 'config.process[0].train.batch_size')}
                  placeholder="eg. 4"
                  min={1}
                  required
                />
                <NumberInput
                  label="Gradient Accumulation"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.gradient_accumulation}
                  onChange={value => setJobConfig(value, 'config.process[0].train.gradient_accumulation')}
                  placeholder="eg. 1"
                  min={1}
                  required
                />
                <NumberInput
                  label="Steps"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.steps}
                  onChange={value => setJobConfig(value, 'config.process[0].train.steps')}
                  placeholder="eg. 2000"
                  min={1}
                  required
                />
              </div>
              <div>
                <SelectInput
                  label="Optimizer"
                  value={jobConfig.config.process[0].train.optimizer}
                  onChange={value => setJobConfig(value, 'config.process[0].train.optimizer')}
                  options={[
                    { value: 'adafactor', label: 'Adafactor' },
                    { value: 'adam', label: 'Adam' },
                    { value: 'adamw', label: 'AdamW' },
                    { value: 'adamw8bit', label: 'AdamW8Bit' },
                    { value: 'came', label: 'CAME' },
                    { value: 'muon', label: 'Muon' },
                    { value: 'automagic', label: 'Automagic' },
                    { value: 'automagic2', label: 'Automagic v2' },
                    { value: 'automagic3', label: 'Automagic v3' },
                    { value: 'automagic5', label: 'Automagic v5' },
                    { value: 'prodigyopt', label: 'Prodigy' },
                    { value: 'prodigy8bit', label: 'Prodigy8Bit' },
                    { value: 'rose', label: 'Rose' },
                  ]}
                />
                <NumberInput
                  label="Learning Rate"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.lr}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr')}
                  placeholder="eg. 0.0001"
                  min={0}
                  required
                />
                <NumberInput
                  label="Weight Decay"
                  className="pt-2"
                  value={jobConfig.config.process[0].train.optimizer_params?.weight_decay ?? null}
                  onChange={value =>
                    // cleared = remove the key, not write null (optimizer_params is splatted
                    // into the optimizer constructor, and null weight_decay crashes it)
                    setJobConfig(value ?? undefined, 'config.process[0].train.optimizer_params.weight_decay')
                  }
                  placeholder="eg. 0.0001"
                  min={0}
                  allowEmpty
                />
                <Checkbox
                  label="Per-Image Adaptive LR"
                  className="pt-2"
                  checked={jobConfig.config.process[0].train.per_image_adaptive_lr || false}
                  docKey={'train.per_image_adaptive_lr'}
                  onChange={value => {
                    if (value) {
                      setJobConfig(true, 'config.process[0].train.per_image_adaptive_lr');
                      setJobConfig(undefined, 'config.process[0].train.per_image_adaptive_lr_stats_only');
                      setJobConfig(2, 'config.process[0].train.per_image_adaptive_lr_warmup_windows');
                    } else {
                      setJobConfig(undefined, 'config.process[0].train.per_image_adaptive_lr');
                      setJobConfig(undefined, 'config.process[0].train.per_image_adaptive_lr_warmup_windows');
                      if (!trainConfig.per_image_adaptive_lr_stats_only) {
                        setJobConfig(undefined, 'config.process[0].train.per_image_adaptive_lr_recaption');
                      }
                    }
                  }}
                />
                <Checkbox
                  label="Adaptive LR Stats Only"
                  className="pt-2"
                  checked={jobConfig.config.process[0].train.per_image_adaptive_lr_stats_only || false}
                  docKey={'train.per_image_adaptive_lr_stats_only'}
                  onChange={value => {
                    if (value) {
                      setJobConfig(true, 'config.process[0].train.per_image_adaptive_lr_stats_only');
                      setJobConfig(undefined, 'config.process[0].train.per_image_adaptive_lr');
                      setJobConfig(2, 'config.process[0].train.per_image_adaptive_lr_warmup_windows');
                    } else {
                      setJobConfig(undefined, 'config.process[0].train.per_image_adaptive_lr_stats_only');
                      setJobConfig(undefined, 'config.process[0].train.per_image_adaptive_lr_warmup_windows');
                      if (!trainConfig.per_image_adaptive_lr) {
                        setJobConfig(undefined, 'config.process[0].train.per_image_adaptive_lr_recaption');
                      }
                    }
                  }}
                />
                {adaptiveLrEnabled && (
                  <NumberInput
                    label="Adaptive LR Warmup (windows)"
                    className="pt-2"
                    value={jobConfig.config.process[0].train.per_image_adaptive_lr_warmup_windows ?? null}
                    docKey={'train.per_image_adaptive_lr_warmup_windows'}
                    onChange={value => setJobConfig(value, 'config.process[0].train.per_image_adaptive_lr_warmup_windows')}
                    placeholder="eg. 2"
                    min={0}
                  />
                )}
                {adaptiveLrEnabled && (
                  <Checkbox
                    label="Auto-Recaption Stuck Images"
                    className="pt-2"
                    checked={recaptionConfig?.enabled || false}
                    docKey={'train.per_image_adaptive_lr_recaption'}
                    onChange={value =>
                      setJobConfig(
                        value
                          ? { prefer: 'api', max_attempts: 2, ...recaptionConfig, enabled: true }
                          : { ...recaptionConfig, enabled: false },
                        'config.process[0].train.per_image_adaptive_lr_recaption',
                      )
                    }
                  />
                )}
                {adaptiveLrEnabled && recaptionConfig?.enabled && (
                  <>
                    <SelectInput
                      label="Recaption With"
                      className="pt-2"
                      value={jobConfig.config.process[0].train.per_image_adaptive_lr_recaption?.prefer || 'api'}
                      docKey={'train.per_image_adaptive_lr_recaption.prefer'}
                      onChange={value => setJobConfig(value, 'config.process[0].train.per_image_adaptive_lr_recaption.prefer')}
                      options={[
                        { value: 'api', label: 'API endpoint first, then spare GPU' },
                        { value: 'gpu', label: 'Spare GPU first, then API endpoint' },
                      ]}
                    />
                    <TextInput
                      label="API Base URL"
                      className="pt-2"
                      value={jobConfig.config.process[0].train.per_image_adaptive_lr_recaption?.api?.api_base_url || ''}
                      docKey={'train.per_image_adaptive_lr_recaption.api'}
                      onChange={value =>
                        setJobConfig(
                          value.trim() === '' ? undefined : value,
                          'config.process[0].train.per_image_adaptive_lr_recaption.api.api_base_url',
                        )
                      }
                      placeholder="http://localhost:8080/v1"
                    />
                    <TextInput
                      label="API Model Name"
                      className="pt-2"
                      value={jobConfig.config.process[0].train.per_image_adaptive_lr_recaption?.api?.model_name_or_path || ''}
                      onChange={value =>
                        setJobConfig(
                          value.trim() === '' ? undefined : value,
                          'config.process[0].train.per_image_adaptive_lr_recaption.api.model_name_or_path',
                        )
                      }
                      placeholder="model the server expects"
                    />
                    <Checkbox
                      label="Analyze Before Recaptioning (API, more accurate, slower)"
                      className="pt-2"
                      checked={!!jobConfig.config.process[0].train.per_image_adaptive_lr_recaption?.api?.analyze_first}
                      docKey={'train.per_image_adaptive_lr_recaption.api.analyze_first'}
                      onChange={value =>
                        setJobConfig(
                          value || undefined,
                          'config.process[0].train.per_image_adaptive_lr_recaption.api.analyze_first',
                        )
                      }
                    />
                    <TextInput
                      label="Spare-GPU Captioner Model"
                      className="pt-2"
                      value={jobConfig.config.process[0].train.per_image_adaptive_lr_recaption?.gpu?.model_name_or_path || ''}
                      docKey={'train.per_image_adaptive_lr_recaption.gpu'}
                      onChange={value =>
                        setJobConfig(
                          value.trim() === '' ? undefined : value,
                          'config.process[0].train.per_image_adaptive_lr_recaption.gpu.model_name_or_path',
                        )
                      }
                      placeholder="eg. Qwen/Qwen3-VL-8B-Instruct"
                    />
                    <NumberInput
                      label="Attempts Per Image"
                      className="pt-2"
                      value={jobConfig.config.process[0].train.per_image_adaptive_lr_recaption?.max_attempts ?? 2}
                      onChange={value =>
                        setJobConfig(value ?? 2, 'config.process[0].train.per_image_adaptive_lr_recaption.max_attempts')
                      }
                      min={1}
                      max={5}
                    />
                    <TextAreaInput
                      label="Recaption Prompt"
                      className="pt-2"
                      rows={3}
                      value={jobConfig.config.process[0].train.per_image_adaptive_lr_recaption?.caption_prompt || ''}
                      docKey={'train.per_image_adaptive_lr_recaption.caption_prompt'}
                      onChange={value =>
                        setJobConfig(
                          value.trim() === '' ? undefined : value,
                          'config.process[0].train.per_image_adaptive_lr_recaption.caption_prompt',
                        )
                      }
                      placeholder="Blank uses the Auto Caption preset for this model (MiniMax Image for MiniMax-H3, otherwise the general image prompt)."
                    />
                    <Checkbox
                      label="Proposals Only (don't apply)"
                      className="pt-2"
                      checked={recaptionProposalsChecked}
                      disabled={recaptionProposalsForced}
                      docKey={'train.per_image_adaptive_lr_recaption.proposals_only'}
                      onChange={value =>
                        setJobConfig(
                          recaptionStatsOnly ? (value ? undefined : false) : value || undefined,
                          'config.process[0].train.per_image_adaptive_lr_recaption.proposals_only',
                        )
                      }
                    />
                    {recaptionProposalsForced ? (
                      <p className="text-xs text-gray-400 pt-2">
                        Proposals Only is required while Cache Text Embeddings is on (including dataset-level
                        caching). Suggested captions won&apos;t be applied.
                      </p>
                    ) : (
                      recaptionStatsOnly &&
                      !recaptionProposalsChecked && (
                        <p className="text-xs text-amber-300 pt-2">
                          New captions will be applied during training, so this run is no longer a pure stats-only
                          observation.
                        </p>
                      )
                    )}
                  </>
                )}
              </div>
              {!isLlmModel && (
                <div>
                  {disableSections.includes('train.timestep_type') ? null : (
                    <SelectInput
                      label="Timestep Type"
                      value={jobConfig.config.process[0].train.timestep_type}
                      disabled={disableSections.includes('train.timestep_type') || false}
                      onChange={value => setJobConfig(value, 'config.process[0].train.timestep_type')}
                      options={[
                        { value: 'sigmoid', label: 'Sigmoid' },
                        { value: 'linear', label: 'Linear' },
                        { value: 'shift', label: 'Shift' },
                        { value: 'weighted', label: 'Weighted' },
                        { value: 'trunc_logit_normal', label: 'Truncated Logit-Normal' },
                      ]}
                    />
                  )}
                  <SelectInput
                    label="Timestep Bias"
                    className="pt-2"
                    value={jobConfig.config.process[0].train.content_or_style}
                    onChange={value => setJobConfig(value, 'config.process[0].train.content_or_style')}
                    options={[
                      { value: 'balanced', label: 'Balanced' },
                      { value: 'content', label: 'High Noise' },
                      { value: 'style', label: 'Low Noise' },
                    ]}
                  />
                  <SelectInput
                    label="Loss Type"
                    className="pt-2"
                    value={jobConfig.config.process[0].train.loss_type}
                    onChange={value => setJobConfig(value, 'config.process[0].train.loss_type')}
                    options={[
                      { value: 'mse', label: 'Mean Squared Error' },
                      { value: 'mae', label: 'Mean Absolute Error' },
                      { value: 'wavelet', label: 'Wavelet' },
                      { value: 'stepped', label: 'Stepped Recovery' },
                    ]}
                  />
                  {modelArch?.additionalSections?.includes('train.audio_loss_multiplier') && (
                    <NumberInput
                      label="Audio Loss Multiplier"
                      className="pt-2"
                      value={jobConfig.config.process[0].train.audio_loss_multiplier ?? 1.0}
                      onChange={value => setJobConfig(value, 'config.process[0].train.audio_loss_multiplier')}
                      placeholder="eg. 1.0"
                      docKey={'train.audio_loss_multiplier'}
                      min={0}
                    />
                  )}
                </div>
              )}
              <div>
                <FormGroup label="EMA (Exponential Moving Average)">
                  <Checkbox
                    label="Use EMA"
                    className="pt-1"
                    checked={jobConfig.config.process[0].train.ema_config?.use_ema || false}
                    onChange={value => setJobConfig(value, 'config.process[0].train.ema_config.use_ema')}
                  />
                </FormGroup>
                {jobConfig.config.process[0].train.ema_config?.use_ema && (
                  <>
                    <NumberInput
                      label="EMA Decay"
                      className="pt-2"
                      value={jobConfig.config.process[0].train.ema_config?.ema_decay as number}
                      onChange={value => setJobConfig(value, 'config.process[0].train.ema_config.ema_decay')}
                      placeholder="eg. 0.99"
                      min={0}
                    />
                    <Checkbox
                      label="Also save raw (non-EMA) weights"
                      className="pt-2"
                      checked={jobConfig.config.process[0].train.ema_config?.save_raw_weights || false}
                      onChange={value =>
                        setJobConfig(value, 'config.process[0].train.ema_config.save_raw_weights')
                      }
                    />
                  </>
                )}

                {!isLlmModel && (
                  <FormGroup label="Text Encoder Optimizations" className="pt-2">
                    {!disableSections.includes('train.unload_text_encoder') && (
                      <Checkbox
                        label="Unload TE"
                        checked={jobConfig.config.process[0].train.unload_text_encoder || false}
                        docKey={'train.unload_text_encoder'}
                        onChange={value => {
                          setJobConfig(value, 'config.process[0].train.unload_text_encoder');
                          if (value) {
                            setJobConfig(false, 'config.process[0].train.cache_text_embeddings');
                          }
                        }}
                      />
                    )}
                    <Checkbox
                      label="Cache Text Embeddings"
                      checked={jobConfig.config.process[0].train.cache_text_embeddings || false}
                      docKey={'train.cache_text_embeddings'}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.cache_text_embeddings');
                        if (value) {
                          setJobConfig(false, 'config.process[0].train.unload_text_encoder');
                        }
                      }}
                    />
                  </FormGroup>
                )}
              </div>
              <div>
                {!isAudioModel && !isLlmModel && <FormGroup label="Diagnostics">
                  <Checkbox
                    label="Record per-image loss"
                    checked={jobConfig.config.process[0].train.loss_reporting ?? false}
                    onChange={value => setJobConfig(value, 'config.process[0].train.loss_reporting')}
                  />
                  <p className="mt-2 text-sm text-gray-400">
                    Save weighted visual loss, captions, and crop details for still images to the job’s Loss Report.
                  </p>
                </FormGroup>}
                {disableSections.includes('train.diff_output_preservation') ||
                disableSections.includes('train.blank_prompt_preservation') ? null : (
                  <FormGroup label="Regularization">
                    <></>
                  </FormGroup>
                )}
                {disableSections.includes('train.diff_output_preservation') ? null : (
                  <>
                    <Checkbox
                      label="Differential Output Preservation"
                      docKey={'train.diff_output_preservation'}
                      className="pt-1"
                      checked={jobConfig.config.process[0].train.diff_output_preservation || false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.diff_output_preservation');
                        if (value && jobConfig.config.process[0].train.blank_prompt_preservation) {
                          // only one can be enabled at a time
                          setJobConfig(false, 'config.process[0].train.blank_prompt_preservation');
                        }
                      }}
                    />
                    {jobConfig.config.process[0].train.diff_output_preservation && (
                      <>
                        <NumberInput
                          label="DOP Loss Multiplier"
                          className="pt-2"
                          value={jobConfig.config.process[0].train.diff_output_preservation_multiplier as number}
                          onChange={value =>
                            setJobConfig(value, 'config.process[0].train.diff_output_preservation_multiplier')
                          }
                          placeholder="eg. 1.0"
                          min={0}
                        />
                        <TextInput
                          label="DOP Preservation Class"
                          className="pt-2 pb-4"
                          value={jobConfig.config.process[0].train.diff_output_preservation_class as string}
                          onChange={value =>
                            setJobConfig(value, 'config.process[0].train.diff_output_preservation_class')
                          }
                          placeholder="eg. woman"
                        />
                      </>
                    )}
                  </>
                )}
                {disableSections.includes('train.blank_prompt_preservation') ? null : (
                  <>
                    <Checkbox
                      label="Blank Prompt Preservation"
                      docKey={'train.blank_prompt_preservation'}
                      className="pt-1"
                      checked={jobConfig.config.process[0].train.blank_prompt_preservation || false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.blank_prompt_preservation');
                        if (value && jobConfig.config.process[0].train.diff_output_preservation) {
                          // only one can be enabled at a time
                          setJobConfig(false, 'config.process[0].train.diff_output_preservation');
                        }
                      }}
                    />
                    {jobConfig.config.process[0].train.blank_prompt_preservation && (
                      <>
                        <NumberInput
                          label="BPP Loss Multiplier"
                          className="pt-2"
                          value={
                            (jobConfig.config.process[0].train.blank_prompt_preservation_multiplier as number) || 1.0
                          }
                          onChange={value =>
                            setJobConfig(value, 'config.process[0].train.blank_prompt_preservation_multiplier')
                          }
                          placeholder="eg. 1.0"
                          min={0}
                        />
                      </>
                    )}
                  </>
                )}
                {!isLlmModel && (
                  <FormGroup label="Other" className="pt-2">
                    <>
                      <Checkbox
                        label="Contrastive Guidance Loss"
                        docKey={'train.do_guidance_loss'}
                        className="pt-1"
                        checked={jobConfig.config.process[0].train.do_guidance_loss || false}
                        onChange={value => {
                          if (value) {
                            setJobConfig(true, 'config.process[0].train.do_guidance_loss');
                            if (!jobConfig.config.process[0].train.guidance_loss_target) {
                              setJobConfig(4.0, 'config.process[0].train.guidance_loss_target');
                            }
                          } else {
                            setJobConfig(undefined, 'config.process[0].train.do_guidance_loss');
                            setJobConfig(undefined, 'config.process[0].train.guidance_loss_target');
                            setJobConfig(undefined, 'config.process[0].train.guidance_loss_sigma_min');
                          }
                        }}
                    />
                    {jobConfig.config.process[0].train.do_guidance_loss && (
                      <>
                        <NumberInput
                          label="Guidance Loss Target"
                          docKey={'train.guidance_loss_target'}
                          value={(jobConfig.config.process[0].train.guidance_loss_target as number) || 4.0}
                          onChange={value => setJobConfig(value, 'config.process[0].train.guidance_loss_target')}
                          placeholder="eg. 3.0"
                          min={0}
                        />
                        <NumberInput
                          label="Guidance Loss Sigma Min"
                          className="pt-2"
                          docKey={'train.guidance_loss_sigma_min'}
                          value={jobConfig.config.process[0].train.guidance_loss_sigma_min ?? 0}
                          onChange={value =>
                            setJobConfig(value, 'config.process[0].train.guidance_loss_sigma_min')
                          }
                          placeholder="eg. 0.15"
                          min={0}
                          max={1}
                        />

                      </>
                    )}
                  </>
                </FormGroup>
                )}
              </div>
            </div>
          </Card>
        </div>
        <div>
          <Card title="Advanced" collapsible>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
              <div>
                <SelectInput
                  label="LR Scheduler"
                  docKey="train.lr_scheduler"
                  value={jobConfig.config.process[0].train.lr_scheduler ?? 'constant'}
                  onChange={value => setJobConfig(value, 'config.process[0].train.lr_scheduler')}
                  options={[
                    { value: 'constant', label: 'Constant' },
                    { value: 'linear', label: 'Linear' },
                    { value: 'cosine', label: 'Cosine' },
                    { value: 'cosine_with_restarts', label: 'Cosine with Restarts' },
                    { value: 'polynomial', label: 'Polynomial' },
                    { value: 'constant_with_warmup', label: 'Constant with Warmup' },
                  ]}
                />
                <NumberInput
                  label="Unet / Transformer LR"
                  className="pt-2"
                  docKey="train.unet_lr"
                  value={jobConfig.config.process[0].train.unet_lr ?? null}
                  onChange={value => setJobConfig(value, 'config.process[0].train.unet_lr')}
                  placeholder="inherit"
                  min={0}
                  allowEmpty
                />
                <NumberInput
                  label="Text Encoder LR"
                  className="pt-2"
                  docKey="train.text_encoder_lr"
                  value={jobConfig.config.process[0].train.text_encoder_lr ?? null}
                  onChange={value => setJobConfig(value, 'config.process[0].train.text_encoder_lr')}
                  placeholder="inherit"
                  min={0}
                  allowEmpty
                />
                {disableSections.includes('train.unload_text_encoder') ? null : (
                  <Checkbox
                    label="Train Text Encoder"
                    className="pt-2"
                    docKey="train.train_text_encoder"
                    checked={jobConfig.config.process[0].train.train_text_encoder}
                    onChange={value => setJobConfig(value, 'config.process[0].train.train_text_encoder')}
                  />
                )}
                <NumberInput
                  label="Min-SNR Gamma"
                  className="pt-2"
                  docKey="train.min_snr_gamma"
                  value={jobConfig.config.process[0].train.min_snr_gamma ?? null}
                  onChange={value => setJobConfig(value, 'config.process[0].train.min_snr_gamma')}
                  placeholder="off"
                  min={0}
                  allowEmpty
                />
                <NumberInput
                  label="SNR Gamma"
                  className="pt-2"
                  docKey="train.snr_gamma"
                  value={jobConfig.config.process[0].train.snr_gamma ?? null}
                  onChange={value => setJobConfig(value, 'config.process[0].train.snr_gamma')}
                  placeholder="off"
                  min={0}
                  allowEmpty
                />
                <NumberInput
                  label="Noise Offset"
                  className="pt-2"
                  docKey="train.noise_offset"
                  value={jobConfig.config.process[0].train.noise_offset ?? null}
                  onChange={value => setJobConfig(value ?? 0, 'config.process[0].train.noise_offset')}
                  placeholder="0"
                  min={0}
                  allowEmpty
                />
                <NumberInput
                  label="Min Denoising Step"
                  className="pt-2"
                  docKey="train.min_denoising_steps"
                  value={jobConfig.config.process[0].train.min_denoising_steps ?? null}
                  onChange={value => setJobConfig(value, 'config.process[0].train.min_denoising_steps')}
                  placeholder="0"
                  min={0}
                  allowEmpty
                />
                <NumberInput
                  label="Max Denoising Step"
                  className="pt-2"
                  docKey="train.max_denoising_steps"
                  value={jobConfig.config.process[0].train.max_denoising_steps ?? null}
                  onChange={value => setJobConfig(value, 'config.process[0].train.max_denoising_steps')}
                  placeholder="999"
                  min={0}
                  allowEmpty
                />
              </div>
              <div>
                <Checkbox
                  label="Do Differential Guidance"
                  docKey={'train.do_differential_guidance'}
                  className="pt-1"
                  checked={jobConfig.config.process[0].train.do_differential_guidance || false}
                  onChange={value => {
                    let newValue = value == false ? undefined : value;
                    setJobConfig(newValue, 'config.process[0].train.do_differential_guidance');
                    if (!newValue) {
                      setJobConfig(undefined, 'config.process[0].train.differential_guidance_scale');
                    } else if (
                      jobConfig.config.process[0].train.differential_guidance_scale === undefined ||
                      jobConfig.config.process[0].train.differential_guidance_scale === null
                    ) {
                      setJobConfig(3.0, 'config.process[0].train.differential_guidance_scale');
                    }
                  }}
                />
                {jobConfig.config.process[0].train.differential_guidance_scale && (
                  <>
                    <NumberInput
                      label="Differential Guidance Scale"
                      className="pt-2"
                      value={(jobConfig.config.process[0].train.differential_guidance_scale as number) || 3.0}
                      onChange={value => setJobConfig(value, 'config.process[0].train.differential_guidance_scale')}
                      placeholder="eg. 3.0"
                      min={0}
                    />
                  </>
                )}
              </div>
              <div>
                <Checkbox
                  label="Signal Correction Noise"
                  docKey={'train.do_signal_correction_noise'}
                  className="pt-1"
                  checked={jobConfig.config.process[0].train.do_signal_correction_noise || false}
                  onChange={value => {
                    let newValue = value == false ? undefined : value;
                    setJobConfig(newValue, 'config.process[0].train.do_signal_correction_noise');
                    if (!newValue) {
                      setJobConfig(undefined, 'config.process[0].train.signal_correction_noise_scale');
                    } else if (
                      jobConfig.config.process[0].train.signal_correction_noise_scale === undefined ||
                      jobConfig.config.process[0].train.signal_correction_noise_scale === null
                    ) {
                      setJobConfig(0.1, 'config.process[0].train.signal_correction_noise_scale');
                    }
                  }}
                />
                {jobConfig.config.process[0].train.do_signal_correction_noise && (
                  <NumberInput
                    label="Signal Correction Noise Scale"
                    className="pt-2"
                    value={jobConfig.config.process[0].train.signal_correction_noise_scale ?? 0.1}
                    onChange={value => setJobConfig(value, 'config.process[0].train.signal_correction_noise_scale')}
                    placeholder="eg. 0.1"
                    min={0}
                  />
                )}
              </div>
              <div>
                <Checkbox
                  label="Pool Datasets"
                  docKey={'train.pool_datasets'}
                  className="pt-1"
                  checked={jobConfig.config.process[0].train.pool_datasets || false}
                  onChange={value => {
                    setJobConfig(value ? true : undefined, 'config.process[0].train.pool_datasets');
                  }}
                />
              </div>
              <div>
                <Checkbox
                  label="Gradient Checkpointing"
                  docKey={'train.gradient_checkpointing'}
                  className="pt-1"
                  checked={jobConfig.config.process[0].train.gradient_checkpointing ?? true}
                  onChange={value => {
                    setJobConfig(value, 'config.process[0].train.gradient_checkpointing');
                  }}
                />
              </div>
              <div>
                <FormGroup label="Weight Noising">
                  <Checkbox
                    label="Enable Weight Noising"
                    docKey={'train.weight_noise.enabled'}
                    className="pt-1"
                    checked={weightNoise?.enabled || false}
                    onChange={value => setJobConfig(value, 'config.process[0].train.weight_noise.enabled')}
                  />
                  {weightNoise?.enabled && (
                    <>
                      <SelectInput
                        label="Noise Mode"
                        className="pt-2"
                        docKey={'train.weight_noise.mode'}
                        value={weightNoise.mode}
                        onChange={value => setJobConfig(value, 'config.process[0].train.weight_noise.mode')}
                        options={[
                          { value: 'relative', label: 'Relative (weight RMS)' },
                          { value: 'absolute', label: 'Absolute (fixed sigma)' },
                        ]}
                      />
                      <NumberInput
                        label="Noise Sigma"
                        className="pt-2"
                        docKey={'train.weight_noise.sigma'}
                        value={weightNoise.sigma ?? 0.0125}
                        onChange={value => setJobConfig(value, 'config.process[0].train.weight_noise.sigma')}
                        placeholder="eg. 0.0125"
                        min={0}
                      />
                      <Checkbox
                        label="Bound Weight Norm"
                        className="pt-2"
                        docKey={'train.weight_noise.bound_norm'}
                        checked={weightNoise.bound_norm || false}
                        onChange={value => setJobConfig(value, 'config.process[0].train.weight_noise.bound_norm')}
                      />
                      <NumberInput
                        label="Metric Cadence (steps)"
                        className="pt-2"
                        docKey={'train.weight_noise.log_every'}
                        value={weightNoise.log_every ?? 50}
                        onChange={value => setJobConfig(value, 'config.process[0].train.weight_noise.log_every')}
                        min={0}
                      />
                    </>
                  )}
                </FormGroup>
              </div>
              <div>
                <FormGroup label="Gradient Noising">
                  <Checkbox
                    label="Enable Gradient Noising"
                    docKey={'train.gradient_noise.enabled'}
                    className="pt-1"
                    checked={gradientNoise?.enabled || false}
                    onChange={value => setJobConfig(value, 'config.process[0].train.gradient_noise.enabled')}
                  />
                  {gradientNoise?.enabled && (
                    <>
                      <SelectInput
                        label="Noise Mode"
                        className="pt-2"
                        docKey={'train.gradient_noise.mode'}
                        value={gradientNoise.mode}
                        onChange={value => setJobConfig(value, 'config.process[0].train.gradient_noise.mode')}
                        options={[
                          { value: 'neelakantan', label: 'Neelakantan (annealed)' },
                          { value: 'relative', label: 'Relative (gradient RMS)' },
                          { value: 'absolute', label: 'Absolute (fixed sigma)' },
                        ]}
                      />
                      {(gradientNoise.mode === 'absolute' || gradientNoise.mode === 'relative') && (
                        <NumberInput
                          label="Noise Sigma"
                          className="pt-2"
                          docKey={'train.gradient_noise.sigma'}
                          value={gradientNoise.sigma ?? 0.001}
                          onChange={value => setJobConfig(value, 'config.process[0].train.gradient_noise.sigma')}
                          placeholder="eg. 0.001"
                          min={0}
                        />
                      )}
                      {gradientNoise.mode === 'neelakantan' && (
                        <>
                          <NumberInput
                            label="Initial Eta"
                            className="pt-2"
                            docKey={'train.gradient_noise.eta'}
                            value={gradientNoise.eta ?? 0.01}
                            onChange={value => setJobConfig(value, 'config.process[0].train.gradient_noise.eta')}
                            min={0}
                          />
                          <NumberInput
                            label="Decay Gamma"
                            className="pt-2"
                            docKey={'train.gradient_noise.gamma'}
                            value={gradientNoise.gamma ?? 0.55}
                            onChange={value => setJobConfig(value, 'config.process[0].train.gradient_noise.gamma')}
                            min={0}
                          />
                        </>
                      )}
                      <NumberInput
                        label="Metric Cadence (steps)"
                        className="pt-2"
                        docKey={'train.gradient_noise.log_every'}
                        value={gradientNoise.log_every ?? 50}
                        onChange={value => setJobConfig(value, 'config.process[0].train.gradient_noise.log_every')}
                        min={0}
                      />
                    </>
                  )}
                </FormGroup>
              </div>
            </div>
          </Card>
        </div>
        <div>
          <IdentityIsolationPanel
            process={jobConfig.config.process[0]}
            onChange={value => setJobConfig(value, 'config.process[0].identity_isolation')}
          />
        </div>
        {(modelArch?.additionalSections?.includes('depth_consistency') ||
          modelArch?.additionalSections?.includes('normal_id') ||
          modelArch?.additionalSections?.includes('body_proportion') ||
          modelArch?.additionalSections?.includes('face_id') ||
          modelArch?.additionalSections?.includes('body_shape') ||
          modelArch?.additionalSections?.includes('vae_anchor')) && (
          <div>
            <Card title="Perceptual Anchors" collapsible>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
                <div>
                  <Checkbox
                    label="Enable Depth Consistency"
                    docKey={'depth_consistency.loss_weight'}
                    className="pt-1"
                    checked={depthEnabled}
                    onChange={checked => {
                      const updates = getDepthToggleUpdates(checked);
                      setJobConfig(updates.lossWeight, 'config.process[0].depth_consistency.loss_weight');
                      if (updates.lowVram !== undefined) {
                        setJobConfig(updates.lowVram, 'config.process[0].model.low_vram');
                      }
                    }}
                  />
                  {depthEnabled && (
                    <>
                      <NumberInput
                        label="Depth Loss Weight"
                        className="pt-2"
                        docKey={'depth_consistency.loss_weight'}
                        value={depthConfig?.loss_weight ?? 0}
                        onChange={value =>
                          setJobConfig(value, 'config.process[0].depth_consistency.loss_weight')
                        }
                        placeholder="eg. 0.001"
                        min={0}
                      />
                      <SelectInput
                        label="Depth Model"
                        className="pt-2"
                        docKey={'depth_consistency.model_id'}
                        value={depthConfig?.model_id ?? 'depth-anything/Depth-Anything-V2-Small-hf'}
                        onChange={value =>
                          setJobConfig(value, 'config.process[0].depth_consistency.model_id')
                        }
                        options={depthModelOptions}
                      />
                      <div className="text-xs text-gray-500 pt-1">
                        Depth Anything V2 weights are CC-BY-NC-4.0.{' '}
                        <a
                          className="text-blue-500"
                          href={`https://huggingface.co/${
                            depthConfig?.model_id ?? 'depth-anything/Depth-Anything-V2-Small-hf'
                          }`}
                          target="_blank"
                        >
                          Model card
                        </a>
                      </div>
                      <NumberInput
                        label="Input Size"
                        className="pt-2"
                        docKey={'depth_consistency.input_size'}
                        value={depthConfig?.input_size ?? 518}
                        onChange={value =>
                          setJobConfig(value, 'config.process[0].depth_consistency.input_size')
                        }
                        placeholder="eg. 518"
                        min={1}
                      />
                      <SliderInput
                        label="Minimum Timestep"
                        className="pt-2"
                        docKey={'depth_consistency.loss_min_t'}
                        value={depthConfig?.loss_min_t ?? 0}
                        onChange={value => {
                          setJobConfig(value, 'config.process[0].depth_consistency.loss_min_t');
                          const maxV = depthConfig?.loss_max_t ?? 1;
                          if (value > maxV) {
                            setJobConfig(value, 'config.process[0].depth_consistency.loss_max_t');
                          }
                        }}
                        min={0}
                        max={1}
                        step={0.01}
                      />
                      <SliderInput
                        label="Maximum Timestep"
                        className="pt-2"
                        docKey={'depth_consistency.loss_max_t'}
                        value={depthConfig?.loss_max_t ?? 1}
                        onChange={value => {
                          setJobConfig(value, 'config.process[0].depth_consistency.loss_max_t');
                          const minV = depthConfig?.loss_min_t ?? 0;
                          if (value < minV) {
                            setJobConfig(value, 'config.process[0].depth_consistency.loss_min_t');
                          }
                        }}
                        min={0}
                        max={1}
                        step={0.01}
                      />
                      <SelectInput
                        label="Loss Split"
                        className="pt-2"
                        docKey={'train.loss_split'}
                        value={globalSplitUi}
                        onChange={value =>
                          setJobConfig(
                            value === 'auto' ? undefined : value === 'off' ? null : 'diffusion_depth',
                            'config.process[0].train.loss_split',
                          )
                        }
                        options={[
                          { value: 'auto', label: 'Auto' },
                          { value: 'off', label: 'Sum (off)' },
                          { value: 'diffusion_depth', label: 'Alternate diffusion + depth' },
                        ]}
                      />
                      <NumberInput
                        label="Preview Every"
                        className="pt-2"
                        docKey={'depth_consistency.preview_every'}
                        value={depthConfig?.preview_every ?? 100}
                        onChange={value =>
                          setJobConfig(value, 'config.process[0].depth_consistency.preview_every')
                        }
                        placeholder="eg. 100"
                        min={0}
                      />
                      <SelectInput
                        label="Mask Source"
                        className="pt-2"
                        docKey={'depth_consistency.mask_source'}
                        value={depthConfig?.mask_source ?? 'none'}
                        onChange={value =>
                          setJobConfig(value, 'config.process[0].depth_consistency.mask_source')
                        }
                        options={[
                          { value: 'none', label: 'None (full image)' },
                          { value: 'subject', label: 'Subject (person)' },
                          { value: 'body', label: 'Body (skin/hair/limbs)' },
                        ]}
                      />
                      {depthConfig?.mask_source && depthConfig.mask_source !== 'none' && !subjectMaskEnabled && (
                        <div className="text-xs text-yellow-500 pt-1">
                          Warning: Mask Source requires Auto-Masking to be enabled below, or the trainer
                          will refuse to start.
                        </div>
                      )}
                    </>
                  )}
                </div>
                <div>
                  {depthEnabled && (
                    <FormGroup label="Advanced Depth">
                      <NumberInput
                        label="SSI Weight"
                        docKey={'depth_consistency.ssi_weight'}
                        value={depthConfig?.ssi_weight ?? 1}
                        onChange={value =>
                          setJobConfig(value, 'config.process[0].depth_consistency.ssi_weight')
                        }
                        placeholder="eg. 1.0"
                        min={0}
                      />
                      <NumberInput
                        label="Gradient Weight"
                        className="pt-2"
                        docKey={'depth_consistency.grad_weight'}
                        value={depthConfig?.grad_weight ?? 0.5}
                        onChange={value =>
                          setJobConfig(value, 'config.process[0].depth_consistency.grad_weight')
                        }
                        placeholder="eg. 0.5"
                        min={0}
                      />
                      <NumberInput
                        label="Gradient Scales"
                        className="pt-2"
                        docKey={'depth_consistency.grad_scales'}
                        value={depthConfig?.grad_scales ?? 4}
                        onChange={value =>
                          setJobConfig(value, 'config.process[0].depth_consistency.grad_scales')
                        }
                        placeholder="eg. 4"
                        min={1}
                      />
                      <NumberInput
                        label="Pixel Blur Sigma"
                        className="pt-2"
                        docKey={'depth_consistency.pixel_blur_sigma'}
                        value={depthConfig?.pixel_blur_sigma ?? 0}
                        onChange={value =>
                          setJobConfig(value, 'config.process[0].depth_consistency.pixel_blur_sigma')
                        }
                        placeholder="eg. 0"
                        min={0}
                      />
                      <Checkbox
                        label="Gradient Checkpointing"
                        className="pt-2"
                        docKey={'depth_consistency.grad_checkpoint'}
                        checked={depthConfig?.grad_checkpoint ?? true}
                        onChange={value =>
                          setJobConfig(value, 'config.process[0].depth_consistency.grad_checkpoint')
                        }
                      />
                      <Checkbox
                        label="Preview Only"
                        className="pt-2"
                        docKey={'depth_consistency.preview_only'}
                        checked={depthConfig?.preview_only ?? false}
                        onChange={value =>
                          setJobConfig(value, 'config.process[0].depth_consistency.preview_only')
                        }
                      />
                      <NumberInput
                        label="Preview Max Keep"
                        className="pt-2"
                        docKey={'depth_consistency.preview_max_keep'}
                        value={depthConfig?.preview_max_keep ?? 500}
                        onChange={value =>
                          setJobConfig(value, 'config.process[0].depth_consistency.preview_max_keep')
                        }
                        placeholder="eg. 500"
                        min={0}
                      />
                    </FormGroup>
                  )}
                </div>
                <div>
                  {depthEnabled && (
                    <FormGroup label="Notes">
                      <div className="text-xs text-gray-400">
                        Depth requires <code>model.low_vram: false</code>. Low VRAM was disabled when you enabled depth
                        and remains locked while depth is active. After disabling depth, choose Low VRAM explicitly if
                        you want to turn it back on.
                      </div>
                      {jobConfig.config.process[0].model.low_vram && (
                        <div className="text-xs text-yellow-500">
                          Warning: Low VRAM is on with depth enabled. The trainer will refuse to start until one is
                          turned off.
                        </div>
                      )}
                      <div className="text-xs text-gray-400">
                        Depth keeps or moves the VAE to the GPU, so the VAE-offload benefit of Cache Latents is lost.
                        Caching still avoids repeated image encodes.
                      </div>
                    </FormGroup>
                  )}
                </div>
                {modelArch?.additionalSections?.includes('normal_id') && (
                  <div>
                    <FormGroup label="Surface-Normal Anchor">
                      <Checkbox
                        label="Enable Normal Consistency"
                        docKey={'normal_id.loss_weight'}
                        className="pt-1"
                        checked={normalEnabled}
                        onChange={checked => {
                          setJobConfig(
                            checked ? 0.01 : 0,
                            'config.process[0].normal_id.loss_weight'
                          );
                          if (checked) {
                            setJobConfig(false, 'config.process[0].model.low_vram');
                          }
                        }}
                      />
                      {normalEnabled && (
                        <>
                          <NumberInput
                            label="Normal Loss Weight"
                            className="pt-2"
                            docKey={'normal_id.loss_weight'}
                            value={normalConfig?.loss_weight ?? 0}
                            onChange={value =>
                              setJobConfig(value, 'config.process[0].normal_id.loss_weight')
                            }
                            placeholder="eg. 0.01"
                            min={0}
                          />
                          <SliderInput
                            label="Minimum Timestep"
                            className="pt-2"
                            docKey={'normal_id.loss_min_t'}
                            value={normalConfig?.loss_min_t ?? 0.4}
                            onChange={value => {
                              const maxT = normalConfig?.loss_max_t ?? 0.8;
                              setJobConfig(
                                Math.min(value, maxT),
                                'config.process[0].normal_id.loss_min_t'
                              );
                            }}
                            min={0}
                            max={1}
                            step={0.01}
                          />
                          <SliderInput
                            label="Maximum Timestep"
                            className="pt-2"
                            docKey={'normal_id.loss_max_t'}
                            value={normalConfig?.loss_max_t ?? 0.8}
                            onChange={value => {
                              const minT = normalConfig?.loss_min_t ?? 0.4;
                              setJobConfig(
                                Math.max(value, minT),
                                'config.process[0].normal_id.loss_max_t'
                              );
                            }}
                            min={0}
                            max={1}
                            step={0.01}
                          />
                          <NumberInput
                            label="Preview Every"
                            className="pt-2"
                            docKey={'normal_id.preview_every'}
                            value={normalConfig?.preview_every ?? 100}
                            onChange={value =>
                              setJobConfig(value, 'config.process[0].normal_id.preview_every')
                            }
                            min={0}
                          />
                          <div className="text-xs text-gray-400 pt-2">
                            Uses a frozen Sapiens 0.3B surface-normal perceptor. The model downloads from
                            Hugging Face the first time normal loss is enabled. Like depth, the live loss
                            decodes x0 through the VAE under gradient, so Low VRAM is disabled while normal
                            is active.
                          </div>
                        </>
                      )}
                    </FormGroup>
                  </div>
                )}
                {modelArch?.additionalSections?.includes('body_proportion') && (
                  <div>
                    <FormGroup label="Body-Proportion Anchor">
                      <Checkbox
                        label="Enable Body Proportion Consistency"
                        docKey={'body_proportion.loss_weight'}
                        className="pt-1"
                        checked={bodyProportionEnabled}
                        onChange={checked => {
                          setJobConfig(
                            checked ? 0.01 : 0,
                            'config.process[0].body_proportion.loss_weight'
                          );
                          if (checked) {
                            setJobConfig(false, 'config.process[0].model.low_vram');
                          }
                        }}
                      />
                      {bodyProportionEnabled && (
                        <>
                          <NumberInput
                            label="Body Proportion Loss Weight"
                            className="pt-2"
                            docKey={'body_proportion.loss_weight'}
                            value={bodyProportionConfig?.loss_weight ?? 0}
                            onChange={value =>
                              setJobConfig(value, 'config.process[0].body_proportion.loss_weight')
                            }
                            placeholder="eg. 0.01"
                            min={0}
                          />
                          <SliderInput
                            label="Minimum Timestep"
                            className="pt-2"
                            docKey={'body_proportion.loss_min_t'}
                            value={bodyProportionConfig?.loss_min_t ?? 0}
                            onChange={value => {
                              const maxT = bodyProportionConfig?.loss_max_t ?? 1;
                              setJobConfig(
                                Math.min(value, maxT),
                                'config.process[0].body_proportion.loss_min_t'
                              );
                            }}
                            min={0}
                            max={1}
                            step={0.01}
                          />
                          <SliderInput
                            label="Maximum Timestep"
                            className="pt-2"
                            docKey={'body_proportion.loss_max_t'}
                            value={bodyProportionConfig?.loss_max_t ?? 1}
                            onChange={value => {
                              const minT = bodyProportionConfig?.loss_min_t ?? 0;
                              setJobConfig(
                                Math.max(value, minT),
                                'config.process[0].body_proportion.loss_max_t'
                              );
                            }}
                            min={0}
                            max={1}
                            step={0.01}
                          />
                          <Checkbox
                            label="Include Head Ratios"
                            className="pt-2"
                            docKey={'body_proportion.include_head'}
                            checked={bodyProportionConfig?.include_head ?? false}
                            onChange={value =>
                              setJobConfig(value, 'config.process[0].body_proportion.include_head')
                            }
                          />
                          <div className="text-xs text-gray-400 pt-2">
                            Uses a frozen ViTPose-Plus-Base pose estimator to compute 8 pose-invariant
                            bone-length ratios (10 with head) and matches them against cached GT. The model
                            downloads from Hugging Face the first time this is enabled. Like the other
                            anchors, the live loss decodes x0 through the VAE under gradient, so Low VRAM is
                            disabled while body proportion is active.
                          </div>
                        </>
                      )}
                    </FormGroup>
                  </div>
                )}
                {modelArch?.additionalSections?.includes('face_id') && (
                  <div>
                    <FormGroup label="Face-Identity Anchor">
                      <Checkbox
                        label="Enable Face Identity Consistency"
                        docKey={'face_id.identity_loss_weight'}
                        className="pt-1"
                        checked={faceIdEnabled}
                        onChange={checked => {
                          setJobConfig(
                            checked ? 0.05 : 0,
                            'config.process[0].face_id.identity_loss_weight'
                          );
                          if (checked) {
                            setJobConfig(false, 'config.process[0].model.low_vram');
                          }
                        }}
                      />
                      {faceIdEnabled && (
                        <>
                          <NumberInput
                            label="Identity Loss Weight"
                            className="pt-2"
                            docKey={'face_id.identity_loss_weight'}
                            value={faceIdConfig?.identity_loss_weight ?? 0}
                            onChange={value =>
                              setJobConfig(value, 'config.process[0].face_id.identity_loss_weight')
                            }
                            placeholder="eg. 0.05"
                            min={0}
                          />
                          <SliderInput
                            label="Minimum Timestep"
                            className="pt-2"
                            docKey={'face_id.identity_loss_min_t'}
                            value={faceIdConfig?.identity_loss_min_t ?? 0}
                            onChange={value => {
                              const maxT = faceIdConfig?.identity_loss_max_t ?? 1;
                              setJobConfig(Math.min(value, maxT), 'config.process[0].face_id.identity_loss_min_t');
                            }}
                            min={0}
                            max={1}
                            step={0.01}
                          />
                          <SliderInput
                            label="Maximum Timestep"
                            className="pt-2"
                            docKey={'face_id.identity_loss_max_t'}
                            value={faceIdConfig?.identity_loss_max_t ?? 1}
                            onChange={value => {
                              const minT = faceIdConfig?.identity_loss_min_t ?? 0;
                              setJobConfig(Math.max(value, minT), 'config.process[0].face_id.identity_loss_max_t');
                            }}
                            min={0}
                            max={1}
                            step={0.01}
                          />
                          <NumberInput
                            label="Min Cosine Similarity"
                            className="pt-2"
                            docKey={'face_id.identity_loss_min_cos'}
                            value={faceIdConfig?.identity_loss_min_cos ?? 0.2}
                            onChange={value =>
                              setJobConfig(value, 'config.process[0].face_id.identity_loss_min_cos')
                            }
                            placeholder="eg. 0.2"
                            min={-1}
                            max={1}
                          />
                          <SelectInput
                            label="Reference"
                            className="pt-2"
                            docKey={'face_id.identity_loss_use_average'}
                            value={faceIdConfig?.identity_loss_use_average ? 'average' : 'per_image'}
                            onChange={value =>
                              setJobConfig(value === 'average', 'config.process[0].face_id.identity_loss_use_average')
                            }
                            options={[
                              { value: 'per_image', label: 'Per image' },
                              { value: 'average', label: 'Dataset average' },
                            ]}
                          />
                          {!faceIdConfig?.identity_loss_use_average && (
                            <NumberInput
                              label="Average Blend"
                              className="pt-2"
                              docKey={'face_id.identity_loss_average_blend'}
                              value={faceIdConfig?.identity_loss_average_blend ?? 0}
                              onChange={value =>
                                setJobConfig(value, 'config.process[0].face_id.identity_loss_average_blend')
                              }
                              placeholder="eg. 0.3"
                              min={0}
                              max={1}
                            />
                          )}
                          <Checkbox
                            label="Random Reference"
                            docKey={'face_id.identity_loss_use_random'}
                            className="pt-2"
                            checked={faceIdConfig?.identity_loss_use_random ?? false}
                            onChange={checked =>
                              setJobConfig(checked, 'config.process[0].face_id.identity_loss_use_random')
                            }
                          />
                          <NumberInput
                            label="Best-of References"
                            className="pt-2"
                            docKey={'face_id.identity_loss_num_refs'}
                            value={faceIdConfig?.identity_loss_num_refs ?? 0}
                            onChange={value =>
                              setJobConfig(value, 'config.process[0].face_id.identity_loss_num_refs')
                            }
                            placeholder="eg. 0"
                            min={0}
                          />
                          <Checkbox
                            label="Decode Face Only"
                            docKey={'face_id.identity_loss_crop_decode'}
                            className="pt-2"
                            checked={faceIdConfig?.identity_loss_crop_decode ?? false}
                            onChange={checked =>
                              setJobConfig(checked, 'config.process[0].face_id.identity_loss_crop_decode')
                            }
                          />
                          <div className="text-xs text-gray-400 pt-2">
                            Uses a frozen ArcFace (w600k_r50, InsightFace buffalo_l) to match the identity
                            of the decoded face against the cached GT embedding via bias-corrected cosine
                            similarity. Requires the manual dep install (insightface + onnx2torch +
                            onnxruntime-gpu with the CPU-shadowing fix) documented in the README. A SCRFD
                            quality gate skips generated non-face regions. Like the other anchors, the live
                            loss decodes x0 through the VAE under gradient, so Low VRAM is disabled while
                            face identity is active.
                          </div>
                        </>
                      )}
                    </FormGroup>
                  </div>
                )}
                {modelArch?.additionalSections?.includes('body_shape') && (
                  <div>
                    <FormGroup label="Body-Shape Anchor">
                      <Checkbox
                        label="Enable Body Shape Consistency"
                        docKey={'body_shape.loss_weight'}
                        className="pt-1"
                        checked={bodyShapeEnabled}
                        onChange={checked => {
                          setJobConfig(
                            checked ? 0.05 : 0,
                            'config.process[0].body_shape.loss_weight'
                          );
                          if (checked) {
                            setJobConfig(false, 'config.process[0].model.low_vram');
                          }
                        }}
                      />
                      {bodyShapeEnabled && (
                        <>
                          <NumberInput
                            label="Body Shape Loss Weight"
                            className="pt-2"
                            docKey={'body_shape.loss_weight'}
                            value={bodyShapeConfig?.loss_weight ?? 0}
                            onChange={value =>
                              setJobConfig(value, 'config.process[0].body_shape.loss_weight')
                            }
                            placeholder="eg. 0.05"
                            min={0}
                          />
                          <SliderInput
                            label="Minimum Timestep"
                            className="pt-2"
                            docKey={'body_shape.loss_min_t'}
                            value={bodyShapeConfig?.loss_min_t ?? 0.4}
                            onChange={value => {
                              const maxT = bodyShapeConfig?.loss_max_t ?? 0.8;
                              setJobConfig(Math.min(value, maxT), 'config.process[0].body_shape.loss_min_t');
                            }}
                            min={0}
                            max={1}
                            step={0.01}
                          />
                          <SliderInput
                            label="Maximum Timestep"
                            className="pt-2"
                            docKey={'body_shape.loss_max_t'}
                            value={bodyShapeConfig?.loss_max_t ?? 0.8}
                            onChange={value => {
                              const minT = bodyShapeConfig?.loss_min_t ?? 0.4;
                              setJobConfig(Math.max(value, minT), 'config.process[0].body_shape.loss_max_t');
                            }}
                            min={0}
                            max={1}
                            step={0.01}
                          />
                          <NumberInput
                            label="Min Cosine Similarity"
                            className="pt-2"
                            docKey={'body_shape.loss_min_cos'}
                            value={bodyShapeConfig?.loss_min_cos ?? 0.2}
                            onChange={value =>
                              setJobConfig(value, 'config.process[0].body_shape.loss_min_cos')
                            }
                            placeholder="eg. 0.2"
                            min={-1}
                            max={1}
                          />
                          <div className="text-xs text-gray-400 pt-2">
                            Uses a frozen HybrIK ResNet-34 to regress 10-dim SMPL body-shape betas and
                            matches them against cached GT via L1 (cosine-gated). Requires the HybrIK
                            checkpoint (Google-Drive-only; install gdown for auto-download). Like the other
                            anchors, the live loss decodes x0 through the VAE under gradient, so Low VRAM is
                            disabled while body shape is active.
                          </div>
                        </>
                      )}
                    </FormGroup>
                  </div>
                )}
                {modelArch?.additionalSections?.includes('vae_anchor') && (
                  <div>
                    <FormGroup label="VAE Anchor">
                      <Checkbox
                        label="Enable VAE Anchor"
                        docKey={'vae_anchor.loss_weight'}
                        className="pt-1"
                        checked={vaeAnchorEnabled}
                        onChange={checked => {
                          setJobConfig(
                            checked ? 0.05 : 0,
                            'config.process[0].vae_anchor.loss_weight'
                          );
                          if (checked) {
                            setJobConfig(false, 'config.process[0].model.low_vram');
                          }
                        }}
                      />
                      {vaeAnchorEnabled && (
                        <>
                          <NumberInput
                            label="VAE Anchor Loss Weight"
                            className="pt-2"
                            docKey={'vae_anchor.loss_weight'}
                            value={vaeAnchorConfig?.loss_weight ?? 0}
                            onChange={value =>
                              setJobConfig(value, 'config.process[0].vae_anchor.loss_weight')
                            }
                            placeholder="eg. 0.05"
                            min={0}
                          />
                          <SliderInput
                            label="Minimum Timestep"
                            className="pt-2"
                            docKey={'vae_anchor.loss_min_t'}
                            value={vaeAnchorConfig?.loss_min_t ?? 0}
                            onChange={value => {
                              const maxT = vaeAnchorConfig?.loss_max_t ?? 0.5;
                              setJobConfig(Math.min(value, maxT), 'config.process[0].vae_anchor.loss_min_t');
                            }}
                            min={0}
                            max={1}
                            step={0.01}
                          />
                          <SliderInput
                            label="Maximum Timestep"
                            className="pt-2"
                            docKey={'vae_anchor.loss_max_t'}
                            value={vaeAnchorConfig?.loss_max_t ?? 0.5}
                            onChange={value => {
                              const minT = vaeAnchorConfig?.loss_min_t ?? 0;
                              setJobConfig(Math.max(value, minT), 'config.process[0].vae_anchor.loss_max_t');
                            }}
                            min={0}
                            max={1}
                            step={0.01}
                          />
                        </>
                      )}
                      {(vaeAnchorEnabled || anyDatasetVaeAnchorWeight) && (
                        <>
                          <TextInput
                            label="Flux 2 VAE Checkpoint Path"
                            className="pt-2"
                            docKey={'vae_anchor.vae_model_path'}
                            value={vaeAnchorConfig?.vae_model_path ?? ''}
                            onChange={(value: string | undefined) => {
                              setJobConfig(value ?? '', 'config.process[0].vae_anchor.vae_model_path');
                            }}
                            placeholder="path/to/flux2/ae.safetensors"
                          />
                          <div className="text-xs text-gray-400 pt-2">
                            Cross-VAE perceptual anchor: decodes the predicted x0 through the training
                            model's VAE, then encodes those pixels with a SEPARATE frozen Flux 2 VAE and
                            matches multi-scale features against cached GT (cosine). The Flux 2 VAE
                            encoder is loaded from the local licensed checkpoint above — nothing is
                            downloaded, and the job is rejected at validation without a valid path
                            (required whenever the anchor is active, including per-dataset-only
                            activation). Anchors to the Flux 2 VAE feature space, which is independent
                            of the training model's VAE. Like the other anchors it decodes x0 under
                            gradient, so Low VRAM is disabled while it is active. On Qwen-Image 2.1,
                            also keep Transparency (RGBA) off and anchor datasets at 1024 resolution or
                            lower — the anchor needs an untiled differentiable decode.
                          </div>
                        </>
                      )}
                    </FormGroup>
                  </div>
                )}
              </div>
            </Card>
          </div>
        )}
        {modelArch?.additionalSections?.includes('subject_mask') && (
          <div>
            <Card title="Auto-Masking" collapsible>
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
                <div>
                  <FormGroup label="Subject Masking">
                    <Checkbox
                      label="Enable Auto-Masking"
                      docKey={'subject_mask.enabled'}
                      className="pt-1"
                      checked={subjectMaskEnabled}
                      onChange={value => setJobConfig(value, 'config.process[0].subject_mask.enabled')}
                    />
                    {subjectMaskEnabled && (
                      <>
                        <SelectInput
                          label="SAM 2 Size"
                          className="pt-2"
                          docKey={'subject_mask.sam_size'}
                          value={subjectMaskConfig?.sam_size ?? 'small'}
                          onChange={value => setJobConfig(value, 'config.process[0].subject_mask.sam_size')}
                          options={[
                            { value: 'tiny', label: 'Tiny' },
                            { value: 'small', label: 'Small' },
                            { value: 'base_plus', label: 'Base Plus' },
                            { value: 'large', label: 'Large' },
                          ]}
                        />
                        <NumberInput
                          label="Background Loss Weight"
                          className="pt-2"
                          docKey={'subject_mask.background_loss_weight'}
                          value={subjectMaskConfig?.background_loss_weight ?? null}
                          onChange={value =>
                            setJobConfig(
                              value === null || value === undefined ? null : value,
                              'config.process[0].subject_mask.background_loss_weight',
                            )
                          }
                          placeholder="1.0 (inherit)"
                          min={0}
                        />
                        <NumberInput
                          label="Body Loss Weight"
                          className="pt-2"
                          docKey={'subject_mask.body_loss_weight'}
                          value={subjectMaskConfig?.body_loss_weight ?? null}
                          onChange={value =>
                            setJobConfig(
                              value === null || value === undefined ? null : value,
                              'config.process[0].subject_mask.body_loss_weight',
                            )
                          }
                          placeholder="1.0 (inherit)"
                          min={0}
                        />
                        <NumberInput
                          label="Clothing Loss Weight"
                          className="pt-2"
                          docKey={'subject_mask.clothing_loss_weight'}
                          value={subjectMaskConfig?.clothing_loss_weight ?? null}
                          onChange={value =>
                            setJobConfig(
                              value === null || value === undefined ? null : value,
                              'config.process[0].subject_mask.clothing_loss_weight',
                            )
                          }
                          placeholder="1.0 (inherit)"
                          min={0}
                        />
                        <TextInput
                          label="Subject Identity Dataset"
                          className="pt-2"
                          docKey={'subject_mask.subject_identity_dataset'}
                          value={subjectMaskConfig?.subject_identity_dataset ?? ''}
                          onChange={value =>
                            setJobConfig(
                              value === '' || value === null || value === undefined ? null : value,
                              'config.process[0].subject_mask.subject_identity_dataset',
                            )
                          }
                          placeholder="Path of the solo-subject dataset folder"
                        />
                        <NumberInput
                          label="Subject Person Loss Weight"
                          className="pt-2"
                          docKey={'subject_mask.subject_person_loss_weight'}
                          value={subjectMaskConfig?.subject_person_loss_weight ?? null}
                          onChange={value =>
                            setJobConfig(
                              value === null || value === undefined ? null : value,
                              'config.process[0].subject_mask.subject_person_loss_weight',
                            )
                          }
                          placeholder="1.0 (inherit)"
                          min={0}
                        />
                        <NumberInput
                          label="Others Person Loss Weight"
                          className="pt-2"
                          docKey={'subject_mask.others_person_loss_weight'}
                          value={subjectMaskConfig?.others_person_loss_weight ?? null}
                          onChange={value =>
                            setJobConfig(
                              value === null || value === undefined ? null : value,
                              'config.process[0].subject_mask.others_person_loss_weight',
                            )
                          }
                          placeholder="1.0 (inherit)"
                          min={0}
                        />
                        <NumberInput
                          label="Identity Match Threshold"
                          className="pt-2"
                          docKey={'subject_mask.match_threshold'}
                          value={subjectMaskConfig?.match_threshold ?? 0.4}
                          onChange={value =>
                            setJobConfig(
                              value === null || value === undefined ? 0.4 : value,
                              'config.process[0].subject_mask.match_threshold',
                            )
                          }
                          min={0}
                          max={1}
                        />
                        <NumberInput
                          label="Identity Match Margin"
                          className="pt-2"
                          docKey={'subject_mask.match_margin'}
                          value={subjectMaskConfig?.match_margin ?? 0.1}
                          onChange={value =>
                            setJobConfig(
                              value === null || value === undefined ? 0.1 : value,
                              'config.process[0].subject_mask.match_margin',
                            )
                          }
                          min={0}
                          max={1}
                        />
                        {modelArch?.additionalSections?.includes('normal_id') && (
                          <Checkbox
                            label="Restrict Perceptual Anchors to Body"
                            className="pt-2"
                            docKey={'subject_mask.perceptual_restrict_to_body'}
                            checked={subjectMaskConfig?.perceptual_restrict_to_body ?? false}
                            onChange={value =>
                              setJobConfig(value, 'config.process[0].subject_mask.perceptual_restrict_to_body')
                            }
                          />
                        )}
                        <div className="text-xs text-gray-400 pt-2">
                          Extracts per-image person/body/clothing masks via YOLO + SAM 2 + SegFormer
                          (preflight, non-differentiable). The loss weights above region-weight the
                          diffusion loss multiplicatively. On archs with the depth/normal anchors
                          (Krea 2), those anchors can additionally be restricted to the
                          subject/body. Models download lazily from Hugging Face / ultralytics on
                          first enable.
                        </div>
                      </>
                    )}
                  </FormGroup>
                </div>
              </div>
            </Card>
          </div>
        )}
        <div>
          {!isLlmModel && (
            <Card
              title="Validation"
              toggled={!!validationConfig}
              onToggle={value => {
                if (value) {
                  setJobConfig(
                    {
                      validation_items: [{ image_path: '', prompt: '' }],
                      resolution: 1024,
                      validate_every_n_steps: 1,
                      validation_sigmas: [0.5],
                    },
                    'config.process[0].train.validation_config',
                  );
                } else {
                  setJobConfig(undefined, 'config.process[0].train.validation_config');
                }
              }}
            >
              {validationConfig && (
                <>
                  <p className="text-sm text-gray-400 mb-4">
                    Validation runs a stable loss check on a fixed set of images. Each image is encoded once at startup
                    and predicted at the selected sigmas with fixed seeds, so the result is always deterministic and
                    comparable across the run. The average loss is logged as val/loss every time validation runs. The
                    images need to match the concept of your dataset, but{' '}
                    <span className="font-bold text-gray-300">do not include the validation images in the dataset</span>
                    . They must be images containing the concept you want to train, but not an image trained on.
                  </p>
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                    <NumberInput
                      label="Validate Every"
                      value={validationConfig.validate_every_n_steps}
                      onChange={value =>
                        setJobConfig(value, 'config.process[0].train.validation_config.validate_every_n_steps')
                      }
                      placeholder="eg. 10"
                      min={1}
                      required
                    />
                    <NumberInput
                      label="Validation Resolution"
                      value={validationConfig.resolution}
                      onChange={value => setJobConfig(value, 'config.process[0].train.validation_config.resolution')}
                      placeholder="eg. 512"
                      min={64}
                      required
                    />
                    <SelectInput
                      label="Validation Sigmas"
                      value={(validationConfig.validation_sigmas ?? [1.0, 0.75, 0.5, 0.25]).join(', ')}
                      onChange={value =>
                        setJobConfig(
                          value.split(',').map((v: string) => parseFloat(v)),
                          'config.process[0].train.validation_config.validation_sigmas',
                        )
                      }
                      options={[
                        { value: '0.5', label: '0.5' },
                        { value: '1, 0.5', label: '1.0, 0.5' },
                        { value: '1, 0.66, 0.33', label: '1.0, 0.66, 0.33' },
                        { value: '1, 0.75, 0.5, 0.25', label: '1.0, 0.75, 0.5, 0.25' },
                      ]}
                    />
                  </div>
                  <div className="mt-4">
                    <label className="block text-xs text-gray-300 mb-2">
                      Validation Images ({validationConfig.validation_items.length})
                    </label>
                    {validationConfig.validation_items.map((item, i) => (
                      <div key={i} className="rounded-lg pl-4 pr-1 py-3 mb-4 bg-gray-950">
                        <div className="flex items-center space-x-4">
                          <SampleControlImage
                            instruction="Add Image"
                            src={item.image_path === '' ? null : item.image_path}
                            onNewImageSelected={imagePath => {
                              setJobConfig(
                                imagePath ?? '',
                                `config.process[0].train.validation_config.validation_items[${i}].image_path`,
                              );
                            }}
                          />
                          <div className="flex-1">
                            <TextInput
                              label="Prompt"
                              value={item.prompt}
                              onChange={value =>
                                setJobConfig(
                                  value,
                                  `config.process[0].train.validation_config.validation_items[${i}].prompt`,
                                )
                              }
                              placeholder="Enter prompt"
                            />
                          </div>
                          <div>
                            <button
                              type="button"
                              onClick={() =>
                                setJobConfig(
                                  validationConfig.validation_items.filter((_, index) => index !== i),
                                  'config.process[0].train.validation_config.validation_items',
                                )
                              }
                              className="rounded-full p-1 text-sm"
                            >
                              <X />
                            </button>
                          </div>
                        </div>
                      </div>
                    ))}
                    <button
                      type="button"
                      onClick={() =>
                        setJobConfig(
                          [...validationConfig.validation_items, { image_path: '', prompt: '' }],
                          'config.process[0].train.validation_config.validation_items',
                        )
                      }
                      className="w-full px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded-lg transition-colors"
                    >
                      Add Validation Image
                    </button>
                  </div>
                </>
              )}
            </Card>
          )}
        </div>
        <div>
          <Card title="Datasets">
            <>
              {jobConfig.config.process[0].datasets.map((dataset, i) => (
                <div key={i} className="p-4 rounded-lg bg-gray-800 relative">
                  <div className="absolute top-2 right-2 flex gap-1">
                    <button
                      type="button"
                      onClick={() => {
                        const duplicated = objectCopy(dataset);
                        const datasets = [...jobConfig.config.process[0].datasets];
                        datasets.splice(i + 1, 0, duplicated);
                        setJobConfig(datasets, 'config.process[0].datasets');
                      }}
                      className="bg-gray-700 hover:bg-gray-600 rounded-full p-2 text-sm transition-colors"
                      title="Duplicate Dataset"
                    >
                      <Copy className="w-4 h-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setJobConfig(
                          jobConfig.config.process[0].datasets.filter((_, index) => index !== i),
                          'config.process[0].datasets',
                        )
                      }
                      className="bg-red-600 hover:bg-red-700 text-white rounded-full p-2 text-sm transition-colors"
                      title="Remove Dataset"
                    >
                      <X className="w-4 h-4" />
                    </button>
                  </div>
                  <h2 className="text-lg font-bold mb-4">Dataset {i + 1}</h2>
                  <div className={datasetStyleClass}>
                    <div>
                      <SelectInput
                        label="Target Dataset"
                        value={dataset.folder_path ?? dataset.dataset_path ?? ''}
                        onChange={value =>
                          setJobConfig(
                            {
                              ...dataset,
                              folder_path: value,
                              ...(dataset.dataset_path == null ? {} : { dataset_path: value }),
                            },
                            `config.process[0].datasets[${i}]`,
                          )
                        }
                        options={datasetOptions}
                      />
                      <SelectInput
                        label="Mask Dataset"
                        className="pt-2"
                        docKey="datasets.mask_path"
                        value={dataset.mask_path ?? ''}
                        onChange={value =>
                          setJobConfig(value == '' ? null : value, `config.process[0].datasets[${i}].mask_path`)
                        }
                        options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                      />
                      {dataset.mask_path && (
                        <>
                          <NumberInput
                            label="Mask Min Value"
                            className="pt-2"
                            docKey="datasets.mask_min_value"
                            value={dataset.mask_min_value}
                            onChange={value =>
                              setJobConfig(value, `config.process[0].datasets[${i}].mask_min_value`)
                            }
                            placeholder="eg. 0.1"
                            min={0}
                            max={1}
                          />
                          <Checkbox
                            label="Invert Mask"
                            className="pt-2"
                            docKey="datasets.invert_mask"
                            checked={dataset.invert_mask || false}
                            onChange={value =>
                              setJobConfig(value, `config.process[0].datasets[${i}].invert_mask`)
                            }
                          />
                        </>
                      )}
                      {modelArch?.additionalSections?.includes('datasets.control_path') && (
                        <SelectInput
                          label="Control Dataset"
                          docKey="datasets.control_path"
                          value={dataset.control_path ?? ''}
                          className="pt-2"
                          onChange={value =>
                            setJobConfig(value == '' ? null : value, `config.process[0].datasets[${i}].control_path`)
                          }
                          options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                        />
                      )}
                      {modelArch?.additionalSections?.includes('datasets.multi_control_paths') && (
                        <>
                          <SelectInput
                            label="Control Dataset 1"
                            docKey="datasets.multi_control_paths"
                            value={dataset.control_path_1 ?? ''}
                            className="pt-2"
                            onChange={value =>
                              setJobConfig(
                                value == '' ? null : value,
                                `config.process[0].datasets[${i}].control_path_1`,
                              )
                            }
                            options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                          />
                          <SelectInput
                            label="Control Dataset 2"
                            docKey="datasets.multi_control_paths"
                            value={dataset.control_path_2 ?? ''}
                            className="pt-2"
                            onChange={value =>
                              setJobConfig(
                                value == '' ? null : value,
                                `config.process[0].datasets[${i}].control_path_2`,
                              )
                            }
                            options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                          />
                          <SelectInput
                            label="Control Dataset 3"
                            docKey="datasets.multi_control_paths"
                            value={dataset.control_path_3 ?? ''}
                            className="pt-2"
                            onChange={value =>
                              setJobConfig(
                                value == '' ? null : value,
                                `config.process[0].datasets[${i}].control_path_3`,
                              )
                            }
                            options={[{ value: '', label: <>&nbsp;</> }, ...datasetOptions]}
                          />
                        </>
                      )}
                      <NumberInput
                        label="LoRA Weight"
                        value={dataset.network_weight}
                        className="pt-2"
                        onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].network_weight`)}
                        placeholder="eg. 1.0"
                      />
                      <NumberInput
                        label="Num Repeats"
                        value={dataset.num_repeats || 1}
                        className="pt-2"
                        onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].num_repeats`)}
                        placeholder="eg. 1"
                        docKey={'dataset.num_repeats'}
                      />
                      <NumberInput
                        label="Batch Size"
                        value={dataset.batch_size ?? null}
                        className="pt-2"
                        onChange={value =>
                          setJobConfig(value == null ? undefined : value, `config.process[0].datasets[${i}].batch_size`)
                        }
                        placeholder={`${jobConfig.config.process[0].train.batch_size}`}
                        min={1}
                        allowEmpty
                      />
                    </div>
                    <div>
                      <TextInput
                        label="Default Caption"
                        value={dataset.default_caption}
                        onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].default_caption`)}
                        placeholder="eg. A photo of a cat"
                      />
                      <NumberInput
                        label="Caption Dropout Rate"
                        className="pt-2"
                        docKey="datasets.caption_dropout_rate"
                        value={dataset.caption_dropout_rate}
                        onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].caption_dropout_rate`)}
                        placeholder="eg. 0.05"
                        min={0}
                        required
                      />
                      <CaptionExtSelect
                        label="Caption Extension"
                        className="pt-2"
                        folderPath={dataset.folder_path ?? dataset.dataset_path ?? ''}
                        value={dataset.caption_ext || 'txt'}
                        onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].caption_ext`)}
                      />

                      {modelArch?.additionalSections?.includes('datasets.num_frames') && !dataset.auto_frame_count && (
                        <NumberInput
                          label="Num Frames"
                          className="pt-2"
                          docKey="datasets.num_frames"
                          value={dataset.num_frames}
                          onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].num_frames`)}
                          placeholder="eg. 41"
                          min={1}
                          required
                        />
                      )}
                    </div>
                    <div>
                      <FormGroup label="Settings" className="">
                        <Checkbox
                          label="Cache Latents"
                          checked={dataset.cache_latents_to_disk || false}
                          onChange={value =>
                            setJobConfig(value, `config.process[0].datasets[${i}].cache_latents_to_disk`)
                          }
                        />
                        <Checkbox
                          label="Is Regularization"
                          checked={dataset.is_reg || false}
                          onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].is_reg`)}
                        />
                        {adaptiveLrEnabled && recaptionConfig?.enabled && (
                          <Checkbox
                            label={isPhotoDataset(dataset) ? 'Auto Recaption' : 'Auto Recaption (photo datasets only)'}
                            checked={dataset.auto_recaption !== false && isPhotoDataset(dataset)}
                            disabled={!isPhotoDataset(dataset)}
                            onChange={value =>
                              setJobConfig(value ? undefined : false, `config.process[0].datasets[${i}].auto_recaption`)
                            }
                            docKey="datasets.auto_recaption"
                          />
                        )}
                        {modelArch?.additionalSections?.includes('datasets.auto_frame_count') && (
                          <Checkbox
                            label="Auto Frame Count"
                            checked={dataset.auto_frame_count || false}
                            onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].auto_frame_count`)}
                            docKey="datasets.auto_frame_count"
                          />
                        )}
                        {modelArch?.additionalSections?.includes('datasets.do_i2v') && (
                          <Checkbox
                            label="Do I2V"
                            checked={dataset.do_i2v || false}
                            onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].do_i2v`)}
                            docKey="datasets.do_i2v"
                          />
                        )}
                        {modelArch?.additionalSections?.includes('datasets.do_audio') && (
                          <Checkbox
                            label="Do Audio"
                            checked={dataset.do_audio || false}
                            onChange={value => {
                              if (!value) {
                                setJobConfig(undefined, `config.process[0].datasets[${i}].do_audio`);
                              } else {
                                setJobConfig(value, `config.process[0].datasets[${i}].do_audio`);
                              }
                            }}
                            docKey="datasets.do_audio"
                          />
                        )}
                        {modelArch?.additionalSections?.includes('datasets.audio_normalize') && (
                          <Checkbox
                            label="Audio Normalize"
                            checked={dataset.audio_normalize || false}
                            onChange={value => {
                              if (!value) {
                                setJobConfig(undefined, `config.process[0].datasets[${i}].audio_normalize`);
                              } else {
                                setJobConfig(value, `config.process[0].datasets[${i}].audio_normalize`);
                              }
                            }}
                            docKey="datasets.audio_normalize"
                          />
                        )}
                        {modelArch?.additionalSections?.includes('datasets.audio_preserve_pitch') && (
                          <Checkbox
                            label="Audio Preserve Pitch"
                            checked={dataset.audio_preserve_pitch || false}
                            onChange={value => {
                              if (!value) {
                                setJobConfig(undefined, `config.process[0].datasets[${i}].audio_preserve_pitch`);
                              } else {
                                setJobConfig(value, `config.process[0].datasets[${i}].audio_preserve_pitch`);
                              }
                            }}
                            docKey="datasets.audio_preserve_pitch"
                          />
                        )}
                      </FormGroup>
                      {!isAudioModel && !isLlmModel && (
                        <FormGroup label="Flipping" docKey={'datasets.flip'} className="mt-2">
                          <Checkbox
                            label={
                              <>
                                Flip X <FlipHorizontal2 className="inline-block w-4 h-4 ml-1" />
                              </>
                            }
                            checked={dataset.flip_x || false}
                            onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].flip_x`)}
                          />
                          <Checkbox
                            label={
                              <>
                                Flip Y <FlipVertical2 className="inline-block w-4 h-4 ml-1" />
                              </>
                            }
                            checked={dataset.flip_y || false}
                            onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].flip_y`)}
                          />
                        </FormGroup>
                      )}
                    </div>
                    {!isAudioModel && !dataset.do_audio && (
                      <div>
                        <FormGroup label="Resolutions" className="pt-2">
                          <Checkbox
                            label="Native image resolution"
                            checked={dataset.native_resolution ?? false}
                            onChange={value => setJobConfig(value, `config.process[0].datasets[${i}].native_resolution`)}
                          />
                          {dataset.native_resolution ? (
                            <p className="mt-2 text-sm text-gray-400">
                              Group still images by their exact dimensions. Source sizes must align with the model’s
                              bucket grid. Disable flips, crops, and augmentations. Large images use more VRAM.
                            </p>
                          ) : (
                            <div className="grid grid-cols-2 gap-2">
                              {[
                                [256, 512, 768, 1024],
                                [1280, 1328, 1536, 2048],
                              ].map(resGroup => (
                                <div key={resGroup[0]} className="space-y-2">
                                  {resGroup.map(res => (
                                    <Checkbox
                                      key={res}
                                      label={res.toString()}
                                      checked={(dataset.resolution ?? []).includes(res)}
                                      onChange={value => {
                                        // imported datasets may have no resolution key at all
                                        const currentResolutions = dataset.resolution ?? [];
                                        const resolutions = currentResolutions.includes(res)
                                          ? currentResolutions.filter(r => r !== res)
                                          : [...currentResolutions, res];
                                        setJobConfig(resolutions, `config.process[0].datasets[${i}].resolution`);
                                      }}
                                    />
                                  ))}
                                </div>
                              ))}
                            </div>
                          )}
                        </FormGroup>
                      </div>
                    )}
                    {modelArch?.additionalSections?.includes('depth_consistency') && (
                      <div>
                        <FormGroup label="Perceptual">
                          <NumberInput
                            label="Depth Loss Weight"
                            docKey={'datasets.depth_loss_weight'}
                            value={dataset.depth_loss_weight ?? null}
                            onChange={value =>
                              setJobConfig(
                                value === null || value === undefined ? undefined : value,
                                `config.process[0].datasets[${i}].depth_loss_weight`,
                              )
                            }
                            placeholder="inherit"
                            min={0}
                          />
                          <NumberInput
                            label="Min Timestep"
                            className="pt-2"
                            docKey={'datasets.depth_loss_min_t'}
                            value={dataset.depth_loss_min_t ?? null}
                            onChange={value => {
                              const v = value === null || value === undefined ? undefined : value;
                              setJobConfig(v, `config.process[0].datasets[${i}].depth_loss_min_t`);
                              const maxV = dataset.depth_loss_max_t;
                              if (v !== undefined && maxV != null && v > maxV) {
                                setJobConfig(v, `config.process[0].datasets[${i}].depth_loss_max_t`);
                              }
                            }}
                            placeholder="inherit"
                            min={0}
                            max={1}
                          />
                          <NumberInput
                            label="Max Timestep"
                            className="pt-2"
                            docKey={'datasets.depth_loss_max_t'}
                            value={dataset.depth_loss_max_t ?? null}
                            onChange={value => {
                              const v = value === null || value === undefined ? undefined : value;
                              setJobConfig(v, `config.process[0].datasets[${i}].depth_loss_max_t`);
                              const minV = dataset.depth_loss_min_t;
                              if (v !== undefined && minV != null && v < minV) {
                                setJobConfig(v, `config.process[0].datasets[${i}].depth_loss_min_t`);
                              }
                            }}
                            placeholder="inherit"
                            min={0}
                            max={1}
                          />
                          <SelectInput
                            label="Loss Split"
                            className="pt-2"
                            docKey={'datasets.loss_split'}
                            value={
                              dataset.loss_split === undefined
                                ? 'auto'
                                : dataset.loss_split === 'sum'
                                  ? 'sum'
                                  : 'alternate'
                            }
                            onChange={value =>
                              setJobConfig(
                                value === 'auto' ? undefined : value === 'sum' ? 'sum' : 'diffusion_depth',
                                `config.process[0].datasets[${i}].loss_split`,
                              )
                            }
                            options={[
                              { value: 'auto', label: 'Auto (inherit)' },
                              { value: 'sum', label: 'Sum (off)' },
                              { value: 'alternate', label: 'Alternate' },
                            ]}
                          />
                        </FormGroup>
                      </div>
                    )}
                    {modelArch?.additionalSections?.includes('normal_id') && (
                      <div>
                        <FormGroup label="Surface-Normal Anchor">
                          <NumberInput
                            label="Normal Loss Weight"
                            docKey={'datasets.normal_loss_weight'}
                            value={dataset.normal_loss_weight ?? null}
                            onChange={value =>
                              setJobConfig(
                                value === null || value === undefined ? undefined : value,
                                `config.process[0].datasets[${i}].normal_loss_weight`,
                              )
                            }
                            placeholder="inherit"
                            min={0}
                          />
                          <NumberInput
                            label="Min Timestep"
                            className="pt-2"
                            docKey={'datasets.normal_loss_min_t'}
                            value={dataset.normal_loss_min_t ?? null}
                            onChange={value => {
                              const v = value === null || value === undefined ? undefined : value;
                              setJobConfig(v, `config.process[0].datasets[${i}].normal_loss_min_t`);
                              const maxV = dataset.normal_loss_max_t;
                              if (v !== undefined && maxV != null && v > maxV) {
                                setJobConfig(v, `config.process[0].datasets[${i}].normal_loss_max_t`);
                              }
                            }}
                            placeholder="inherit"
                            min={0}
                            max={1}
                          />
                          <NumberInput
                            label="Max Timestep"
                            className="pt-2"
                            docKey={'datasets.normal_loss_max_t'}
                            value={dataset.normal_loss_max_t ?? null}
                            onChange={value => {
                              const v = value === null || value === undefined ? undefined : value;
                              setJobConfig(v, `config.process[0].datasets[${i}].normal_loss_max_t`);
                              const minV = dataset.normal_loss_min_t;
                              if (v !== undefined && minV != null && v < minV) {
                                setJobConfig(v, `config.process[0].datasets[${i}].normal_loss_min_t`);
                              }
                            }}
                            placeholder="inherit"
                            min={0}
                            max={1}
                          />
                        </FormGroup>
                      </div>
                    )}
                    {modelArch?.additionalSections?.includes('body_proportion') && (
                      <div>
                        <FormGroup label="Body-Proportion Anchor">
                          <NumberInput
                            label="Body Proportion Loss Weight"
                            docKey={'datasets.body_proportion_loss_weight'}
                            value={dataset.body_proportion_loss_weight ?? null}
                            onChange={value =>
                              setJobConfig(
                                value === null || value === undefined ? undefined : value,
                                `config.process[0].datasets[${i}].body_proportion_loss_weight`,
                              )
                            }
                            placeholder="inherit"
                            min={0}
                          />
                          <NumberInput
                            label="Min Timestep"
                            className="pt-2"
                            docKey={'datasets.body_proportion_loss_min_t'}
                            value={dataset.body_proportion_loss_min_t ?? null}
                            onChange={value => {
                              const v = value === null || value === undefined ? undefined : value;
                              setJobConfig(v, `config.process[0].datasets[${i}].body_proportion_loss_min_t`);
                              const maxV = dataset.body_proportion_loss_max_t;
                              if (v !== undefined && maxV != null && v > maxV) {
                                setJobConfig(v, `config.process[0].datasets[${i}].body_proportion_loss_max_t`);
                              }
                            }}
                            placeholder="inherit"
                            min={0}
                            max={1}
                          />
                          <NumberInput
                            label="Max Timestep"
                            className="pt-2"
                            docKey={'datasets.body_proportion_loss_max_t'}
                            value={dataset.body_proportion_loss_max_t ?? null}
                            onChange={value => {
                              const v = value === null || value === undefined ? undefined : value;
                              setJobConfig(v, `config.process[0].datasets[${i}].body_proportion_loss_max_t`);
                              const minV = dataset.body_proportion_loss_min_t;
                              if (v !== undefined && minV != null && v < minV) {
                                setJobConfig(v, `config.process[0].datasets[${i}].body_proportion_loss_min_t`);
                              }
                            }}
                            placeholder="inherit"
                            min={0}
                            max={1}
                          />
                        </FormGroup>
                      </div>
                    )}
                    {modelArch?.additionalSections?.includes('face_id') && (
                      <div>
                        <FormGroup label="Face-Identity Anchor">
                          <NumberInput
                            label="Identity Loss Weight"
                            docKey={'datasets.identity_loss_weight'}
                            value={dataset.identity_loss_weight ?? null}
                            onChange={value =>
                              setJobConfig(
                                value === null || value === undefined ? undefined : value,
                                `config.process[0].datasets[${i}].identity_loss_weight`,
                              )
                            }
                            placeholder="inherit"
                            min={0}
                          />
                          <NumberInput
                            label="Min Timestep"
                            className="pt-2"
                            docKey={'datasets.identity_loss_min_t'}
                            value={dataset.identity_loss_min_t ?? null}
                            onChange={value => {
                              const v = value === null || value === undefined ? undefined : value;
                              setJobConfig(v, `config.process[0].datasets[${i}].identity_loss_min_t`);
                              const maxV = dataset.identity_loss_max_t;
                              if (v !== undefined && maxV != null && v > maxV) {
                                setJobConfig(v, `config.process[0].datasets[${i}].identity_loss_max_t`);
                              }
                            }}
                            placeholder="inherit"
                            min={0}
                            max={1}
                          />
                          <NumberInput
                            label="Max Timestep"
                            className="pt-2"
                            docKey={'datasets.identity_loss_max_t'}
                            value={dataset.identity_loss_max_t ?? null}
                            onChange={value => {
                              const v = value === null || value === undefined ? undefined : value;
                              setJobConfig(v, `config.process[0].datasets[${i}].identity_loss_max_t`);
                              const minV = dataset.identity_loss_min_t;
                              if (v !== undefined && minV != null && v < minV) {
                                setJobConfig(v, `config.process[0].datasets[${i}].identity_loss_min_t`);
                              }
                            }}
                            placeholder="inherit"
                            min={0}
                            max={1}
                          />
                        </FormGroup>
                      </div>
                    )}
                    {modelArch?.additionalSections?.includes('body_shape') && (
                      <div>
                        <FormGroup label="Body-Shape Anchor">
                          <NumberInput
                            label="Body Shape Loss Weight"
                            docKey={'datasets.body_shape_loss_weight'}
                            value={dataset.body_shape_loss_weight ?? null}
                            onChange={value =>
                              setJobConfig(
                                value === null || value === undefined ? undefined : value,
                                `config.process[0].datasets[${i}].body_shape_loss_weight`,
                              )
                            }
                            placeholder="inherit"
                            min={0}
                          />
                          <NumberInput
                            label="Min Timestep"
                            className="pt-2"
                            docKey={'datasets.body_shape_loss_min_t'}
                            value={dataset.body_shape_loss_min_t ?? null}
                            onChange={value => {
                              const v = value === null || value === undefined ? undefined : value;
                              setJobConfig(v, `config.process[0].datasets[${i}].body_shape_loss_min_t`);
                              const maxV = dataset.body_shape_loss_max_t;
                              if (v !== undefined && maxV != null && v > maxV) {
                                setJobConfig(v, `config.process[0].datasets[${i}].body_shape_loss_max_t`);
                              }
                            }}
                            placeholder="inherit"
                            min={0}
                            max={1}
                          />
                          <NumberInput
                            label="Max Timestep"
                            className="pt-2"
                            docKey={'datasets.body_shape_loss_max_t'}
                            value={dataset.body_shape_loss_max_t ?? null}
                            onChange={value => {
                              const v = value === null || value === undefined ? undefined : value;
                              setJobConfig(v, `config.process[0].datasets[${i}].body_shape_loss_max_t`);
                              const minV = dataset.body_shape_loss_min_t;
                              if (v !== undefined && minV != null && v < minV) {
                                setJobConfig(v, `config.process[0].datasets[${i}].body_shape_loss_min_t`);
                              }
                            }}
                            placeholder="inherit"
                            min={0}
                            max={1}
                          />
                        </FormGroup>
                      </div>
                    )}
                    {modelArch?.additionalSections?.includes('vae_anchor') && (
                      <div>
                        <FormGroup label="VAE Anchor">
                          <NumberInput
                            label="VAE Anchor Loss Weight"
                            docKey={'datasets.vae_anchor_loss_weight'}
                            value={dataset.vae_anchor_loss_weight ?? null}
                            onChange={value =>
                              setJobConfig(
                                value === null || value === undefined ? undefined : value,
                                `config.process[0].datasets[${i}].vae_anchor_loss_weight`,
                              )
                            }
                            placeholder="inherit"
                            min={0}
                          />
                          <NumberInput
                            label="Min Timestep"
                            className="pt-2"
                            docKey={'datasets.vae_anchor_loss_min_t'}
                            value={dataset.vae_anchor_loss_min_t ?? null}
                            onChange={value => {
                              const v = value === null || value === undefined ? undefined : value;
                              setJobConfig(v, `config.process[0].datasets[${i}].vae_anchor_loss_min_t`);
                              const maxV = dataset.vae_anchor_loss_max_t;
                              if (v !== undefined && maxV != null && v > maxV) {
                                setJobConfig(v, `config.process[0].datasets[${i}].vae_anchor_loss_max_t`);
                              }
                            }}
                            placeholder="inherit"
                            min={0}
                            max={1}
                          />
                          <NumberInput
                            label="Max Timestep"
                            className="pt-2"
                            docKey={'datasets.vae_anchor_loss_max_t'}
                            value={dataset.vae_anchor_loss_max_t ?? null}
                            onChange={value => {
                              const v = value === null || value === undefined ? undefined : value;
                              setJobConfig(v, `config.process[0].datasets[${i}].vae_anchor_loss_max_t`);
                              const minV = dataset.vae_anchor_loss_min_t;
                              if (v !== undefined && minV != null && v < minV) {
                                setJobConfig(v, `config.process[0].datasets[${i}].vae_anchor_loss_min_t`);
                              }
                            }}
                            placeholder="inherit"
                            min={0}
                            max={1}
                          />
                        </FormGroup>
                      </div>
                    )}
                  </div>
                  <AdvancedFold hint="tokens, crop, loader">
                    <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
                      <div>
                        <Checkbox
                          label="Shuffle Tokens"
                          docKey="datasets.shuffle_tokens"
                          checked={dataset.shuffle_tokens || false}
                          onChange={value =>
                            setJobConfig(value, `config.process[0].datasets[${i}].shuffle_tokens`)
                          }
                        />
                        <NumberInput
                          label="Keep Tokens"
                          className="pt-2"
                          docKey="datasets.keep_tokens"
                          value={dataset.keep_tokens ?? null}
                          onChange={value =>
                            setJobConfig(value ?? 0, `config.process[0].datasets[${i}].keep_tokens`)
                          }
                          placeholder="0"
                          min={0}
                          allowEmpty
                        />
                        <NumberInput
                          label="Token Dropout"
                          className="pt-2"
                          docKey="datasets.token_dropout_rate"
                          value={dataset.token_dropout_rate ?? null}
                          onChange={value =>
                            setJobConfig(value ?? 0, `config.process[0].datasets[${i}].token_dropout_rate`)
                          }
                          placeholder="0"
                          min={0}
                          max={1}
                          allowEmpty
                        />
                        <TextAreaInput
                          label="Caption Replacements"
                          className="pt-2"
                          docKey="datasets.replacements"
                          value={(dataset.replacements ?? []).join('\n')}
                          onChange={value =>
                            setJobConfig(
                              value
                                .split('\n')
                                .map(line => line.trim())
                                .filter(Boolean),
                              `config.process[0].datasets[${i}].replacements`,
                            )
                          }
                          placeholder="old|new"
                          rows={3}
                        />
                      </div>
                      <div>
                        <Checkbox
                          label="Cache Latents in RAM"
                          docKey="datasets.cache_latents"
                          checked={dataset.cache_latents || false}
                          onChange={value =>
                            setJobConfig(value, `config.process[0].datasets[${i}].cache_latents`)
                          }
                        />
                        <NumberInput
                          label="Data Workers"
                          className="pt-2"
                          docKey="datasets.num_workers"
                          value={dataset.num_workers ?? null}
                          onChange={value =>
                            setJobConfig(value, `config.process[0].datasets[${i}].num_workers`)
                          }
                          placeholder="2"
                          min={0}
                          allowEmpty
                        />
                        <Checkbox
                          label="Pin Memory"
                          className="pt-2"
                          docKey="datasets.pin_memory"
                          checked={dataset.pin_memory || false}
                          onChange={value =>
                            setJobConfig(value, `config.process[0].datasets[${i}].pin_memory`)
                          }
                        />
                        <NumberInput
                          label="Prefetch Factor"
                          className="pt-2"
                          docKey="datasets.prefetch_factor"
                          value={dataset.prefetch_factor ?? null}
                          onChange={value =>
                            setJobConfig(value, `config.process[0].datasets[${i}].prefetch_factor`)
                          }
                          placeholder="2"
                          min={1}
                          allowEmpty
                        />
                      </div>
                      <div>
                        <Checkbox
                          label="Buckets"
                          docKey="datasets.buckets"
                          checked={dataset.buckets ?? true}
                          onChange={value =>
                            setJobConfig(value, `config.process[0].datasets[${i}].buckets`)
                          }
                        />
                        <NumberInput
                          label="Bucket Tolerance"
                          className="pt-2"
                          docKey="datasets.bucket_tolerance"
                          value={dataset.bucket_tolerance ?? null}
                          onChange={value =>
                            setJobConfig(value, `config.process[0].datasets[${i}].bucket_tolerance`)
                          }
                          placeholder="64"
                          min={1}
                          allowEmpty
                        />
                        <Checkbox
                          label="Random Crop"
                          className="pt-2"
                          docKey="datasets.random_crop"
                          checked={dataset.random_crop || false}
                          onChange={value =>
                            setJobConfig(value, `config.process[0].datasets[${i}].random_crop`)
                          }
                        />
                        <Checkbox
                          label="Square Crop"
                          className="pt-2"
                          docKey="datasets.square_crop"
                          checked={dataset.square_crop || false}
                          onChange={value =>
                            setJobConfig(value, `config.process[0].datasets[${i}].square_crop`)
                          }
                        />
                        <Checkbox
                          label="Random Scale"
                          className="pt-2"
                          docKey="datasets.random_scale"
                          checked={dataset.random_scale || false}
                          onChange={value =>
                            setJobConfig(value, `config.process[0].datasets[${i}].random_scale`)
                          }
                        />
                      </div>
                    </div>
                  </AdvancedFold>
                </div>
              ))}
              <button
                type="button"
                onClick={() => {
                  const newDataset = objectCopy(defaultDatasetConfig);
                  // automaticallt add the controls for a new dataset
                  const controls = modelArch?.controls ?? [];
                  newDataset.controls = controls;
                  // arch dataset defaults (datasets[x].*) apply to added datasets too, not just at arch switch
                  for (const key in modelArch?.defaults ?? {}) {
                    const marker = 'datasets[x].';
                    const idx = key.indexOf(marker);
                    if (idx !== -1) {
                      (newDataset as any)[key.slice(idx + marker.length)] = modelArch!.defaults![key][0];
                    }
                  }
                  setJobConfig([...jobConfig.config.process[0].datasets, newDataset], 'config.process[0].datasets');
                }}
                className="w-full px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded-lg transition-colors"
              >
                Add Dataset
              </button>
            </>
          </Card>
        </div>
        <div>
          <Card title="Sample">
            <div className={sampleTopStyleClass}>
              <div>
                <NumberInput
                  label="Sample Every"
                  value={jobConfig.config.process[0].sample.sample_every}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.sample_every')}
                  placeholder="eg. 250"
                  min={1}
                  required
                />
                <NumberInput
                  label="Sample Start Step"
                  value={jobConfig.config.process[0].sample.sample_start_step ?? 0}
                  onChange={value => setJobConfig(value, 'config.process[0].sample.sample_start_step')}
                  placeholder="eg. 0"
                  className="pt-2"
                  min={0}
                  required
                />
                {!isLlmModel && (
                  <>
                    <SelectInput
                      label="Sampler"
                      className="pt-2"
                      value={jobConfig.config.process[0].sample.sampler}
                      onChange={value => setJobConfig(value, 'config.process[0].sample.sampler')}
                      options={[
                        { value: 'flowmatch', label: 'FlowMatch' },
                        { value: 'ddpm', label: 'DDPM' },
                      ]}
                    />
                    <NumberInput
                      label="Guidance Scale"
                      value={jobConfig.config.process[0].sample.guidance_scale}
                      onChange={value => setJobConfig(value, 'config.process[0].sample.guidance_scale')}
                      placeholder="eg. 1.0"
                      className="pt-2"
                      min={0}
                      required
                    />
                    <NumberInput
                      label="Sample Steps"
                      value={jobConfig.config.process[0].sample.sample_steps}
                      onChange={value => setJobConfig(value, 'config.process[0].sample.sample_steps')}
                      placeholder="eg. 1"
                      className="pt-2"
                      min={1}
                      required
                    />
                  </>
                )}
              </div>

              {!isAudioModel && !isLlmModel && (
                <div>
                  <NumberInput
                    label="Width"
                    value={jobConfig.config.process[0].sample.width}
                    onChange={value => setJobConfig(value, 'config.process[0].sample.width')}
                    placeholder="eg. 1024"
                    min={0}
                    required
                  />
                  <NumberInput
                    label="Height"
                    value={jobConfig.config.process[0].sample.height}
                    onChange={value => setJobConfig(value, 'config.process[0].sample.height')}
                    placeholder="eg. 1024"
                    className="pt-2"
                    min={0}
                    required
                  />
                  {isVideoModel && (
                    <div>
                      <NumberInput
                        label="Num Frames"
                        value={jobConfig.config.process[0].sample.num_frames}
                        onChange={value => setJobConfig(value, 'config.process[0].sample.num_frames')}
                        placeholder="eg. 0"
                        className="pt-2"
                        min={0}
                        required
                      />
                      <NumberInput
                        label="FPS"
                        value={jobConfig.config.process[0].sample.fps}
                        onChange={value => setJobConfig(value, 'config.process[0].sample.fps')}
                        placeholder="eg. 0"
                        className="pt-2"
                        min={0}
                        required
                      />
                    </div>
                  )}
                </div>
              )}

              {!isLlmModel && (
                <div>
                  <NumberInput
                    label="Seed"
                    value={jobConfig.config.process[0].sample.seed}
                    onChange={value => setJobConfig(value, 'config.process[0].sample.seed')}
                    placeholder="eg. 0"
                    min={0}
                    required
                  />
                  {modelArch?.additionalSections?.includes('sample.duration') && (
                    <NumberInput
                      label="Duration (seconds)"
                      value={jobConfig.config.process[0].sample.duration ?? 120}
                      onChange={value => setJobConfig(value, 'config.process[0].sample.duration')}
                      placeholder="eg. 120"
                      className="pt-2"
                      min={1}
                      required
                    />
                  )}
                  <Checkbox
                    label="Walk Seed"
                    className="pt-4 pl-2"
                    checked={jobConfig.config.process[0].sample.walk_seed}
                    onChange={value => setJobConfig(value, 'config.process[0].sample.walk_seed')}
                  />
                </div>
              )}
              <div>
                <FormGroup label="Advanced Sampling" className="pt-2">
                  <TextInput
                    label="Negative Prompt"
                    docKey="sample.neg"
                    value={jobConfig.config.process[0].sample.neg ?? ''}
                    onChange={value => setJobConfig(value, 'config.process[0].sample.neg')}
                    placeholder="optional"
                  />
                  <SelectInput
                    label="Sample Format"
                    className="pt-2"
                    docKey="sample.format"
                    value={jobConfig.config.process[0].sample.format ?? 'jpg'}
                    onChange={value => setJobConfig(value, 'config.process[0].sample.format')}
                    options={[
                      { value: 'jpg', label: 'JPG' },
                      { value: 'png', label: 'PNG' },
                      { value: 'webp', label: 'WebP' },
                    ]}
                  />
                  <div>
                    <Checkbox
                      label="Skip First Sample"
                      className="pt-4"
                      checked={jobConfig.config.process[0].train.skip_first_sample || false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.skip_first_sample');
                        // cannot do both, so disable the other
                        if (value) {
                          setJobConfig(false, 'config.process[0].train.force_first_sample');
                        }
                      }}
                    />
                  </div>
                  <div>
                    <Checkbox
                      label="Force First Sample"
                      className="pt-1"
                      checked={jobConfig.config.process[0].train.force_first_sample || false}
                      docKey={'train.force_first_sample'}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.force_first_sample');
                        // cannot do both, so disable the other
                        if (value) {
                          setJobConfig(false, 'config.process[0].train.skip_first_sample');
                        }
                      }}
                    />
                  </div>
                  <div>
                    <Checkbox
                      label="Disable Sampling"
                      className="pt-1"
                      checked={jobConfig.config.process[0].train.disable_sampling || false}
                      onChange={value => {
                        setJobConfig(value, 'config.process[0].train.disable_sampling');
                        // cannot do both, so disable the other
                        if (value) {
                          setJobConfig(false, 'config.process[0].train.force_first_sample');
                        }
                      }}
                    />
                  </div>
                </FormGroup>
              </div>
            </div>
            <div className="pt-2 mb-2 flex items-center justify-between">
              <label className="block text-xs text-gray-300">
                Sample Prompts ({jobConfig.config.process[0].sample.samples.length})
              </label>
              {modelArch?.additionalSections?.includes('ideogram_4_prompt') && (
                <button
                  type="button"
                  disabled={jobConfig.config.process[0].sample.samples.length === 0}
                  onClick={() => {
                    const sampleCfg = jobConfig.config.process[0].sample;
                    const items = sampleCfg.samples
                      .map((s, i) => ({
                        index: i,
                        prompt: s.prompt || '',
                        aspectRatio: toAspectRatio(s.width || sampleCfg.width, s.height || sampleCfg.height),
                      }))
                      .filter(it => it.prompt.trim() !== '');
                    if (items.length === 0) return;
                    openUpsamplePromptsModal(items, (index, newPrompt) => {
                      setJobConfig(newPrompt, `config.process[0].sample.samples[${index}].prompt`);
                    });
                  }}
                  className="px-3 py-1.5 text-sm bg-purple-600 hover:bg-purple-700 disabled:opacity-40 disabled:cursor-not-allowed text-white rounded-md inline-flex items-center gap-2"
                >
                  <Wand2 className="w-4 h-4" />
                  Upsample Prompts
                </button>
              )}
            </div>
            {jobConfig.config.process[0].sample.samples.map((sample, i) => (
              <div key={i} className="rounded-lg pl-4 pr-1 mb-4 bg-gray-950">
                <div className="flex items-center space-x-2">
                  <div className="flex-1">
                    <div className="flex">
                      <div className="flex-1">
                        {modelArch?.sampleTags && taggedSampleArr && modelArchTagSections ? (
                          <>
                            {modelArchTagSections.map((sampleTagSection, sti) => (
                              <div key={sti} className="grid w-full lg:grid-flow-col lg:auto-cols-fr gap-4 mt-2">
                                {Object.entries(sampleTagSection).map(([tagKey, tag]) => (
                                  <div key={tagKey} className="mb-2">
                                    {tag.type === 'text' && (
                                      <TextInput
                                        label={tag.title}
                                        value={taggedSampleArr[i][tagKey] ?? ''}
                                        onChange={value => {
                                          let taggedSample = { ...taggedSampleArr[i] };
                                          taggedSample[tagKey] = value;
                                          setJobConfig(
                                            objToTags(taggedSample),
                                            `config.process[0].sample.samples[${i}].prompt`,
                                          );
                                        }}
                                        placeholder={`Enter ${tag.title.toLowerCase()}`}
                                      />
                                    )}
                                    {tag.type === 'multiline' && (
                                      <TextAreaInput
                                        label={tag.title}
                                        value={taggedSampleArr[i][tagKey] ?? ''}
                                        onChange={value => {
                                          let taggedSample = { ...taggedSampleArr[i] };
                                          taggedSample[tagKey] = value;
                                          setJobConfig(
                                            objToTags(taggedSample),
                                            `config.process[0].sample.samples[${i}].prompt`,
                                          );
                                        }}
                                        placeholder={`Enter ${tag.title.toLowerCase()}`}
                                      />
                                    )}
                                    {tag.type === 'number' && (
                                      <NumberInput
                                        label={tag.title}
                                        value={taggedSampleArr[i][tagKey] ?? ''}
                                        onChange={value => {
                                          let taggedSample = { ...taggedSampleArr[i] };
                                          taggedSample[tagKey] = value;
                                          setJobConfig(
                                            objToTags(taggedSample),
                                            `config.process[0].sample.samples[${i}].prompt`,
                                          );
                                        }}
                                        placeholder={`Enter ${tag.title.toLowerCase()}`}
                                      />
                                    )}
                                  </div>
                                ))}
                              </div>
                            ))}
                          </>
                        ) : (
                          <>
                            {modelArch?.hasMultiLinePrompts ? (
                              <TextAreaInput
                                label={`Prompt`}
                                value={sample.prompt}
                                onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].prompt`)}
                                placeholder="Enter prompt"
                                required
                              />
                            ) : (
                              <TextInput
                                label={`Prompt`}
                                value={sample.prompt}
                                onChange={value => setJobConfig(value, `config.process[0].sample.samples[${i}].prompt`)}
                                placeholder={isLlmModel ? 'blank = LLM Prompt' : 'Enter prompt'}
                                required={!isLlmModel}
                              />
                            )}
                          </>
                        )}

                        {promptBoxFormat && (
                          <div className="mt-2">
                            <button
                              type="button"
                              onClick={() => {
                                const sampleCfg = jobConfig.config.process[0].sample;
                                openPromptBoxEditor({
                                  prompt: sample.prompt || '',
                                  aspectRatio: toAspectRatio(
                                    sample.width || sampleCfg.width,
                                    sample.height || sampleCfg.height,
                                  ),
                                  title: `Prompt #${i + 1}`,
                                  format: promptBoxFormat,
                                  onApply: newPrompt =>
                                    setJobConfig(newPrompt, `config.process[0].sample.samples[${i}].prompt`),
                                });
                              }}
                              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs rounded-md border border-gray-600 text-gray-300 hover:bg-gray-800 transition-colors"
                            >
                              <SquareDashed className="w-3.5 h-3.5" />
                              Edit caption &amp; boxes
                            </button>
                          </div>
                        )}

                        <div className="grid w-full lg:grid-flow-col lg:auto-cols-fr gap-4 mt-2">
                          {!isAudioModel && !isLlmModel && (
                            <TextInput
                              label={`Width`}
                              value={sample.width ? `${sample.width}` : ''}
                              onChange={value => {
                                // remove any non-numeric characters
                                value = value.replace(/\D/g, '');
                                if (value === '') {
                                  // remove the key from the config if empty
                                  let newConfig = objectCopy(jobConfig);
                                  if (newConfig.config.process[0].sample.samples[i]) {
                                    delete newConfig.config.process[0].sample.samples[i].width;
                                    setJobConfig(
                                      newConfig.config.process[0].sample.samples,
                                      'config.process[0].sample.samples',
                                    );
                                  }
                                } else {
                                  const intValue = parseInt(value);
                                  if (!isNaN(intValue)) {
                                    setJobConfig(intValue, `config.process[0].sample.samples[${i}].width`);
                                  } else {
                                    console.warn('Invalid width value:', value);
                                  }
                                }
                              }}
                              placeholder={`${jobConfig.config.process[0].sample.width} (default)`}
                            />
                          )}
                          {!isAudioModel && !isLlmModel && (
                            <TextInput
                              label={`Height`}
                              value={sample.height ? `${sample.height}` : ''}
                              onChange={value => {
                                // remove any non-numeric characters
                                value = value.replace(/\D/g, '');
                                if (value === '') {
                                  // remove the key from the config if empty
                                  let newConfig = objectCopy(jobConfig);
                                  if (newConfig.config.process[0].sample.samples[i]) {
                                    delete newConfig.config.process[0].sample.samples[i].height;
                                    setJobConfig(
                                      newConfig.config.process[0].sample.samples,
                                      'config.process[0].sample.samples',
                                    );
                                  }
                                } else {
                                  const intValue = parseInt(value);
                                  if (!isNaN(intValue)) {
                                    setJobConfig(intValue, `config.process[0].sample.samples[${i}].height`);
                                  } else {
                                    console.warn('Invalid height value:', value);
                                  }
                                }
                              }}
                              placeholder={`${jobConfig.config.process[0].sample.height} (default)`}
                            />
                          )}
                          {!isLlmModel && (
                            <TextInput
                              label={`Seed`}
                              value={sample.seed ? `${sample.seed}` : ''}
                              onChange={value => {
                                // remove any non-numeric characters
                                value = value.replace(/\D/g, '');
                                if (value === '') {
                                  // remove the key from the config if empty
                                  let newConfig = objectCopy(jobConfig);
                                  if (newConfig.config.process[0].sample.samples[i]) {
                                    delete newConfig.config.process[0].sample.samples[i].seed;
                                    setJobConfig(
                                      newConfig.config.process[0].sample.samples,
                                      'config.process[0].sample.samples',
                                    );
                                  }
                                } else {
                                  const intValue = parseInt(value);
                                  if (!isNaN(intValue)) {
                                    setJobConfig(intValue, `config.process[0].sample.samples[${i}].seed`);
                                  } else {
                                    console.warn('Invalid seed value:', value);
                                  }
                                }
                              }}
                              placeholder={`${jobConfig.config.process[0].sample.walk_seed ? jobConfig.config.process[0].sample.seed + i : jobConfig.config.process[0].sample.seed} (default)`}
                            />
                          )}
                          <TextInput
                            label={`LoRA Scale`}
                            value={sample.network_multiplier ? `${sample.network_multiplier}` : ''}
                            onChange={value => {
                              // remove any non-numeric, - or . characters
                              value = value.replace(/[^0-9.-]/g, '');
                              if (value === '') {
                                // remove the key from the config if empty
                                let newConfig = objectCopy(jobConfig);
                                if (newConfig.config.process[0].sample.samples[i]) {
                                  delete newConfig.config.process[0].sample.samples[i].network_multiplier;
                                  setJobConfig(
                                    newConfig.config.process[0].sample.samples,
                                    'config.process[0].sample.samples',
                                  );
                                }
                              } else {
                                // set it as a string
                                setJobConfig(value, `config.process[0].sample.samples[${i}].network_multiplier`);
                                return;
                              }
                            }}
                            placeholder={`1.0 (default)`}
                          />
                          {!isLlmModel && jobConfig.config.process[0].train.ema_config?.use_ema && (
                            <Checkbox
                              label={`Raw Weights (no EMA)`}
                              className="pt-2"
                              checked={sample.raw_weights || false}
                              onChange={value => {
                                let newConfig = objectCopy(jobConfig);
                                if (newConfig.config.process[0].sample.samples[i]) {
                                  if (value) {
                                    newConfig.config.process[0].sample.samples[i].raw_weights = true;
                                  } else {
                                    delete newConfig.config.process[0].sample.samples[i].raw_weights;
                                  }
                                  setJobConfig(
                                    newConfig.config.process[0].sample.samples,
                                    'config.process[0].sample.samples',
                                  );
                                }
                              }}
                            />
                          )}
                        </div>
                      </div>
                      {modelArch?.additionalSections?.includes('datasets.multi_control_paths') && (
                        <FormGroup label="Control Images" className="pt-2 ml-4">
                          <div className="grid grid-cols-1 md:grid-cols-3 gap-2 mt-2 mt-2">
                            {['ctrl_img_1', 'ctrl_img_2', 'ctrl_img_3'].map((ctrlKey, ctrl_idx) => (
                              <SampleControlImage
                                key={ctrlKey}
                                instruction={`Add Control Image ${ctrl_idx + 1}`}
                                className=""
                                src={sample[ctrlKey as keyof typeof sample] as string}
                                onNewImageSelected={imagePath => {
                                  if (!imagePath) {
                                    let newSamples = objectCopy(jobConfig.config.process[0].sample.samples);
                                    delete newSamples[i][ctrlKey as keyof typeof sample];
                                    setJobConfig(newSamples, 'config.process[0].sample.samples');
                                  } else {
                                    setJobConfig(imagePath, `config.process[0].sample.samples[${i}].${ctrlKey}`);
                                  }
                                }}
                              />
                            ))}
                          </div>
                        </FormGroup>
                      )}
                      {modelArch?.additionalSections?.includes('sample.ctrl_img') && (
                        <SampleControlImage
                          className="mt-6 ml-4"
                          instruction={isLlmModel ? 'Add Media' : undefined}
                          allowAudio={isLlmModel}
                          src={sample.ctrl_img}
                          onNewImageSelected={imagePath => {
                            if (!imagePath) {
                              let newSamples = objectCopy(jobConfig.config.process[0].sample.samples);
                              delete newSamples[i].ctrl_img;
                              setJobConfig(newSamples, 'config.process[0].sample.samples');
                            } else {
                              setJobConfig(imagePath, `config.process[0].sample.samples[${i}].ctrl_img`);
                            }
                          }}
                        />
                      )}
                    </div>
                    <div className="pb-4"></div>
                  </div>
                  <div>
                    <button
                      type="button"
                      onClick={() =>
                        setJobConfig(
                          jobConfig.config.process[0].sample.samples.filter((_, index) => index !== i),
                          'config.process[0].sample.samples',
                        )
                      }
                      className="rounded-full p-1 text-sm"
                    >
                      <X />
                    </button>
                  </div>
                </div>
              </div>
            ))}
            <button
              type="button"
              onClick={() =>
                setJobConfig(
                  [...jobConfig.config.process[0].sample.samples, { prompt: '' }],
                  'config.process[0].sample.samples',
                )
              }
              className="w-full px-4 py-2 bg-gray-700 hover:bg-gray-600 rounded-lg transition-colors"
            >
              Add Prompt
            </button>
          </Card>
        </div>

        {status === 'success' && <p className="text-green-500 text-center">Training saved successfully!</p>}
        {status === 'error' && <p className="text-red-500 text-center">Error saving training. Please try again.</p>}
      </form>
      <AddSingleImageModal />
    </>
  );
}
