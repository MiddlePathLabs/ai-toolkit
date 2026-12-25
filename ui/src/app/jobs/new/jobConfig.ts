'use client';
import { isMac } from '@/helpers/basic';
import { defaultSampleConfig } from '@/helpers/defaultSamples';
import { defaultGradientNoiseConfig, defaultWeightNoiseConfig, migrateNoisingConfig } from '@/helpers/noisingConfig';
import { JobConfig, SampleConfig, DatasetConfig, SliderConfig, DepthConsistencyConfig, NormalIDConfig, BodyProportionConfig, FaceIDConfig, SubjectMaskConfig, BodyShapeConfig, VAEAnchorConfig, TrainConfig } from '@/types';

export const defaultDatasetConfig: DatasetConfig = {
  folder_path: '/path/to/images/folder',
  mask_path: null,
  mask_min_value: 0.1,
  default_caption: '',
  caption_ext: 'txt',
  caption_dropout_rate: 0.05,
  cache_latents_to_disk: false,
  is_reg: false,
  network_weight: 1,
  resolution: [512, 768, 1024],
  controls: [],
  shrink_video_to_frames: true,
  num_frames: 1,
  flip_x: false,
  flip_y: false,
  num_repeats: 1,
};

export const defaultSliderConfig: SliderConfig = {
  guidance_strength: 3.0,
  anchor_strength: 1.0,
  positive_prompt: 'person who is happy',
  negative_prompt: 'person who is sad',
  target_class: 'person',
  anchor_class: '',
};

export const defaultCompileOptions = {
  block_compile: true,
};

// Safe disabled defaults for the process-level depth anchor. Enable = set
// loss_weight > 0 (UI uses 0.001); disable = loss_weight 0. There is no
// `enabled` field. DA2-Small + input_size 518 is the shipped baseline.
export const defaultDepthConsistencyConfig: DepthConsistencyConfig = {
  loss_weight: 0,
  loss_min_t: 0,
  loss_max_t: 1,
  model_id: 'depth-anything/Depth-Anything-V2-Small-hf',
  input_size: 518,
  pixel_blur_sigma: 0,
  ssi_weight: 1,
  grad_weight: 0.5,
  grad_scales: 4,
  mask_source: 'none',
  grad_checkpoint: true,
  preview_every: 100,
  preview_only: false,
  preview_max_keep: 500,
};

// Safe disabled defaults for the process-level normal anchor. Enable = set
// loss_weight > 0; disable = loss_weight 0. There is no `enabled` field. The
// Sapiens 0.3B perceptor downloads lazily only when normal loss is enabled.
export const defaultNormalIDConfig: NormalIDConfig = {
  loss_weight: 0,
  loss_min_t: 0.4,
  loss_max_t: 0.8,
  model_id: 'facebook/sapiens-normal-0.3b',
  grad_checkpoint: true,
  preview_every: 100,
  preview_only: false,
  preview_max_keep: 500,
};

// Safe disabled defaults for the process-level body-proportion anchor. Enable
// = set loss_weight > 0; disable = loss_weight 0. No `enabled` field. ViTPose
// weights download lazily only when body-proportion is enabled.
export const defaultBodyProportionConfig: BodyProportionConfig = {
  loss_weight: 0,
  loss_min_t: 0,
  loss_max_t: 1,
  include_head: false,
};

// Safe disabled defaults for the process-level face-identity anchor. Enable =
// set identity_loss_weight > 0; disable = 0. No `enabled` field. The ArcFace
// model (InsightFace buffalo_l) downloads lazily on first enable. Requires the
// manual dep install documented in requirements_perceptual.txt.
export const defaultFaceIDConfig: FaceIDConfig = {
  identity_loss_weight: 0,
  identity_loss_min_t: 0,
  identity_loss_max_t: 1,
  identity_loss_min_cos: 0.2,
  face_model: 'buffalo_l',
  identity_loss_decoded_det_threshold: 0.5,
  identity_loss_use_average: false,
  identity_loss_average_blend: 0,
  identity_loss_use_random: false,
  identity_loss_num_refs: 0,
  identity_loss_crop_decode: false,
};

// Safe disabled defaults for the process-level auto-masking section. Enable =
// set enabled: true. The YOLO/SAM2/SegFormer models download lazily on first
// enable. Requires ultralytics + transformers (Sam2/SegFormer) + opencv.
export const defaultSubjectMaskConfig: SubjectMaskConfig = {
  enabled: false,
  yolo_ckpt: 'yolo11n.pt',
  yolo_conf: 0.25,
  primary_only: true,
  sam_size: 'small',
  segformer_res: 768,
  cache_resolution: 256,
  dtype: 'fp16',
  body_close_radius: 2,
  mask_dilate_radius: 0,
  skin_bias: 0,
  background_loss_weight: null,
  clothing_loss_weight: null,
  body_loss_weight: null,
  subject_identity_dataset: null,
  match_threshold: 0.4,
  match_margin: 0.1,
  subject_person_loss_weight: null,
  others_person_loss_weight: null,
  perceptual_restrict_to_body: false,
  save_debug_previews: false,
};

// Safe disabled defaults for the process-level body-shape anchor. Enable =
// set loss_weight > 0. Requires the HybrIK checkpoint (Google-Drive-only;
// gdown auto-downloads or manual fetch).
export const defaultBodyShapeConfig: BodyShapeConfig = {
  loss_weight: 0,
  loss_min_t: 0.4,
  loss_max_t: 0.8,
  loss_min_cos: 0.2,
};

// Safe disabled defaults for the process-level vae-anchor. Enable = set
// loss_weight > 0. The Flux 2 VAE downloads lazily from HuggingFace.
export const defaultVAEAnchorConfig: VAEAnchorConfig = {
  loss_weight: 0,
  loss_min_t: 0,
  loss_max_t: 0.5,
  vae_model_path: '',
};

export const defaultJobConfig: JobConfig = {
  job: 'extension',
  config: {
    name: 'my_first_lora_v1',
    process: [
      {
        type: 'diffusion_trainer',
        training_folder: 'output',
        sqlite_db_path: './aitk_db.db',
        device: 'cuda',
        trigger_word: null,
        performance_log_every: 10,
        network: {
          type: 'lora',
          linear: 32,
          linear_alpha: 32,
          conv: 16,
          conv_alpha: 16,
          lokr_full_rank: true,
          lokr_factor: -1,
          network_kwargs: {
            ignore_if_contains: [],
          },
        },
        save: {
          dtype: 'bf16',
          save_every: 250,
          max_step_saves_to_keep: 4,
          save_format: 'diffusers',
          push_to_hub: false,
        },
        datasets: [defaultDatasetConfig],
        train: {
          batch_size: 1,
          bypass_guidance_embedding: true,
          steps: 3000,
          gradient_accumulation: 1,
          train_unet: true,
          train_text_encoder: false,
          gradient_checkpointing: true,
          noise_scheduler: 'flowmatch',
          optimizer: 'adamw8bit',
          timestep_type: 'sigmoid',
          content_or_style: 'balanced',
          optimizer_params: {
            weight_decay: 1e-4,
          },
          unload_text_encoder: false,
          cache_text_embeddings: false,
          lr: 0.0001,
          ema_config: {
            use_ema: false,
            ema_decay: 0.99,
          },
          weight_noise: { ...defaultWeightNoiseConfig },
          gradient_noise: { ...defaultGradientNoiseConfig },
          skip_first_sample: false,
          force_first_sample: false,
          disable_sampling: false,
          dtype: 'bf16',
          diff_output_preservation: false,
          diff_output_preservation_multiplier: 1.0,
          diff_output_preservation_class: 'person',
          switch_boundary_every: 1,
          loss_type: 'mse',
        },
        logging: {
          log_every: 1,
          use_ui_logger: true,
        },
        model: {
          name_or_path: 'ostris/Flex.1-alpha',
          quantize: true,
          qtype: 'qfloat8',
          quantize_te: true,
          qtype_te: 'qfloat8',
          arch: 'flex1',
          low_vram: false,
          model_kwargs: {},
          compile: false,
        },
        sample: defaultSampleConfig,
        depth_consistency: { ...defaultDepthConsistencyConfig },
        normal_id: { ...defaultNormalIDConfig },
        body_proportion: { ...defaultBodyProportionConfig },
        face_id: { ...defaultFaceIDConfig },
        subject_mask: { ...defaultSubjectMaskConfig },
        body_shape: { ...defaultBodyShapeConfig },
        vae_anchor: { ...defaultVAEAnchorConfig },
      },
    ],
  },
  meta: {
    name: '[name]',
    version: '1.0',
  },
};

export const migrateJobConfig = (jobConfig: JobConfig): JobConfig => {
  // upgrade prompt strings to samples
  if (
    jobConfig?.config?.process &&
    jobConfig.config.process[0]?.sample &&
    Array.isArray(jobConfig.config.process[0].sample.prompts) &&
    jobConfig.config.process[0].sample.prompts.length > 0
  ) {
    let newSamples = [];
    for (const prompt of jobConfig.config.process[0].sample.prompts) {
      newSamples.push({
        prompt: prompt,
      });
    }
    jobConfig.config.process[0].sample.samples = newSamples;
    delete jobConfig.config.process[0].sample.prompts;
  }

  // upgrade job from ui_trainer to diffusion_trainer
  if (jobConfig?.config?.process && jobConfig.config.process[0]?.type === 'ui_trainer') {
    jobConfig.config.process[0].type = 'diffusion_trainer';
  }

  if ('auto_memory' in jobConfig.config.process[0].model) {
    jobConfig.config.process[0].model.layer_offloading = (jobConfig.config.process[0].model.auto_memory ||
      false) as boolean;
    delete jobConfig.config.process[0].model.auto_memory;
  }

  if (!('logging' in jobConfig.config.process[0])) {
    //@ts-ignore
    jobConfig.config.process[0].logging = {
      log_every: 1,
      use_ui_logger: true,
    };
  }

  const train = jobConfig.config.process[0].train;
  migrateNoisingConfig(train);
  // Backfill plain train defaults so run.py-style imports (which omit sections the
  // simple view reads) render and save like UI-created jobs. Values are the
  // trainer's own defaults, so they never change what a config trains with.
  // weight_decay is backfilled only for rose (1e-4 is its built-in default);
  // other optimizers' library defaults differ, so writing 1e-4 would change them.
  if (train.gradient_accumulation == null) {
    train.gradient_accumulation = 1;
  }
  if (!train.content_or_style) {
    train.content_or_style = 'balanced';
  }
  if (!train.loss_type) {
    train.loss_type = 'mse';
  }
  const optimizerParams: { weight_decay?: number } = train.optimizer_params ?? {};
  if (train.optimizer === 'rose' && optimizerParams.weight_decay == null) {
    optimizerParams.weight_decay = 1e-4;
  }
  train.optimizer_params = optimizerParams as TrainConfig['optimizer_params'];
  // Merge a complete disabled depth object into any partial saved object.
  // Preserves saved values, fills fields added after the first depth release.
  // Do NOT migrate train.loss_split here: omission IS the Auto state, and
  // inserting null would silently turn Auto into explicit off.
  jobConfig.config.process[0].depth_consistency = {
    ...defaultDepthConsistencyConfig,
    ...(jobConfig.config.process[0].depth_consistency ?? {}),
  };
  // Merge a complete disabled normal object into any partial saved object.
  jobConfig.config.process[0].normal_id = {
    ...defaultNormalIDConfig,
    ...(jobConfig.config.process[0].normal_id ?? {}),
  };
  // Merge a complete disabled body-proportion object into any partial saved object.
  jobConfig.config.process[0].body_proportion = {
    ...defaultBodyProportionConfig,
    ...(jobConfig.config.process[0].body_proportion ?? {}),
  };
  // Merge a complete disabled face-identity object into any partial saved object.
  jobConfig.config.process[0].face_id = {
    ...defaultFaceIDConfig,
    ...(jobConfig.config.process[0].face_id ?? {}),
  };
  // Merge a complete disabled subject-mask object into any partial saved object.
  jobConfig.config.process[0].subject_mask = {
    ...defaultSubjectMaskConfig,
    ...(jobConfig.config.process[0].subject_mask ?? {}),
  };
  // Merge a complete disabled body-shape object into any partial saved object.
  jobConfig.config.process[0].body_shape = {
    ...defaultBodyShapeConfig,
    ...(jobConfig.config.process[0].body_shape ?? {}),
  };
  // Merge a complete disabled vae-anchor object into any partial saved object.
  jobConfig.config.process[0].vae_anchor = {
    ...defaultVAEAnchorConfig,
    ...(jobConfig.config.process[0].vae_anchor ?? {}),
  };
  if (isMac()) {
    jobConfig.config.process[0].device = 'mps';
  }

  return jobConfig;
};


// Outbound counterpart to the migration merges above. The trainer treats a
// missing loss block as fully disabled (backend defaults are all off and every
// perceptor downloads lazily), so form-state defaults never need to be
// persisted. Strip each block that is still deep-equal to its untouched
// disabled default; a customized block is kept even while disabled so staged
// settings survive a save/reload round trip.
const lossBlockDefaults: [string, Record<string, any>][] = [
  ['depth_consistency', defaultDepthConsistencyConfig],
  ['normal_id', defaultNormalIDConfig],
  ['body_proportion', defaultBodyProportionConfig],
  ['face_id', defaultFaceIDConfig],
  ['subject_mask', defaultSubjectMaskConfig],
  ['body_shape', defaultBodyShapeConfig],
  ['vae_anchor', defaultVAEAnchorConfig],
];

// Same idea for the train-level noising blocks migrateNoisingConfig backfills;
// their defaults mirror the backend's, so omitting them trains identically.
const trainBlockDefaults: [string, Record<string, any>][] = [
  ['weight_noise', defaultWeightNoiseConfig],
  ['gradient_noise', defaultGradientNoiseConfig],
];

const deepEqual = (a: any, b: any): boolean => {
  if (a === b) return true;
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false;
  const keys = Object.keys(a);
  if (keys.length !== Object.keys(b).length) return false;
  return keys.every(key => deepEqual(a[key], b[key]));
};

export const pruneUntouchedLossBlocks = (jobConfig: JobConfig): JobConfig => {
  const process: any = jobConfig?.config?.process?.[0];
  if (!process) return jobConfig;
  const untouchedKeys = (obj: any, blockDefaults: [string, Record<string, any>][]) =>
    blockDefaults.filter(([key, defaults]) => obj?.[key] != null && deepEqual(obj[key], defaults)).map(([key]) => key);
  const keysToRemove = untouchedKeys(process, lossBlockDefaults);
  const trainKeysToRemove = untouchedKeys(process.train, trainBlockDefaults);
  if (keysToRemove.length === 0 && trainKeysToRemove.length === 0) return jobConfig;
  const prunedProcess = { ...process };
  for (const key of keysToRemove) {
    delete prunedProcess[key];
  }
  if (trainKeysToRemove.length > 0) {
    prunedProcess.train = { ...process.train };
    for (const key of trainKeysToRemove) {
      delete prunedProcess.train[key];
    }
  }
  return {
    ...jobConfig,
    config: {
      ...jobConfig.config,
      process: [prunedProcess, ...jobConfig.config.process.slice(1)],
    },
  };
};
