/**
 * GPU API response
 */

export interface GpuUtilization {
  gpu: number;
  memory: number;
}

export interface GpuMemory {
  total: number;
  free: number;
  used: number;
  // unified memory (e.g. GB10): figures are the system RAM pool the GPU shares
  shared?: boolean;
}

export interface GpuPower {
  draw: number;
  limit: number;
}

export interface GpuClocks {
  graphics: number;
  memory: number;
}

export interface GpuFan {
  speed: number;
}

export interface GpuInfo {
  index: number;
  name: string;
  driverVersion: string;
  temperature: number;
  utilization: GpuUtilization;
  memory: GpuMemory;
  power: GpuPower;
  clocks: GpuClocks;
  fan: GpuFan;
}

export interface CpuInfo {
  name: string;
  cores: number;
  temperature: number;
  totalMemory: number;
  freeMemory: number;
  availableMemory: number;
  currentLoad: number;
}

export interface GPUApiResponse {
  hasNvidiaSmi: boolean;
  isMac: boolean;
  gpus: GpuInfo[];
  error?: string;
}

/**
 * System monitor stream (SSE at /api/monitor)
 */

// Rolling history only logs load + memory; everything else (temps, fans,
// power, clocks) is instantaneous-only via MonitorSample.
export interface MonitorHistoryPoint {
  t: number; // epoch ms
  cpu: { load: number; memUsedMb: number };
  // one entry per GPU, same order as MonitorSample.gpu.gpus (sorted by index)
  gpus: { load: number; memUsedMb: number }[];
}

export interface MonitorSample {
  t: number;
  cpu: CpuInfo | null;
  gpu: GPUApiResponse;
}

export interface MonitorInit extends MonitorSample {
  history: MonitorHistoryPoint[];
}

/**
 * Training configuration
 */

export interface NetworkConfig {
  type: string;
  linear: number;
  linear_alpha: number;
  conv: number;
  conv_alpha: number;
  lokr_full_rank: boolean;
  lokr_factor: number;
  dropout?: number | null;
  pretrained_lora_path?: string | null;
  network_kwargs: {
    ignore_if_contains: string[];
    only_if_contains?: string[];
  };
  transformer_only?: boolean;
}

export interface SaveConfig {
  dtype: string;
  save_every: number;
  max_step_saves_to_keep: number;
  save_format: string;
  push_to_hub: boolean;
  hf_repo_id?: string | null;
  hf_private?: boolean;
}

export interface DatasetConfig {
  batch_size?: number;
  folder_path: string;
  dataset_path?: string | null;
  mask_path: string | null;
  mask_min_value: number;
  default_caption: string;
  caption_ext: string;
  caption_dropout_rate: number;
  shuffle_tokens?: boolean;
  is_reg: boolean;
  network_weight: number;
  cache_latents_to_disk?: boolean;
  resolution: number[];
  native_resolution?: boolean;
  controls: string[];
  control_path?: string | null;
  num_frames: number;
  shrink_video_to_frames: boolean;
  do_i2v?: boolean;
  do_audio?: boolean;
  audio_normalize?: boolean;
  audio_preserve_pitch?: boolean;
  fps?: number;
  flip_x: boolean;
  flip_y: boolean;
  num_repeats?: number;
  control_path_1?: string | null;
  control_path_2?: string | null;
  control_path_3?: string | null;
  auto_frame_count?: boolean;
  // false: training-time auto recaption leaves this dataset's captions alone
  auto_recaption?: boolean;
  // Per-dataset depth overrides; undefined means inherit the global depth config.
  depth_loss_weight?: number;
  depth_loss_min_t?: number;
  depth_loss_max_t?: number;
  // undefined = inherit global; 'sum' = force off for this dataset; 'diffusion_depth' = alternate.
  loss_split?: 'diffusion_depth' | 'sum';
  // Per-dataset normal-anchor overrides; undefined means inherit the global normal config.
  normal_loss_weight?: number;
  normal_loss_min_t?: number;
  normal_loss_max_t?: number;
  // Per-dataset body-proportion overrides; undefined means inherit the global config.
  body_proportion_loss_weight?: number;
  body_proportion_loss_min_t?: number;
  body_proportion_loss_max_t?: number;
  // Per-dataset face-identity overrides; undefined means inherit the global face_id config.
  identity_loss_weight?: number;
  identity_loss_min_t?: number;
  identity_loss_max_t?: number;
  identity_loss_min_cos?: number;
  // Per-dataset body-shape overrides; undefined means inherit the global body_shape config.
  body_shape_loss_weight?: number;
  body_shape_loss_min_t?: number;
  body_shape_loss_max_t?: number;
  body_shape_loss_min_cos?: number;
  // Per-dataset vae-anchor overrides; undefined means inherit the global vae_anchor config.
  vae_anchor_loss_weight?: number;
  vae_anchor_loss_min_t?: number;
  vae_anchor_loss_max_t?: number;
  invert_mask?: boolean;
  keep_tokens?: number;
  token_dropout_rate?: number;
  replacements?: string[];
  cache_latents?: boolean;
  num_workers?: number;
  pin_memory?: boolean;
  prefetch_factor?: number;
  buckets?: boolean;
  bucket_tolerance?: number;
  random_crop?: boolean;
  square_crop?: boolean;
  random_scale?: boolean;
}

export interface RecaptionConfig {
  enabled?: boolean;
  // 'api': endpoint whenever configured, else spare GPU. 'gpu': spare GPU first, else endpoint.
  prefer?: 'api' | 'gpu';
  max_attempts?: number;
  stop_after?: number;
  on_give_up?: 'best' | 'original';
  proposals_only?: boolean;
  caption_prompt?: string;
  api?: {
    api_base_url?: string;
    api_key?: string;
    model_name_or_path?: string;
    max_res?: number;
    max_new_tokens?: number;
    temperature?: number;
    system_prompt?: string;
    reasoning_effort?: 'none' | 'minimal' | 'low' | 'medium' | 'high';
    analyze_first?: boolean;
    analysis_reasoning_effort?: 'none' | 'minimal' | 'low' | 'medium' | 'high';
    [key: string]: any;
  };
  gpu?: {
    captioner?: string;
    model_name_or_path?: string;
    [key: string]: any;
  };
  min_free_vram_gb?: number;
  idle_shutdown_seconds?: number;
}

export interface EMAConfig {
  use_ema: boolean;
  ema_decay: number;
  save_raw_weights?: boolean;
}

export interface WeightNoiseConfig {
  enabled: boolean;
  mode: 'absolute' | 'relative';
  sigma: number;
  bound_norm: boolean;
  log_every: number;
}

export interface GradientNoiseConfig {
  enabled: boolean;
  mode: 'absolute' | 'relative' | 'neelakantan';
  sigma: number;
  eta: number;
  gamma: number;
  log_every: number;
}

export interface DepthConsistencyConfig {
  loss_weight: number;
  loss_min_t: number;
  loss_max_t: number;
  model_id: string;
  input_size: number;
  pixel_blur_sigma: number;
  ssi_weight: number;
  grad_weight: number;
  grad_scales: number;
  mask_source: 'none' | 'subject' | 'body';
  grad_checkpoint: boolean;
  preview_every: number;
  preview_only: boolean;
  preview_max_keep: number;
}

export interface NormalIDConfig {
  loss_weight: number;
  loss_min_t: number;
  loss_max_t: number;
  model_id: string;
  grad_checkpoint: boolean;
  preview_every: number;
  preview_only: boolean;
  preview_max_keep: number;
}

export interface BodyProportionConfig {
  loss_weight: number;
  loss_min_t: number;
  loss_max_t: number;
  include_head: boolean;
}

export interface FaceIDConfig {
  identity_loss_weight: number;
  identity_loss_min_t: number;
  identity_loss_max_t: number;
  identity_loss_min_cos: number;
  face_model: string;
  identity_loss_decoded_det_threshold: number;
  identity_loss_use_average?: boolean;
  identity_loss_average_blend?: number;
  identity_loss_use_random?: boolean;
  identity_loss_num_refs?: number;
  identity_loss_crop_decode?: boolean;
}

export interface SubjectMaskConfig {
  enabled: boolean;
  yolo_ckpt: string;
  yolo_conf: number;
  primary_only: boolean;
  sam_size: string;
  segformer_res: number;
  cache_resolution: number;
  dtype: string;
  body_close_radius: number;
  mask_dilate_radius: number;
  skin_bias: number;
  background_loss_weight?: number | null;
  clothing_loss_weight?: number | null;
  body_loss_weight?: number | null;
  subject_identity_dataset?: string | null;
  match_threshold?: number;
  match_margin?: number;
  subject_person_loss_weight?: number | null;
  others_person_loss_weight?: number | null;
  perceptual_restrict_to_body: boolean;
  save_debug_previews: boolean;
}

export interface BodyShapeConfig {
  loss_weight: number;
  loss_min_t: number;
  loss_max_t: number;
  loss_min_cos: number;
}

export interface VAEAnchorConfig {
  loss_weight: number;
  loss_min_t: number;
  loss_max_t: number;
  vae_model_path: string;
}

export interface ValidationItem {
  image_path: string;
  prompt: string;
}

export interface ValidationConfig {
  validation_items: ValidationItem[];
  resolution: number;
  validate_every_n_steps: number;
  validation_sigmas?: number[];
}

export interface TrainConfig {
  batch_size: number;
  bypass_guidance_embedding?: boolean;
  steps: number;
  resume_mode?: 'auto' | 'continue' | 'exact' | 'weights_only';
  gradient_accumulation: number;
  train_unet: boolean;
  train_text_encoder: boolean;
  gradient_checkpointing: boolean;
  gradient_checkpointing_skip_blocks?: number;
  noise_scheduler: string;
  timestep_type: string;
  content_or_style: string;
  optimizer: string;
  lr: number;
  per_image_adaptive_lr?: boolean;
  per_image_adaptive_lr_stats_only?: boolean;
  per_image_adaptive_lr_window_steps?: number | null;
  per_image_adaptive_lr_warmup_windows?: number | null;
  per_image_adaptive_lr_recaption?: RecaptionConfig;
  ema_config?: EMAConfig;
  weight_noise?: WeightNoiseConfig;
  gradient_noise?: GradientNoiseConfig;
  // undefined = Auto, null = force sum (off), 'diffusion_depth' = force alternation.
  loss_split?: 'diffusion_depth' | null;
  dtype: string;
  unload_text_encoder: boolean;
  cache_text_embeddings: boolean;
  loss_reporting?: boolean;
  optimizer_params: {
    weight_decay: number;
  };
  skip_first_sample: boolean;
  force_first_sample: boolean;
  disable_sampling: boolean;
  diff_output_preservation: boolean;
  diff_output_preservation_multiplier: number;
  diff_output_preservation_class: string;
  blank_prompt_preservation?: boolean;
  blank_prompt_preservation_multiplier?: number;
  switch_boundary_every: number;
  loss_type: 'mse' | 'mae' | 'wavelet' | 'stepped';
  do_differential_guidance?: boolean;
  differential_guidance_scale?: number;
  do_signal_correction_noise?: boolean;
  signal_correction_noise_scale?: number;
  pool_datasets?: boolean;
  audio_loss_multiplier?: number;
  max_loss?: number | null;
  validation_config?: ValidationConfig;
  do_guidance_loss?: boolean;
  guidance_loss_target?: number;
  guidance_loss_sigma_min?: number;
  lr_scheduler?: string;
  unet_lr?: number | null;
  text_encoder_lr?: number | null;
  min_snr_gamma?: number | null;
  snr_gamma?: number | null;
  noise_offset?: number;
  min_denoising_steps?: number;
  max_denoising_steps?: number;
}


export interface QuantizeKwargsConfig {
  exclude: string[];
}

export interface ModelConfig {
  name_or_path: string;
  quantize: boolean;
  quantize_te: boolean;
  qtype: string;
  qtype_te: string;
  quantize_kwargs?: QuantizeKwargsConfig;
  arch: string;
  low_vram: boolean;
  model_kwargs: { [key: string]: any };
  layer_offloading?: boolean;
  layer_offloading_transformer_percent?: number;
  layer_offloading_text_encoder_percent?: number;
  assistant_lora_path?: string;
  unconditional_lora_path?: string;
  compile?: boolean;
  block_compile?: boolean;
  compile_mode?: 'default' | 'lite' | 'reduce-overhead' | 'max-autotune' | 'max-autotune-no-cudagraphs';
  compile_fullgraph?: boolean;
  compile_dynamic?: boolean | 'seq';
  convrot8_backend?: 'native' | 'comfy_kitchen';
  convrot8_backward?: 'native' | 'w8a8' | 'w8a8_cuda';
  cache_size_limit?: number;
  vae_path?: string | null;
  te_name_or_path?: string | null;
  extras_name_or_path?: string | null;
}

export interface SampleItem {
  prompt: string;
  width?: number;
  height?: number;
  neg?: string;
  seed?: number;
  guidance_scale?: number;
  sample_steps?: number;
  fps?: number;
  num_frames?: number;
  duration?: number;
  ctrl_img?: string | null;
  ctrl_idx?: number;
  network_multiplier?: number;
  raw_weights?: boolean;
  ctrl_img_1?: string | null;
  ctrl_img_2?: string | null;
  ctrl_img_3?: string | null;
}

export interface SampleConfig {
  sampler: string;
  sample_every: number;
  sample_start_step: number;
  width: number;
  height: number;
  prompts?: string[];
  samples: SampleItem[];
  neg: string;
  seed: number;
  walk_seed: boolean;
  guidance_scale: number;
  sample_steps: number;
  num_frames: number;
  fps: number;
  format?: string;
  duration?: number;
}

export interface LoggingConfig {
  log_every: number;
  use_ui_logger: boolean;
}

export interface SliderConfig {
  guidance_strength?: number;
  anchor_strength?: number;
  positive_prompt?: string;
  negative_prompt?: string;
  target_class?: string;
  anchor_class?: string | null;
}

export interface IdentityIsolationSubject {
  folder_path: string;
  trigger: string;
  class_name: string;
}

export interface IdentityIsolationConfig {
  preset?: 'off' | 'dop_only' | 'full';
  fused_captions?: boolean;
  composites?: boolean;
  composite_count?: number;
  composite_lr_multiplier?: number;
  dop_enabled?: boolean;
  dop_interval?: number;
  dop_weight?: number;
  balance_subjects?: boolean;
  stranger_asset_dir?: string;
  generated_dir?: string;
  seed?: number;
  subjects?: IdentityIsolationSubject[];
}

// Second-GPU companion (toolkit/companion.py): one extra process the job
// starts on another GPU. 'helper' trains part of every round (training
// share), 'previews' renders the sample rounds, 'helper_previews' does both.
export type CompanionMode = 'off' | 'helper' | 'previews' | 'helper_previews';

export interface CompanionConfig {
  mode: CompanionMode;
  gpu: string;
  // helper modes: the helper's starting share of each round (adapts after)
  frac?: number;
  // previews mode only: transformer qtype on the second GPU; unset = same as training
  preview_qtype?: string;
}

export interface ProcessConfig {
  type: string;
  // Process-level: consumed via get_conf('companion') on the training job.
  companion?: CompanionConfig;
  sqlite_db_path?: string;
  training_folder: string;
  performance_log_every: number;
  trigger_word: string | null;
  device: string;
  network?: NetworkConfig;
  slider?: SliderConfig;
  identity_isolation?: IdentityIsolationConfig;
  save: SaveConfig;
  datasets: DatasetConfig[];
  train: TrainConfig;
  logging: LoggingConfig;
  model: ModelConfig;
  sample: SampleConfig;
  // Process-level (not TrainConfig): consumed via get_conf('depth_consistency').
  depth_consistency?: DepthConsistencyConfig;
  // Process-level (not TrainConfig): consumed via get_conf('normal_id').
  normal_id?: NormalIDConfig;
  // Process-level (not TrainConfig): consumed via get_conf('body_proportion').
  body_proportion?: BodyProportionConfig;
  // Process-level (not TrainConfig): consumed via get_conf('face_id').
  face_id?: FaceIDConfig;
  // Process-level (not TrainConfig): consumed via get_conf('subject_mask').
  subject_mask?: SubjectMaskConfig;
  // Process-level (not TrainConfig): consumed via get_conf('body_shape').
  body_shape?: BodyShapeConfig;
  // Process-level (not TrainConfig): consumed via get_conf('vae_anchor').
  vae_anchor?: VAEAnchorConfig;
}

export interface ConfigObject {
  name: string;
  process: ProcessConfig[];
}

export interface MetaConfig {
  name: string;
  version: string;
}

export interface JobConfig {
  job: string;
  config: ConfigObject;
  meta: MetaConfig;
}

// A LoRA published on the hub, offered for a specific model option. `path` is a
// 'org/repo/path_to/file.safetensors' reference; the backend looks for it under
// the models folder first and downloads it into MODELS_PATH/loras if missing.
export interface CloudLora {
  path: string;
  name: string;
  description?: string;
}

export interface CaptionLora {
  path: string;
  name: string;
  strength: number;
}

export interface CaptionProcessConfig {
  type: string;
  sqlite_db_path?: string;
  device: string;
  caption: {
    model_name_or_path: string;
    model_name_or_path2?: string;
    dtype: string;
    quantize: boolean;
    qtype: string;
    low_vram: boolean;
    extensions: string[];
    path_to_caption: string;
    recaption: boolean;
    // caption only these files under path_to_caption (always recaptioned)
    only_files?: string[];
    // name the main subject by this word in captions (prefilled from a training job using this dataset)
    trigger_word?: string;
    // class DOP swaps the trigger for; captions leave that noun out ('' = cleared by hand)
    dop_class?: string;
    compile?: boolean;
    caption_prompt?: string;
    max_res?: number;
    max_new_tokens?: number;
    fixed_caption?: string;
    caption_format?: string;
    extract_vocals_before_transcribe?: boolean;
    keep_timestamps?: boolean;
    caption_extension?: string;
    thinking?: boolean;
    batch_size?: number;
    layer_offloading?: boolean;
    layer_offloading_percent?: number;
    loras?: CaptionLora[];
    // Qwen3.8 captioner
    mtp?: boolean;
    mtp_depth?: number;
    cuda_graph?: boolean;
    vision_bf16?: boolean;
    video_fps?: number;
    system_prompt?: string;
    caption_grounding?: boolean;
    grounding_caption_extension?: string | null;
    // OpenAI-compatible API captioner
    api_base_url?: string;
    api_key?: string;
    temperature?: number;
    reasoning_effort?: 'none' | 'minimal' | 'low' | 'medium' | 'high';
    thinking_budget?: number;
    concurrency?: number;
    video_frames?: number;
    request_timeout?: number;
    max_retries?: number;
    extra_body?: { [key: string]: any };
    // look-then-write: analysis request first, then the caption from its findings
    analyze_first?: boolean;
    analysis_prompt?: string;
    analysis_reasoning_effort?: 'none' | 'minimal' | 'low' | 'medium' | 'high';
    analysis_max_new_tokens?: number;
    use_existing_caption?: boolean;
  };
}

export interface CaptionConfigObject {
  name: string;
  process: CaptionProcessConfig[];
}

export interface CaptionJobConfig {
  job: string;
  config: CaptionConfigObject;
}

export interface ConfigDoc {
  title: string | React.ReactNode;
  description: React.ReactNode;
  summary?: string;
}

export interface SelectOption {
  readonly value: string;
  readonly label: string;
}
export interface GroupedSelectOption {
  readonly label: string;
  readonly options: SelectOption[];
}

export type JobStatus = 'queued' | 'running' | 'stopping' | 'stopped' | 'completed' | 'error';
