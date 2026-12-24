import copy
import glob
import inspect
import hashlib
import json
import random
import shutil
from collections import OrderedDict
import math
import os
import time
import re
import traceback
import tempfile
from typing import Union, List, Optional

import numpy as np
import yaml
from PIL import Image, ImageOps
from torchvision import transforms
from diffusers import T2IAdapter, ControlNetModel
from diffusers.training_utils import compute_density_for_timestep_sampling
from safetensors.torch import save_file, load_file
# from lycoris.config import PRESET
from torch.utils.data import DataLoader
import torch
import torch.backends.cuda
from huggingface_hub import HfApi, interpreter_login
from toolkit.memory_management import MemoryManager

from toolkit.basic import value_map
from toolkit.buckets import get_bucket_for_image_size
from toolkit.clip_vision_adapter import ClipVisionAdapter
from toolkit.custom_adapter import CustomAdapter
from toolkit.lazy_file_list import retain_mutable_items
from toolkit.data_loader import (
    get_dataloader_from_datasets,
    trigger_dataloader_setup_epoch,
    get_dataloader_datasets,
    get_dataloader_state,
    load_dataloader_state,
)
from toolkit.data_transfer_object.data_loader import FileItemDTO, DataLoaderBatchDTO
from toolkit.ema import ExponentialMovingAverage
from toolkit.embedding import Embedding
from toolkit.image_utils import show_tensors, show_latents, reduce_contrast
from toolkit.ip_adapter import IPAdapter
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.lorm import convert_diffusers_unet_to_lorm, count_parameters, print_lorm_extract_details, \
    lorm_ignore_if_contains, lorm_parameter_threshold, LORM_TARGET_REPLACE_MODULE
from toolkit.lycoris_special import LycorisSpecialNetwork
from toolkit.models.decorator import Decorator
from toolkit.network_mixins import Network
from toolkit.optimizer import get_optimizer
from toolkit.optimizer_runtime import (
    OptimizerRuntimeAdapter,
    mean_window_scale,
    clear_optimizer_gradients,
    unwrap_optimizer as unwrap_runtime_optimizer,
    uses_adaptive_lr_step_scale,
)
from toolkit.h3_modality_routing import bind_modality_router
from toolkit.h3_train_blocks import (
    prepare_h3_default_guards,
    prepare_train_blocks,
    verify_train_blocks,
)
from toolkit.h3_tread import bind_tread, read_tread_seed, set_tread_step
from toolkit.category_stop import bind_category_stop, category_kinds, window_category_kinds
from toolkit.low_noise_share import bind_low_noise_share
from toolkit.low_noise_schedule import bind_low_noise_share_schedule
from toolkit.timestep_focus import TimestepFocus, validate_timestep_focus
from toolkit.h3_dopsd import (
    bind_dopsd,
    identity_first_step_scale,
    identity_first_teacher_active,
)
from toolkit.paths import CONFIG_ROOT
from toolkit.progress_bar import ToolkitProgressBar
from toolkit.prompt_utils import concat_prompt_embeds
from toolkit.reference_adapter import ReferenceAdapter
from toolkit.sampler import get_sampler
from toolkit.saving import save_t2i_from_diffusers, load_t2i_model, save_ip_adapter_from_diffusers, \
    load_ip_adapter_model, load_custom_adapter_model

from toolkit.scheduler import get_lr_scheduler
from toolkit.sd_device_states_presets import get_train_sd_device_state_preset
from toolkit.stable_diffusion_model import StableDiffusion, BlankNetwork, PreviewStateRestorationError
# the previews' force-eager stance, shared with the training-maps trigger probe
from toolkit.util.eager_stance import force_eager_stance as _force_eager_stance

from jobs.process import BaseTrainProcess
from toolkit.metadata import get_meta_for_safetensors, add_base_model_info_to_meta, \
    parse_metadata_from_safetensors
from toolkit.train_tools import get_torch_dtype, LearnableSNRGamma, apply_learnable_snr_gos, apply_snr_weight
import gc

from tqdm import tqdm

from toolkit.config_modules import SaveConfig, LoggingConfig, SampleConfig, NetworkConfig, TrainConfig, ModelConfig, \
    GenerateImageConfig, EmbeddingConfig, DatasetConfig, preprocess_dataset_raw_config, AdapterConfig, GuidanceConfig, validate_configs, \
    DecoratorConfig
from toolkit.admission import raise_for_process_admission
from toolkit.perceptual_config_compat import normalize_perceptual_config
from toolkit.identity_isolation_data import configure_isolation, isolation_exposure_report
from toolkit.identity_isolation_training import (
    isolation_lr_multiplier,
    validate_isolation_optimizer,
)
from toolkit import force_hf_hub_progress_bars
from toolkit.hf_token_retry import install_hf_token_retry
from toolkit.logging_aitk import UILogger, create_logger, loss_report_batching_conflict
from diffusers import FluxTransformer2DModel
from toolkit.accelerator import get_accelerator, unwrap_model
from toolkit.print import print_acc, print_event
from accelerate import Accelerator
import transformers
import diffusers
import hashlib

from toolkit.util.blended_blur_noise import get_blended_blur_noise
from toolkit.util.get_model import get_model_class
from toolkit.basic import flush


def _apply_gradient_checkpointing_skip_blocks(unet, train_config) -> None:
    """Partial gradient checkpointing: the last N trunk blocks keep their
    activations (toolkit/util/partial_checkpointing.py). Fails fast on
    architectures without the set_gradient_checkpointing_skip_blocks contract
    rather than silently ignoring the setting."""
    skip = train_config.gradient_checkpointing_skip_blocks
    if not skip:
        return
    setter = getattr(unet, 'set_gradient_checkpointing_skip_blocks', None)
    if not callable(setter):
        raise ValueError(
            f"gradient_checkpointing_skip_blocks: {skip} is not supported for "
            f"{type(unet).__name__}: this architecture does not implement partial "
            "checkpointing"
        )
    setter(skip)
    print_acc(
        f"Partial gradient checkpointing: the last {skip} trunk blocks "
        "keep their activations"
    )


def _use_block_compile(
    block_compile: bool,
    gradient_checkpointing: bool,
    allow_under_checkpointing: bool = False,
) -> bool:
    # Block compile under gradient checkpointing is opt-in via
    # model.block_compile_with_checkpointing. The compiled recompute path is
    # validated only with native ConvRot8: the comfy_kitchen backend and the
    # w8a8 backward deterministically break under it (first-backward
    # CheckpointError / first-step segfault) and are rejected at config
    # validation — see validate_block_compile_under_checkpointing.
    if not block_compile:
        return False
    if gradient_checkpointing:
        return allow_under_checkpointing
    return True


def _render_summary(seconds: float, n_images: int) -> str:
    """'rendered 8 images in 56s (7.0 s/image)' for preview render logs."""
    if n_images > 0:
        return f"rendered {n_images} images in {seconds:.0f}s ({seconds / n_images:.1f} s/image)"
    return f"rendered in {seconds:.0f}s"


def _is_out_of_memory(error: BaseException) -> bool:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


# A one-off non-finite loss costs its own step; this many in a row means the run is broken.
MAX_CONSECUTIVE_NONFINITE = 3


def _batch_file_names(batch_list) -> str:
    """The files of a step's batches, for a log line."""
    names = [
        os.path.basename(str(item.path))
        for batch in batch_list if batch is not None
        for item in (getattr(batch, "file_items", None) or [])
        if getattr(item, "path", None)
    ]
    if not names:
        return "unknown"
    extra = f" (+{len(names) - 8} more)" if len(names) > 8 else ""
    return ", ".join(names[:8]) + extra


def _without_nonfinite(logs) -> dict:
    """Pending log values without NaN / inf, which a skipped step may have left behind."""
    return {
        key: value for key, value in (logs or {}).items()
        if not (isinstance(value, float) and not math.isfinite(value))
    }


class BaseSDTrainProcess(BaseTrainProcess):
    # True on trainers whose hook_train_loop opens the optimizer runtime window
    # (see _open_optimizer_runtime_window); category_stop anchor mode needs it
    supports_category_anchor = False
    num_consecutive_nonfinite = 0
    num_nonfinite_steps = 0

    def __init__(self, process_id: int, job, config: OrderedDict, custom_pipeline=None):
        # Admission can import the package without Hugging Face. Enable the
        # progress policy only for the actual training runtime.
        force_hf_hub_progress_bars()
        install_hf_token_retry()
        super().__init__(process_id, job, config)
        # Perceptual-fork configs keep every anchor under face_id; translate
        # before any section is parsed so those losses are not silently dropped.
        _compat = normalize_perceptual_config(self.config)
        for _msg in _compat.messages():
            print(f"[perceptual config] {_msg}")
        if _compat.conflicts:
            raise ValueError("; ".join(
                f"face_id.{k}={legacy!r} conflicts with {dst}={existing!r}"
                for k, dst, legacy, existing in _compat.conflicts
            ))
        self.config = _compat.process
        self.isolation_config = configure_isolation(self.config)
        # per-job reset of the process-wide W8A8 backward flag so a native
        # (or non-krea2) job never inherits the previous job's mode; the krea2
        # loader re-enables it from model.convrot8_backward / the env hatch
        from toolkit.util.convrot_quant import set_w8a8_backward, w8a8_backward_env_requested

        set_w8a8_backward(w8a8_backward_env_requested())
        self.accelerator: Accelerator = get_accelerator()
        if self.accelerator.is_local_main_process:
            transformers.utils.logging.set_verbosity_warning()
            diffusers.utils.logging.set_verbosity_error()
        else:
            transformers.utils.logging.set_verbosity_error()
            diffusers.utils.logging.set_verbosity_error()
        
        self.sd: StableDiffusion
        self.embedding: Union[Embedding, None] = None

        self.custom_pipeline = custom_pipeline
        self.step_num = 0
        # ``step_num`` is the processed-input clock.  This separate counter
        # advances only after a real optimizer update and is the lifecycle
        # boundary consumed by scheduler/EMA and raw checkpoints.
        self.completed_update_id = 0
        self.start_step = 0
        self.epoch_num = 0
        self.last_save_step = 0
        self.loss_watch = None
        self.recaption = None  # toolkit.recaption.RecaptionManager on the main process
        self._recaption_dataloader = None
        self._recaption_peer = False
        self._recaption_peer_seq = 0
        self.optimizer_runtime = None
        self._adaptive_lr_members = {}
        self.modality_router = None
        self._post_step_active_ids = None
        self._post_step_active_resolved = False
        self._low_noise_shift = None
        self._low_noise_schedule = None
        self._low_noise_lr_scale = 1.0
        self.timestep_focus = None
        self.category_stop = None
        self._category_window_kinds = set()


        # start at 1 so we can do a sample at the start
        self.grad_accumulation_step = 1
        # if true, then we do not do an optimizer step. We are accumulating gradients
        self._last_optimizer_update_success = False
        self._last_optimizer_update_skipped = False
        self._last_objective_eligible = True
        self._optimizer_window_active = False
        self._window_sample_total = 0
        self._window_has_objective = False
        self.is_grad_accumulation_step = False
        self.device = str(self.accelerator.device)
        self.device_torch = self.accelerator.device
        network_config = self.get_conf('network', None)
        if network_config is not None:
            self.network_config = NetworkConfig(**network_config)
        else:
            self.network_config = None
        self.train_config = TrainConfig(**self.get_conf('train', {}))
        self.resume_mode = self.train_config.resume_mode
        self._resume_state_path = os.path.join(self.save_root, "training_state.pt")
        self._resume_state = None
        self._weights_only_owns_raw_state = False
        self._resume_state_restored = False
        self._resume_next_step = None
        # Watcher is created when either the live feature OR stats-only mode is on. stats-only
        # runs observe()/epoch_boundary() (so verdicts/resolution lines print) but the multiplier
        # write below is skipped — see the train loop. If both flags are set, stats-only wins and
        # no multiplier is applied.
        if self.train_config.per_image_adaptive_lr or self.train_config.per_image_adaptive_lr_stats_only:
            from toolkit.loss_watch import PerImageAdaptiveLR
            watch_kwargs = {'log_fn': print_acc}
            if self.train_config.per_image_adaptive_lr_warmup_windows is not None:
                watch_kwargs['warmup_epochs'] = int(self.train_config.per_image_adaptive_lr_warmup_windows)
            self.loss_watch = PerImageAdaptiveLR(**watch_kwargs)
            if self.train_config.per_image_adaptive_lr_stats_only:
                print_acc("[adaptive-lr] stats-only mode: per-image loss is tracked and verdicts are "
                          "printed, but loss multipliers are NOT applied — training is unaffected.")
        model_config = self.get_conf('model', {})
        self.modules_being_trained: List[torch.nn.Module] = []

        # update modelconfig dtype to match train
        model_config['dtype'] = self.train_config.dtype
        self.model_config = ModelConfig(**model_config)

        self.save_config = SaveConfig(**self.get_conf('save', {}))
        self.sample_config = SampleConfig(**self.get_conf('sample', {}))
        first_sample_config = self.get_conf('first_sample', None)
        if first_sample_config is not None:
            self.has_first_sample_requested = True
            self.first_sample_config = SampleConfig(**first_sample_config)
        else:
            self.has_first_sample_requested = False
            self.first_sample_config = self.sample_config
        self.logging_config = LoggingConfig(**self.get_conf('logging', {}))
        self.logger = create_logger(self.logging_config, config, self.save_root)
        self.loss_report_rows = None
        self.record_loss_examples = (
            self.train_config.loss_reporting
            and self.accelerator.is_main_process
            and isinstance(self.logger, UILogger)
        )
        if self.record_loss_examples:
            conflict = loss_report_batching_conflict(self.train_config)
            if conflict:
                print_acc(f"Per-image loss reporting is disabled with {conflict}.")
                self.record_loss_examples = False
        self.optimizer: torch.optim.Optimizer = None
        self.lr_scheduler = None
        self.data_loader: Union[DataLoader, None] = None
        self.data_loader_reg: Union[DataLoader, None] = None
        self.trigger_word = self.get_conf('trigger_word', None)

        self.guidance_config: Union[GuidanceConfig, None] = None
        guidance_config_raw = self.get_conf('guidance', None)
        if guidance_config_raw is not None:
            self.guidance_config = GuidanceConfig(**guidance_config_raw)

        # store is all are cached. Allows us to not load vae if we don't need to
        self.is_latents_cached = True
        raw_datasets = self.get_conf('datasets', None)
        if raw_datasets is not None and len(raw_datasets) > 0:
            raw_datasets = preprocess_dataset_raw_config(raw_datasets)
        self.datasets = None
        self.datasets_reg = None
        # two-GPU training share state (toolkit/training_share.py); set up in
        # run() when a share config is present, None otherwise
        self._share = None
        # second-GPU companion (toolkit/companion.py). On the LEAD:
        # _companion_cfg is its `companion` block, _companion the running
        # process and _preview_queue the offload queue when it renders
        # previews. On the COMPANION: _companion_worker is its
        # `companion_worker` block. Parsed in SDTrainer.__init__.
        self._companion_cfg = None
        self._companion_worker = None
        self._companion = None
        self._preview_queue = None
        # lead: last companion render status echoed by _relay_preview_status
        self._relayed_preview = None
        self._preview_offload_failed = False
        self._sampling_final = False
        self._sample_timestamp_override = None
        self._sample_folder_override = None
        self._helper_render_queue = None
        self.dataset_configs: List[DatasetConfig] = []
        self.params = []
        
        # add dataset text embedding cache to their config
        if self.train_config.cache_text_embeddings:
            for raw_dataset in raw_datasets:
                raw_dataset['cache_text_embeddings'] = True

        # pass diff output preservation to the datasets so the data loader can build
        # and cache the DOP caption (dataset trigger word replaced with the class)
        if self.train_config.diff_output_preservation and raw_datasets is not None:
            for raw_dataset in raw_datasets:
                raw_dataset['diff_output_preservation'] = True
                raw_dataset['diff_output_preservation_class'] = self.train_config.diff_output_preservation_class
                # a dataset may carry its own trigger -> class map; otherwise it
                # gets the train level one so multi trigger captions are built the
                # same way the trainer builds them live (toolkit.dop_triggers)
                if not raw_dataset.get('dop_trigger_map'):
                    raw_dataset['dop_trigger_map'] = dict(self.train_config.dop_trigger_map)
        
        if raw_datasets is not None and len(raw_datasets) > 0:
            for raw_dataset in raw_datasets:
                dataset = DatasetConfig(**raw_dataset)
                # handle trigger word per dataset
                if (
                    dataset.trigger_word is None
                    and self.trigger_word is not None
                    and dataset.isolation_category != "composite"
                ):
                    dataset.trigger_word = self.trigger_word
                is_caching = dataset.cache_latents or dataset.cache_latents_to_disk
                if not is_caching:
                    self.is_latents_cached = False
                if dataset.is_reg:
                    if self.datasets_reg is None:
                        self.datasets_reg = []
                    self.datasets_reg.append(dataset)
                else:
                    if self.datasets is None:
                        self.datasets = []
                    self.datasets.append(dataset)
                self.dataset_configs.append(dataset)
        
        self.is_caching_text_embeddings = any(
            dataset.cache_text_embeddings for dataset in self.dataset_configs
        )

        self.embed_config = None
        embedding_raw = self.get_conf('embedding', None)
        if embedding_raw is not None:
            self.embed_config = EmbeddingConfig(**embedding_raw)
        
        self.decorator_config: DecoratorConfig = None
        decorator_raw = self.get_conf('decorator', None)
        if decorator_raw is not None:
            if not self.model_config.is_flux:
                raise ValueError("Decorators are only supported for Flux models currently")
            self.decorator_config = DecoratorConfig(**decorator_raw)

        # t2i adapter
        self.adapter_config = None
        adapter_raw = self.get_conf('adapter', None)
        if adapter_raw is not None:
            self.adapter_config = AdapterConfig(**adapter_raw)
            # sdxl adapters end in _xl. Only full_adapter_xl for now
            if self.model_config.is_xl and not self.adapter_config.adapter_type.endswith('_xl'):
                self.adapter_config.adapter_type += '_xl'

        # to hold network if there is one
        self.network: Union[Network, None] = None
        self.adapter: Union[T2IAdapter, IPAdapter, ClipVisionAdapter, ReferenceAdapter, CustomAdapter, ControlNetModel, None] = None
        self.embedding: Union[Embedding, None] = None
        self.decorator: Union[Decorator, None] = None

        is_training_adapter = self.adapter_config is not None and self.adapter_config.train

        self.do_lorm = self.get_conf('do_lorm', False)
        self.lorm_extract_mode = self.get_conf('lorm_extract_mode', 'ratio')
        self.lorm_extract_mode_param = self.get_conf('lorm_extract_mode_param', 0.25)
        # 'ratio', 0.25)

        # get the device state preset based on what we are training
        self.train_device_state_preset = get_train_sd_device_state_preset(
            device=self.device_torch,
            train_unet=self.train_config.train_unet,
            train_text_encoder=self.train_config.train_text_encoder,
            cached_latents=self.is_latents_cached,
            train_lora=self.network_config is not None,
            train_adapter=is_training_adapter,
            train_embedding=self.embed_config is not None,
            train_decorator=self.decorator_config is not None,
            train_refiner=self.train_config.train_refiner,
            unload_text_encoder=self.train_config.unload_text_encoder or self.is_caching_text_embeddings,
            require_grads=False  # we ensure them later
        )
        
        self.get_params_device_state_preset = get_train_sd_device_state_preset(
            device=self.device_torch,
            train_unet=self.train_config.train_unet,
            train_text_encoder=self.train_config.train_text_encoder,
            cached_latents=self.is_latents_cached,
            train_lora=self.network_config is not None,
            train_adapter=is_training_adapter,
            train_embedding=self.embed_config is not None,
            train_decorator=self.decorator_config is not None,
            train_refiner=self.train_config.train_refiner,
            unload_text_encoder=self.train_config.unload_text_encoder or self.is_caching_text_embeddings,
            require_grads=True  # We check for grads when getting params
        )

        # fine_tuning here is for training actual SD network, not LoRA, embeddings, etc. it is (Dreambooth, etc)
        self.is_fine_tuning = True
        if self.network_config is not None or is_training_adapter or self.embed_config is not None or self.decorator_config is not None:
            self.is_fine_tuning = False

        self.named_lora = False
        if self.embed_config is not None or is_training_adapter:
            self.named_lora = True
        self.snr_gos: Union[LearnableSNRGamma, None] = None
        self.ema: ExponentialMovingAverage = None
        
        # Static Krea/H3 admission runs after all process/dataset defaults are
        # resolved and before model, optimizer, loader or latent-cache setup.
        # The same pure resolver is exposed through ``python -m
        # toolkit.admission`` for API/UI callers.
        raise_for_process_admission(self.config, process_index=self.process_id)
        self._load_resume_state_if_present()
        self._validate_resume_runtime_support()
        validate_configs(self.train_config, self.model_config, self.save_config, self.dataset_configs)
        
        do_profiler = self.get_conf('torch_profiler', False)
        self.torch_profiler = None if not do_profiler else torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
        )
        
        self.current_boundary_index = 0
        self.steps_this_boundary = 0
        self.num_consecutive_oom = 0
        self.additional_logs = {}
        # cached latents, prompt embeds, and fixed noise for validation
        self._validation_cache = None

    def post_process_generate_image_config_list(self, generate_image_config_list: List[GenerateImageConfig]):
        # override in subclass
        return generate_image_config_list

    def sample(self, step=None, is_first=False):
        if self._previews_offloaded():
            if self._enqueue_preview(step, is_first):
                return
        return self._sample_with_state(step=step, is_first=is_first)

    def _sample_with_state(self, step=None, is_first=False, plan_only=False):
        python_rng_state = random.getstate()
        original_sample_cache = getattr(self.sd, "sample_prompts_cache", None)
        first_cache = getattr(self, "_isolation_first_sample_cache", None)
        if is_first and first_cache is not None:
            self.sd.sample_prompts_cache = first_cache
        try:
            return self._sample(step=step, is_first=is_first, plan_only=plan_only)
        finally:
            random.setstate(python_rng_state)
            self.sd.sample_prompts_cache = original_sample_cache

    # ------------------------------------------------------------------
    # second-GPU companion (toolkit/companion.py, toolkit/preview_queue.py)

    def _preview_offload_supported(self):
        """(ok, reason). Offload ships the network's weights; anything else
        that changes what a preview shows stays on the training GPU."""
        if self.network is None:
            return False, "previews offload needs a LoRA/LoKr network (full fine-tunes render locally)"
        if self.embedding is not None or self.adapter is not None:
            return False, "previews offload does not ship trained embeddings/adapters yet"
        return True, ""

    def _previews_offloaded(self) -> bool:
        if self._preview_queue is None or self._preview_offload_failed:
            return False
        if not self.accelerator.is_main_process:
            return False
        reason = None
        if self._companion is not None and not self._companion.alive():
            reason = "the companion process is not running"
        else:
            failed = self._preview_queue.renderer_failed()
            if failed:
                reason = f"the companion reported: {failed}"
        if reason is not None:
            self._preview_offload_failed = True
            if self._share is not None:
                # no more renders on the helper: stop shrinking its share for them
                self._share.helper_renders = False
            print_event(f"[previews] {reason}; rendering previews on this GPU from now on")
            return False
        return True

    def _enqueue_preview(self, step, is_first) -> bool:
        """Plan the round here (placeholders appear in the UI at once), ship
        the weights the previews must see, and keep training."""
        errors = self._preview_queue.flush_writes(timeout_s=0.0)
        for err in errors:
            print_event(f"[previews] could not post a preview job: {err}")
        timestamp = int(time.time() * 1000)
        self._sample_timestamp_override = timestamp
        try:
            self._sample_with_state(step=step, is_first=is_first, plan_only=True)
        finally:
            self._sample_timestamp_override = None
        from toolkit.preview_queue import snapshot_state_dict
        sample_config = self.first_sample_config if is_first else self.sample_config
        raw_state = None
        with torch.no_grad():
            if self.ema is not None:
                # raw_weights items render from the training weights, the rest
                # from the EMA: ship both when the round has raw items
                if any(getattr(s, 'raw_weights', False) for s in sample_config.samples):
                    raw_state = snapshot_state_dict(self.network)
                self.ema.eval()
            try:
                state = snapshot_state_dict(self.network)
            finally:
                if self.ema is not None:
                    self.ema.train()
        self._preview_queue.enqueue(
            step, is_first, timestamp, state, final=self._sampling_final,
            ema=self.ema is not None, raw_state_dict=raw_state,
        )
        print_event(f"[previews] step {step}: sample round sent to the companion GPU")
        return True

    def _start_companion(self):
        """Lead: start the second-GPU companion (after setup, so the dataset
        caches it reads are complete)."""
        cfg = self._companion_cfg
        if cfg is None or not self.accelerator.is_main_process:
            return
        import copy as _copy
        from toolkit.companion import CompanionProcess, queue_dir, reset_companion_dir
        from toolkit.preview_queue import PreviewQueue

        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
        if visible and str(cfg.gpu) in [v.strip() for v in visible.split(',')]:
            raise ValueError(
                f"companion.gpu {cfg.gpu} is the GPU this job trains on; pick a different GPU"
            )
        effective = _copy.copy(cfg)
        if cfg.renders:
            ok, reason = self._preview_offload_supported()
            if not ok or self.train_config.disable_sampling:
                if self.train_config.disable_sampling:
                    reason = "sampling is disabled"
                print_event(f"[previews] not offloading: {reason}")
                if cfg.mode == 'previews':
                    print_event("[companion] nothing left for the second GPU to do; not starting it")
                    return
                effective.mode = 'helper'
        reset_companion_dir(self.save_root)
        if effective.renders:
            self._preview_queue = PreviewQueue(queue_dir(self.save_root), log=print_event)
            self._preview_queue.reset(os.path.join(self.save_root, 'samples'))
        self._companion = CompanionProcess(effective, self.save_root, log=print_event)
        self._companion.launch(self.job.raw_config)
        import atexit
        atexit.register(self._kill_companion)

    def _finish_companion(self):
        """Lead, end of run: let the companion finish the queued previews,
        then stop it."""
        if self._companion is None:
            return
        q = self._preview_queue
        if q is not None and not self._preview_offload_failed:
            status_fn = getattr(self, 'update_status', None)

            def _on_wait(n):
                self._relay_preview_status()
                msg = f"Waiting for the companion GPU to render {n} preview round(s)"
                print_event(f"[previews] {msg}")
                if status_fn is not None:
                    try:
                        status_fn("running", msg)
                    except Exception:
                        pass

            cfg = self._companion_cfg
            if not q.wait_drained(cfg.drain_timeout_s, alive=self._companion.alive, on_wait=_on_wait):
                print_event("[previews] the companion did not finish every queued preview round; "
                          "missing previews show as placeholders")
            self._relay_preview_status()
        if q is not None:
            q.request_stop()
        self._companion.stop(grace_s=120.0)
        self._companion = None

    def _kill_companion(self):
        if self._companion is not None:
            try:
                if self._preview_queue is not None:
                    self._preview_queue.request_stop()
                self._companion.stop(grace_s=5.0)
            except Exception as e:
                print_event(f"[companion] stop failed: {e}")
            self._companion = None

    def on_error(self, e: Exception):
        self._kill_companion()
        super().on_error(e)

    def _render_preview_job(self, queue, job, state) -> bool:
        """Companion: render one queued round with the lead's weights into the
        lead's samples folder. False when previews can no longer render here."""
        result = self.network.load_state_dict(state, strict=False)
        unexpected = getattr(result, 'unexpected_keys', None)
        if unexpected:
            print_event(f"[previews] weights do not match this network ({list(unexpected)[:3]}); skipping")
            queue.drop(job, self._companion_worker.samples_dir)
            return True
        from toolkit.preview_queue import ShippedWeights

        # this process's own EMA (the config is a copy of the lead's) averages
        # weights that never train here; _sample must switch between the
        # lead's shipped states instead
        own_ema = self.ema
        self.ema = (
            ShippedWeights(self.network, state, job.get('_raw_state')) if job.get('ema') else None
        )
        t0 = time.time()
        queue.set_status('rendering', step=job.get('step'), started=t0)
        self._sample_timestamp_override = job.get('timestamp')
        self._last_sample_image_count = 0
        try:
            self._sample_with_state(step=job.get('step'), is_first=bool(job.get('is_first')))
        except Exception as e:
            print_event(f"[previews] rendering step {job.get('step')} failed: {e}")
            traceback.print_exc()
            if _is_out_of_memory(e):
                self._previews_disabled_by_oom = True
        finally:
            self._sample_timestamp_override = None
            self.ema = own_ema
        if getattr(self, '_previews_disabled_by_oom', False):
            queue.drop(job, self._companion_worker.samples_dir)
            queue.set_status('failed', reason='ran out of GPU memory while rendering previews')
            return False
        queue.finish(job)
        took = time.time() - t0
        n_images = int(getattr(self, '_last_sample_image_count', 0) or 0)
        queue.set_status('ready', done_step=job.get('step'), seconds=round(took, 1), images=n_images)
        print_event(f"[previews] step {job.get('step')}: {_render_summary(took, n_images)}")
        return True

    def _relay_preview_status(self):
        """Lead, top of each step: echo the companion GPU's render progress
        (start, then images and timing) into this console, where the previews
        would otherwise render silently on the other GPU."""
        q = self._preview_queue
        if q is None or self._preview_offload_failed:
            return
        status = q.renderer_status() or {}
        state = status.get('state')
        if state == 'rendering':
            key = ('rendering', status.get('step'))
            if key != self._relayed_preview:
                self._relayed_preview = key
                print_event(f"[previews] step {status.get('step')}: companion GPU started rendering")
        elif state == 'ready' and status.get('done_step') is not None:
            key = ('done', status.get('done_step'))
            if key != self._relayed_preview:
                self._relayed_preview = key
                took = status.get('seconds')
                if took is None:
                    print_event(f"[previews] step {status.get('done_step')}: companion GPU finished rendering")
                else:
                    print_event(
                        f"[previews] step {status.get('done_step')}: companion GPU "
                        f"{_render_summary(float(took), int(status.get('images') or 0))}"
                    )

    def _run_preview_worker(self):
        """Companion: render queued rounds until the lead asks us to stop."""
        from toolkit.preview_queue import PreviewQueue

        w = self._companion_worker
        queue = PreviewQueue(w.queue_dir, log=print_event)
        self._sample_folder_override = w.samples_dir
        queue.set_status('ready')
        print_event("[previews] ready; waiting for sample rounds from the lead")
        last_beat = time.time()
        while True:
            item = queue.take_next(w.samples_dir)
            if item is None:
                if queue.stop_requested():
                    break
                if time.time() - last_beat > 30:
                    queue.set_status('ready')
                    last_beat = time.time()
                time.sleep(0.5)
                continue
            job, state = item
            if not self._render_preview_job(queue, job, state):
                print_event("[previews] stopping; the lead renders the remaining previews itself")
                return
            flush()
        queue.set_status('stopped')
        print_event("[previews] lead finished; exiting")

    def _helper_render_pending(self):
        """Companion in helper_previews mode, at the top of a step: render
        any queued round, then put this side's training weights back."""
        w = self._companion_worker
        if w is None or not w.renders or getattr(self, '_previews_disabled_by_oom', False):
            return
        from toolkit.preview_queue import PreviewQueue, snapshot_state_dict

        if self._helper_render_queue is None:
            self._helper_render_queue = PreviewQueue(w.queue_dir, log=print_event)
            self._helper_render_queue.set_status('ready')
            self._sample_folder_override = w.samples_dir
        queue = self._helper_render_queue
        item = queue.take_next(w.samples_dir)
        if item is None:
            return
        t0 = time.time()
        job, state = item
        with torch.no_grad():
            stash = snapshot_state_dict(self.network)
        try:
            self._render_preview_job(queue, job, state)
        finally:
            self.network.load_state_dict(stash, strict=False)
            if self.train_config.unload_text_encoder:
                self.sd.text_encoder_to('cpu')
            flush()
            self.ensure_params_requires_grad()
            if self._share is not None:
                self._share.exclude_time(time.time() - t0)

    def _sample(self, step=None, is_first=False, plan_only=False):
        if not self.accelerator.is_main_process:
            return
        if getattr(self, '_previews_disabled_by_oom', False) and not plan_only:
            print_acc(f"[sample] skipped at step {step}: previews were turned off after running out of GPU memory")
            return
        if not plan_only:
            flush()
        sample_folder = self._sample_folder_override or os.path.join(self.save_root, 'samples')
        gen_img_config_list = []
        raw_gen_img_config_list = []
        # preview-checkpoint twins ('both' mode): the same EMA-window items
        # rendered on the holder's preview DiT (SFT_) after the primary pass
        sft_gen_img_config_list = []
        # read defensively: legacy StableDiffusion (not a BaseModel) has no
        # preview checkpoint hooks
        preview_checkpoint_mode = getattr(self.sd, "preview_checkpoint_mode", "") or ""
        sample_timestamp = None

        sample_config = self.first_sample_config if is_first else self.sample_config
        start_seed = sample_config.seed
        current_seed = start_seed

        test_image_paths = []
        if self.adapter_config is not None and self.adapter_config.test_img_path is not None:
            test_image_path_list = self.adapter_config.test_img_path
            # divide up images so they are evenly distributed across prompts
            for i in range(len(sample_config.prompts)):
                test_image_paths.append(test_image_path_list[i % len(test_image_path_list)])

        for i in range(len(sample_config.prompts)):
            if sample_config.walk_seed:
                current_seed = start_seed + i

            sample_item = sample_config.samples[i]
            if sample_item.seed is not None:
                current_seed = sample_item.seed

            step_num = ''
            if step is not None:
                # zero-pad 9 digits
                step_num = f"_{str(step).zfill(9)}"

            # EMA runs can route individual sample items to the raw weights
            # (sample_item.raw_weights); those generate in a second pass below
            filename_prefix = ''
            if self.ema is not None and getattr(sample_item, 'raw_weights', False):
                filename_prefix = 'RAW_'

            sample_index = str(i).zfill(len(str(len(sample_config.prompts))))
            filename = f"{filename_prefix}[time]_{step_num}_{sample_index}.{sample_config.ext}"

            output_path = os.path.join(sample_folder, filename)

            prompt = sample_config.prompts[i]

            # add embedding if there is one
            # note: diffusers will automatically expand the trigger to the number of added tokens
            # ie test123 will become test123 test123_1 test123_2 etc. Do not add this yourself here
            if self.embedding is not None:
                prompt = self.embedding.inject_embedding_to_prompt(
                    prompt, expand_token=True, add_if_not_present=False
                )
            if self.adapter is not None and isinstance(self.adapter, ClipVisionAdapter):
                prompt = self.adapter.inject_trigger_into_prompt(
                    prompt, expand_token=True, add_if_not_present=False
                )
            if self.trigger_word is not None:
                prompt = self.sd.inject_trigger_into_prompt(
                    prompt, self.trigger_word, add_if_not_present=False
                )
            if self.isolation_config is not None:
                prompt = self.isolation_config.training_caption(prompt)

            extra_args = {}
            if self.adapter_config is not None and self.adapter_config.test_img_path is not None:
                extra_args['adapter_image_path'] = test_image_paths[i]

            target_list = raw_gen_img_config_list if filename_prefix else gen_img_config_list
            image_config = GenerateImageConfig(
                prompt=prompt,  # it will autoparse the prompt
                width=sample_item.width,
                height=sample_item.height,
                negative_prompt=sample_item.neg,
                seed=current_seed,
                guidance_scale=sample_item.guidance_scale,
                guidance_rescale=sample_config.guidance_rescale,
                num_inference_steps=sample_item.sample_steps,
                sigmas=sample_item.sigmas,
                network_multiplier=sample_item.network_multiplier,
                output_path=output_path,
                output_ext=sample_config.ext,
                adapter_conditioning_scale=sample_config.adapter_conditioning_scale,
                refiner_start_at=sample_config.refiner_start_at,
                extra_values=sample_config.extra_values,
                logger=self.logger,
                num_frames=sample_item.num_frames,
                fps=sample_item.fps,
                duration=sample_item.duration,
                ctrl_img=sample_item.ctrl_img,
                ctrl_idx=sample_item.ctrl_idx,
                ctrl_img_1=sample_item.ctrl_img_1,
                ctrl_img_2=sample_item.ctrl_img_2,
                ctrl_img_3=sample_item.ctrl_img_3,
                do_cfg_norm=sample_config.do_cfg_norm,
                **extra_args
            )
            if sample_timestamp is None:
                # an offloaded round renders under the lead's planned
                # timestamp so its files land on the planned names
                sample_timestamp = self._sample_timestamp_override or image_config.gen_time
            image_config.output_filename_no_ext = image_config.output_filename_no_ext.replace(
                '[time]', str(sample_timestamp)
            )
            image_config.sample_index = i
            image_config.output_path = image_config.get_image_path()
            target_list.append(image_config)

            if preview_checkpoint_mode == "both" and not filename_prefix:
                # SFT twin: same prompt/seed/steps on the preview checkpoint, so
                # Base and SFT renders compare directly. raw_weights items stay
                # on the training model (their pass swaps weights, not models)
                sft_config = copy.copy(image_config)
                sft_config.output_filename_no_ext = (
                    "SFT_" + image_config.output_filename_no_ext
                )
                sft_config.output_path = sft_config.get_image_path()
                sft_gen_img_config_list.append(sft_config)

        # post process
        gen_img_config_list = self.post_process_generate_image_config_list(gen_img_config_list)
        raw_gen_img_config_list = self.post_process_generate_image_config_list(raw_gen_img_config_list)
        sft_gen_img_config_list = self.post_process_generate_image_config_list(sft_gen_img_config_list)
        # images this round renders (raw-weight items only render with EMA);
        # reported with companion render timings
        self._last_sample_image_count = (
            len(gen_img_config_list) + len(sft_gen_img_config_list)
            + (len(raw_gen_img_config_list) if self.ema is not None else 0)
        )

        planned_samples = []
        for configs in (gen_img_config_list, raw_gen_img_config_list, sft_gen_img_config_list):
            for image_config in configs:
                image_config.output_filename_no_ext = re.sub(
                    r"_seed--?\d+_steps-\d+$", "", image_config.output_filename_no_ext
                ) + f"_seed-{image_config.seed}_steps-{image_config.num_inference_steps}"
                image_config.output_path = image_config.get_image_path()
                planned_samples.append({
                    "filename": os.path.basename(image_config.output_path),
                    "index": image_config.sample_index,
                    "seed": image_config.seed,
                    "steps": image_config.num_inference_steps,
                })
        if planned_samples:
            plans_folder = os.path.join(sample_folder, '.sample-plans')
            os.makedirs(plans_folder, exist_ok=True)
            plan_path = os.path.join(plans_folder, f"{sample_timestamp}_{step}.json")
            temporary_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode='w', encoding='utf-8', dir=plans_folder, suffix='.tmp', delete=False
                ) as plan_file:
                    temporary_path = plan_file.name
                    json.dump({
                        "timestamp": sample_timestamp,
                        "trainingStep": step,
                        "samples": planned_samples,
                    }, plan_file)
                    plan_file.flush()
                    os.fsync(plan_file.fileno())
                os.replace(temporary_path, plan_path)
            finally:
                if temporary_path is not None and os.path.exists(temporary_path):
                    os.unlink(temporary_path)

        if plan_only:
            return

        # Sampling must not perturb the training RNG stream: generation seeds
        # the GLOBAL torch generators per sample (see
        # stable_diffusion_model.generate_images), so without a fork the
        # post-sampling stream — and with it the resumed trajectory — depends
        # on how many prompts were sampled. fork_rng makes sample/* settings
        # trajectory-neutral (they are excluded from the recipe identity);
        # per-sample seeding inside the fork keeps the samples themselves
        # deterministic.
        fork_devices = [self.device_torch] if self.device_torch.type == 'cuda' else []
        with _force_eager_stance(
            getattr(self, '_previews_force_eager', False)
        ), torch.random.fork_rng(devices=fork_devices):
            try:
                # if we have an ema, set it to validation mode
                if self.ema is not None:
                    self.ema.eval()

                # let adapter know we are sampling
                if self.adapter is not None and isinstance(self.adapter, CustomAdapter):
                    self.adapter.is_sampling = True

                # training maps: capture before the previews render, still inside
                # the force-eager + fork_rng + EMA-eval window so the probes see
                # exactly the weights the previews see. capture is never fatal.
                if getattr(self, 'training_maps', None) is not None:
                    self.training_maps.capture_in_sample(step)

                # send to be generated
                if len(gen_img_config_list) > 0:
                    rendered = False
                    if preview_checkpoint_mode == "sft":
                        # previews render on the preview checkpoint, not the
                        # training model; on failure the preview checkpoint
                        # turns off and this round renders on the training
                        # model below
                        rendered = self._generate_on_preview_checkpoint(
                            gen_img_config_list, sample_config, step
                        )
                    if not rendered:
                        self.sd.generate_images(gen_img_config_list, sampler=sample_config.sampler)

                # preview-checkpoint pass ('both'): the SFT_ twins of the
                # EMA-window items, still inside the ema.eval() window so the
                # frozen clone carries the shadow weights, mirroring the
                # primary samples. Isolated like the raw pass below; a failure
                # here only turns the preview checkpoint off, not all previews.
                if len(sft_gen_img_config_list) > 0:
                    self._generate_on_preview_checkpoint(
                        sft_gen_img_config_list, sample_config, step
                    )

                # raw-weight sample pass: items flagged raw_weights are ROUTED here
                # (not duplicated — the EMA set is the unflagged items only), generated
                # with the raw training weights. Seeds derive from the same loop state
                # as the EMA items; filenames carry the RAW_ prefix. For a same-prompt
                # EMA-vs-raw pair, duplicate the sample row with a pinned seed and
                # flag one copy. Isolated so a failure here cannot kill the run.
                if len(raw_gen_img_config_list) > 0 and self.ema is not None:
                    self.ema.train()  # put the raw training weights back
                    try:
                        self.sd.generate_images(raw_gen_img_config_list, sampler=sample_config.sampler)
                    except Exception as e:
                        if isinstance(e, PreviewStateRestorationError):
                            raise
                        if _is_out_of_memory(e):
                            self._disable_previews_after_oom(step, e)
                        else:
                            print_acc(f"[sample] raw-weight sampling failed, continuing: {e}")
                            traceback.print_exc()
            except Exception as e:
                # A preview that runs out of memory must not end the run.
                # generate_images' own finally has already put the network,
                # adapters, device placement and RNG back; the finally below
                # puts the raw training weights back under the EMA ones.
                if not _is_out_of_memory(e):
                    raise
                self._disable_previews_after_oom(step, e)
            finally:
                if self.adapter is not None and isinstance(self.adapter, CustomAdapter):
                    self.adapter.is_sampling = False

                # without this a failed preview would leave the EMA weights in
                # the trained params, and the next sample would roll training
                # back to the stale raw snapshot
                if self.ema is not None:
                    self.ema.train()
        print_acc("") # add a line break

    def _generate_on_preview_checkpoint(self, image_configs, sample_config, step) -> bool:
        """One generate pass on the holder's preview checkpoint. Returns True
        when it rendered. Any failure (OOM, or a LoRA that does not carry over)
        turns the preview checkpoint off for the rest of the run instead of
        ending training or disabling every preview."""
        try:
            with self.sd.preview_checkpoint_context():
                self.sd.generate_images(image_configs, sampler=sample_config.sampler)
        except Exception as e:
            if isinstance(e, PreviewStateRestorationError):
                raise
            if not _is_out_of_memory(e):
                print_acc(f"[sample] preview-checkpoint sampling failed: {e}")
                traceback.print_exc()
            self.sd.disable_preview_checkpoint(step, e)
            return False
        return True

    def _disable_previews_after_oom(self, step, error):
        self._previews_disabled_by_oom = True
        print_acc(
            f"[sample] preview ran out of GPU memory at step {step}; previews are "
            f"off for the rest of this run and training continues. ({error})"
        )
        flush()

    def update_training_metadata(self):
        o_dict = OrderedDict({
            "training_info": self.get_training_info()
        })
        o_dict['ss_base_model_version'] = self.sd.get_base_model_version()

        # o_dict = add_base_model_info_to_meta(
        #     o_dict,
        #     is_v2=self.model_config.is_v2,
        #     is_xl=self.model_config.is_xl,
        # )
        o_dict['ss_output_name'] = self.job.name

        if self.trigger_word is not None:
            # just so auto1111 will pick it up
            o_dict['ss_tag_frequency'] = {
                f"1_{self.trigger_word}": {
                    f"{self.trigger_word}": 1
                }
            }

        self.add_meta(o_dict)

    def get_completed_update_snapshot(self):
        """Return the lifecycle clocks at the last completed update boundary.

        Resume owns the atomic raw-state bundle. It can use this immutable
        boundary description to match parameters, optimizer, scheduler, EMA,
        RNG, and data-order components without inferring an update from the
        processed-input step.
        """
        return OrderedDict({
            'step': int(getattr(self, '_resume_next_step', None)
                        if getattr(self, '_resume_next_step', None) is not None
                        else getattr(self, 'step_num', 0)),
            'epoch': int(getattr(self, 'epoch_num', 0)),
            'completed_update_id': int(getattr(self, 'completed_update_id', 0)),
        })

    def get_training_info(self):
        info = self.get_completed_update_snapshot()
        tread_seed = read_tread_seed(self.sd)
        if tread_seed is not None:
            info['tread_seed'] = tread_seed
        return info
    @staticmethod
    def _cpu_state(value):
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: BaseSDTrainProcess._cpu_state(item) for key, item in value.items()}
        if isinstance(value, list):
            return [BaseSDTrainProcess._cpu_state(item) for item in value]
        if isinstance(value, tuple):
            return tuple(BaseSDTrainProcess._cpu_state(item) for item in value)
        return copy.deepcopy(value)

    # Fields and whole sections excluded from the resume recipe digest, newest
    # rules first; an empty field tuple drops the whole section (a section left
    # empty by field pops is dropped too). Version 0 is what new saves record;
    # every older version stays accepted at the gate so raw states saved before
    # an exclusion was broadened keep matching until they are re-saved with the
    # current identity.
    #
    # v5: train.loss_reporting only records detached per-image loss/timestep
    #     rows for the UI (no RNG, no math on the loss; report_prompts are the
    #     conditioned prompts passed either way). A `share` block under a
    #     training companion is derived by SDTrainer (lead_share_block) from
    #     the companion section -- already in the digest -- plus the output
    #     path, and is written into self.config AFTER the resume gate runs, so
    #     saved snapshots carried it while the next launch did not (every
    #     companion-helper run was unresumable). Manual share is refused in
    #     that mode, so the section is dropped exactly then
    #     (_drop_companion_derived_share).
    # v4: fields proven trajectory-neutral by the 2026-10-11 whitelist audit
    #     (proofs with file:line cites live in the workspace doc
    #     resume_recipe_whitelist_audit.md). train.gradient_checkpointing is a
    #     recompute-vs-store tradeoff with identical gradients — except that
    #     with model.compile + model.block_compile both on it selects
    #     whole-model vs block torch.compile (_use_block_compile), which is why
    #     _refuse_gradient_checkpointing_flip_under_compile refuses exactly
    #     that flip. unet_lr/text_encoder_lr are dead (the trainer hardwires
    #     train.lr into every param group); weight_jitter is read only by the
    #     slider processes. skip/force_first_sample gate the pre-loop sample()
    #     (fork_rng envelope). show_turbo_outputs/max_loss_debug print only;
    #     validation_config is a fixed-cache eval under fork_rng that logs.
    #     save_format/push_to_hub/hf_* are artifact/upload-only. logging/* is
    #     write-only telemetry. The model LoRA paths activate only inside the
    #     forked sampling block with clone-based weight restore; vae_device/
    #     te_device/model_paths/in_context are read by nothing. The rest are
    #     dead (face_id det threshold) or preview/QC/output-only.
    # v3: sample generation runs under fork_rng (see sample()), so sample/*
    #     cannot move the training trajectory — editing sample prompts mid-run
    #     is a supported continuation.
    # v2: train.steps is a stop condition, not trajectory math — the raw
    #     snapshot sits on a completed-update boundary, so relaunching with a
    #     higher horizon must stay resumable. save_every /
    #     max_step_saves_to_keep are retention-only.
    # v1: original digest — everything except train.resume_mode.
    #
    # Caveat found by the same audit, reg-dataset runs only (this fork runs
    # none): sample_every/sample_start_step and save_every gate reg-batch
    # alternation (is_sample_step/is_save_step in the step loop), so editing
    # them on a run WITH a regularization dataset moves the data stream
    # despite the exclusions below.
    _RESUME_RECIPE_EXCLUSIONS_V4 = {
            "train": (
                "resume_mode", "steps",
                "gradient_checkpointing",
                # partial checkpointing: same gradients, only memory/speed.
                # Deliberately edited on the frozen v4 table too: v4+ raw states
                # carry recipe_config_snapshot and _resume_snapshot_matches_current_recipe
                # re-applies the CURRENT rules to both sides, so legacy version=4
                # resumes (served this table via _RESUME_RECIPE_EXCLUSIONS[2]) are
                # not pinned to the old key set.
                "gradient_checkpointing_skip_blocks",
                "unet_lr", "text_encoder_lr",
                "weight_jitter",
                "skip_first_sample", "force_first_sample",
                "show_turbo_outputs", "max_loss_debug",
                "validation_config",
                # training maps are trajectory-neutral (own generator, fork_rng,
                # no_grad): toggling them or the probe count must not reject a resume
                "training_maps", "training_maps_images",
            ),
            "save": (
                "save_every", "max_step_saves_to_keep",
                "save_format", "push_to_hub", "hf_repo_id", "hf_private",
            ),
            "logging": (),
            "sample": (),
            "first_sample": (),
            "model": (
                "preview_lora_path", "preview_lora_strength",
                "preview_lora_schedule", "inference_lora_path",
                "preview_checkpoint", "preview_checkpoint_path",
                "preview_checkpoint_qtype",
                "vae_device", "te_device", "model_paths", "in_context",
            ),
            "face_id": ("identity_loss_decoded_det_threshold",),
            "depth_consistency": ("preview_every", "preview_max_keep"),
            "normal_id": ("preview_every", "preview_max_keep"),
            "subject_mask": ("save_debug_previews",),
            "embedding": ("save_format",),
            "adapter": ("test_img_path",),
            # only a previews-mode companion accepts it, and that one never trains
            "companion": ("preview_qtype",),
    }
    # v6: per-image adaptive LR fields are dropped only while the watcher is
    #     observational on that side (_drop_observational_adaptive_lr): with
    #     per_image_adaptive_lr off, or stats-only on (stats-only wins), the
    #     watcher only reads detached losses (SDTrainer observe), never writes
    #     a multiplier (train loop / _setup_recaption skip stats-only),
    #     uses_adaptive_lr_step_scale is False, and recaption defaults to
    #     proposals-only (_setup_recaption), so no caption the run reads
    #     changes. Live adaptive LR, and recaption under it, stay in the digest,
    #     as does a stats-only recaption block that applies captions live
    #     (enabled with an explicit proposals_only: false).
    _RESUME_RECIPE_EXCLUSIONS_V5 = {
        **_RESUME_RECIPE_EXCLUSIONS_V4,
        "train": _RESUME_RECIPE_EXCLUSIONS_V4["train"] + ("loss_reporting",),
    }
    _RESUME_RECIPE_EXCLUSIONS = (
        # v6 (plus _drop_observational_adaptive_lr, version 0 only)
        _RESUME_RECIPE_EXCLUSIONS_V5,
        _RESUME_RECIPE_EXCLUSIONS_V5,  # v5 (plus _drop_companion_derived_share, versions 0-1)
        _RESUME_RECIPE_EXCLUSIONS_V4,  # v4
        {  # v3
            # training_maps fields postdate v3 states; exclude so a current
            # config (which materializes the defaults) still matches them
            "train": ("resume_mode", "steps", "training_maps", "training_maps_images"),
            "save": ("save_every", "max_step_saves_to_keep"),
            "sample": (),
            "first_sample": (),
        },
        {  # v2
            "train": ("resume_mode", "steps", "training_maps", "training_maps_images"),
            "save": ("save_every", "max_step_saves_to_keep"),
        },
        {  # v1
            "train": ("resume_mode", "training_maps", "training_maps_images"),
        },
    )

    @staticmethod
    def _drop_companion_derived_share(recipe: dict) -> None:
        """v5: drop `share` when a training companion derives it (see the v5
        note above); a share block on any other run stays in the digest."""
        companion = recipe.get("companion")
        if not isinstance(companion, dict) or "share" not in recipe:
            return
        from toolkit.companion import CompanionConfig

        try:
            trains = CompanionConfig(**companion).trains
        except Exception:
            return
        if trains:
            recipe.pop("share", None)

    _ADAPTIVE_LR_RECIPE_FIELDS = (
        "per_image_adaptive_lr",
        "per_image_adaptive_lr_stats_only",
        "per_image_adaptive_lr_window_steps",
        "per_image_adaptive_lr_warmup_windows",
        "per_image_adaptive_lr_mode",
        "per_image_adaptive_lr_recaption",
    )

    @staticmethod
    def _drop_observational_adaptive_lr(recipe: dict) -> None:
        """v6: drop the adaptive-LR fields when the watcher cannot touch the
        trajectory on this side (see the v6 note above). Each side is
        normalized on its own, so live adaptive LR on either side still
        differs from an observational side and is refused."""
        train = recipe.get("train")
        if not isinstance(train, dict):
            return
        stats_only = bool(train.get("per_image_adaptive_lr_stats_only"))
        if train.get("per_image_adaptive_lr") and not stats_only:
            return
        recaption = train.get("per_image_adaptive_lr_recaption")
        # Conservative: kept even when cached text embeddings would still force
        # proposals at run time.
        applies_live = (
            stats_only and isinstance(recaption, dict)
            and bool(recaption.get("enabled")) and recaption.get("proposals_only", None) is False
        )
        for field in BaseSDTrainProcess._ADAPTIVE_LR_RECIPE_FIELDS:
            if applies_live and field == "per_image_adaptive_lr_recaption":
                continue
            train.pop(field, None)
        if not train:
            recipe.pop("train", None)

    # config section -> its class in toolkit.config_modules
    _DEFAULT_OFF_SECTIONS = {
        "depth_consistency": "DepthConsistencyConfig",
        "normal_id": "NormalIDConfig",
        "body_proportion": "BodyProportionConfig",
        "face_id": "FaceIDConfig",
        "subject_mask": "SubjectMaskConfig",
        "body_shape": "BodyShapeConfig",
        "vae_anchor": "VAEAnchorConfig",
    }
    _DEFAULT_OFF_TRAIN_SECTIONS = {
        "weight_noise": "WeightNoiseConfig",
        "gradient_noise": "GradientNoiseConfig",
    }

    @staticmethod
    def _drop_default_off_sections(recipe: dict) -> None:
        """Drop loss/noising sections that parse to the same config as leaving
        them out. The UI form strips these on save (pruneUntouchedLossBlocks)
        while a raw-YAML save keeps them, so re-saving a job in the form would
        otherwise block its resume. A missing section trains like its defaults:
        all are off, and a dataset-level loss weight builds the default config.
        A section with any other value, or a key its class does not know, stays.

        Applied to version 0 only, without a new exclusion version: every state
        with a v4+ digest also carries recipe_config_snapshot, and the gate
        re-applies these rules to both sides of that."""
        from toolkit import config_modules

        def _drop(container, sections):
            for key, class_name in sections.items():
                if key not in container:
                    continue
                section = container[key]
                if section is not None:
                    config_class = getattr(config_modules, class_name)
                    defaults = vars(config_class())
                    if not isinstance(section, dict) or set(section) - set(defaults):
                        continue
                    try:
                        if vars(config_class(**section)) != defaults:
                            continue
                    except (TypeError, ValueError):
                        continue
                container.pop(key)

        _drop(recipe, BaseSDTrainProcess._DEFAULT_OFF_SECTIONS)
        train = recipe.get("train")
        if isinstance(train, dict):
            _drop(train, BaseSDTrainProcess._DEFAULT_OFF_TRAIN_SECTIONS)
            if not train:
                recipe.pop("train")

    @staticmethod
    def _apply_resume_recipe_exclusions(recipe, *, version: int = 0):
        excluded = BaseSDTrainProcess._RESUME_RECIPE_EXCLUSIONS[version]
        recipe = copy.deepcopy(recipe)
        if isinstance(recipe, dict) and version <= 1:
            BaseSDTrainProcess._drop_companion_derived_share(recipe)
        if isinstance(recipe, dict) and version == 0:
            BaseSDTrainProcess._drop_observational_adaptive_lr(recipe)
        if isinstance(recipe, dict):
            for section, fields in excluded.items():
                if not fields:
                    recipe.pop(section, None)
                    continue
                part = recipe.get(section)
                if isinstance(part, dict):
                    for field in fields:
                        part.pop(field, None)
                    if not part:
                        recipe.pop(section, None)
        if isinstance(recipe, dict) and version == 0:
            BaseSDTrainProcess._drop_default_off_sections(recipe)
        return recipe

    def _resume_recipe_dict(self, *, version: int = 0):
        """The exact dict the recipe digest is computed over. The raw state
        stores the FULL pre-exclusion config instead (recipe_config_snapshot,
        see _capture_training_state) so future exclusion changes and the
        gradient_checkpointing compile guard can re-read fields the current
        rules pop; both snapshot consumers apply the current exclusions before
        comparing, which is a no-op on already-excluded legacy snapshots."""
        return self._apply_resume_recipe_exclusions(self.config, version=version)

    def _resume_recipe_identity(self, *, version: int = 0) -> str:
        encoded = json.dumps(
            self._resume_recipe_dict(version=version),
            sort_keys=True, default=str, separators=(",", ":"),
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _deterministic_resume_supported(self) -> tuple[bool, list[str]]:
        reasons = []
        if getattr(self.accelerator, "num_processes", 1) != 1:
            reasons.append("distributed/multi-process execution")
        if self.device_torch.type != "cpu":
            reasons.append("only CPU replay has been exercised")
        if self.model_config.compile or self.model_config.block_compile:
            reasons.append("compile or block_compile is enabled")
        if self.train_config.gradient_accumulation != 1:
            reasons.append("gradient_accumulation is not 1")
        if self.train_config.gradient_accumulation_steps != 1:
            reasons.append("gradient_accumulation_steps is not 1")
        for index, dataset in enumerate(self.dataset_configs):
            if int(dataset.num_workers) != 0:
                reasons.append(f"dataset[{index}] uses num_workers={dataset.num_workers}")
            if dataset.buckets:
                reasons.append(f"dataset[{index}] uses buckets")
        return not reasons, reasons

    def _resume_parameter_identity(self):
        names = {}
        components = [
            ("network", getattr(self, "network", None)),
            ("embedding", getattr(self, "embedding", None)),
            ("adapter", getattr(self, "adapter", None)),
            ("decorator", getattr(self, "decorator", None)),
            ("snr_gos", getattr(self, "snr_gos", None)),
        ]
        for name in ("unet", "text_encoder", "refiner_unet"):
            component = getattr(self.sd, name, None)
            if isinstance(component, list):
                components.extend((f"{name}.{index}", item) for index, item in enumerate(component))
            else:
                components.append((name, component))
        for prefix, component in components:
            if component is None or not hasattr(component, "named_parameters"):
                continue
            for name, parameter in unwrap_model(component).named_parameters():
                names.setdefault(id(parameter), f"{prefix}.{name.replace('_orig_mod.', '')}")
        return [
            [
                {"name": names.get(id(parameter)), "shape": tuple(parameter.shape), "dtype": str(parameter.dtype)}
                for parameter in group.get("params", ())
            ]
            for group in self.optimizer.param_groups
        ]

    @staticmethod
    def _refuse_weights_only_over_existing_trajectory(process):
        if getattr(process, "resume_mode", None) != "weights_only":
            return
        if getattr(process, "_weights_only_owns_raw_state", False):
            return
        if not os.path.exists(process._resume_state_path):
            return
        raise ValueError(
            f"{process._resume_state_path} already contains a raw training trajectory. "
            "weights_only starts a new run and would replace that file on save. "
            "Select the pretrained or inference weights in a new output folder so the previous trajectory remains recoverable."
        )

    @staticmethod
    def _resume_component_type(component, *, optimizer=False):
        component = unwrap_runtime_optimizer(component) if optimizer else getattr(component, "scheduler", component)
        return f"{type(component).__module__}.{type(component).__qualname__}"

    def _load_resume_state_if_present(self):
        BaseSDTrainProcess._refuse_weights_only_over_existing_trajectory(self)
        if self.resume_mode == "weights_only" or not os.path.exists(self._resume_state_path):
            return
        try:
            state = torch.load(self._resume_state_path, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(self._resume_state_path, map_location="cpu")
        except Exception as exc:
            raise ValueError(
                f"Cannot load raw training state {self._resume_state_path}: {exc}. "
                "Use resume_mode: weights_only only for an explicit warm start."
            ) from exc
        if not isinstance(state, dict) or state.get("kind") != "ai_toolkit.raw_training_state":
            raise ValueError(
                f"{self._resume_state_path} is not a complete raw training checkpoint. "
                "Use resume_mode: weights_only for an explicit inference/legacy warm start."
            )
        required = {"schema", "recipe_identity", "determinism", "snapshot", "params", "optimizer", "scheduler", "ema", "rng", "data"}
        missing = sorted(required - set(state))
        if missing:
            raise ValueError(
                f"{self._resume_state_path} is incomplete (missing {', '.join(missing)}). "
                "Use resume_mode: weights_only only when an explicit warm start is intended."
            )
        if type(state.get("schema")) is not int or state["schema"] != 1:
            raise ValueError(
                f"Unsupported raw training state schema {state.get('schema')!r}; "
                "use resume_mode: weights_only for a deliberate reset."
            )
        if state.get("optimizer") is None or state.get("scheduler") is None:
            raise ValueError(
                f"{self._resume_state_path} has no optimizer/scheduler trajectory state. "
                "Use resume_mode: weights_only for an explicit warm start."
            )
        try:
            if not isinstance(state["recipe_identity"], str) or not state["recipe_identity"]:
                raise ValueError("invalid recipe identity")
            determinism = state["determinism"]
            if not isinstance(determinism, dict) or type(determinism.get("supported")) is not bool:
                raise ValueError("invalid saved replay scope")
            if not isinstance(determinism.get("reasons"), list) or not all(
                isinstance(reason, str) for reason in determinism["reasons"]
            ):
                raise ValueError("invalid saved replay-scope reasons")
            num_processes = state.get("num_processes", 1)
            if type(num_processes) is not int or num_processes < 1:
                raise ValueError("invalid checkpoint process count")
            snapshot = state["snapshot"]
            for key in ("step", "epoch", "completed_update_id"):
                if type(snapshot[key]) is not int or snapshot[key] < 0:
                    raise ValueError(f"invalid snapshot {key}")
            if snapshot["completed_update_id"] > snapshot["step"]:
                raise ValueError("completed updates exceed consumed input steps")
            if not isinstance(state["params"], list) or not all(torch.is_tensor(item) for item in state["params"]):
                raise ValueError("invalid raw parameter tensors")
            optimizer = state["optimizer"]
            if not isinstance(optimizer, dict) or not isinstance(optimizer.get("state"), dict):
                raise ValueError("invalid optimizer state")
            groups = optimizer.get("param_groups")
            if not isinstance(groups, list) or not all(isinstance(group, dict) and isinstance(group.get("params"), list) for group in groups):
                raise ValueError("invalid optimizer parameter groups")
            param_ids = [item for group in groups for item in group["params"]]
            if not all(type(item) is int and item >= 0 for item in param_ids):
                raise ValueError("invalid optimizer parameter identities")
            if len(param_ids) != len(state["params"]) or len(set(param_ids)) != len(param_ids):
                raise ValueError("optimizer/raw parameter layout differs")
            if set(optimizer["state"]) - set(param_ids):
                raise ValueError("optimizer state references unknown parameters")
            if not all(isinstance(value, dict) for value in optimizer["state"].values()):
                raise ValueError("invalid optimizer parameter state")
            if not isinstance(state["scheduler"], dict) or not isinstance(state["data"], dict):
                raise ValueError("invalid scheduler/data state")
            if set(state["data"]) != {"train", "reg"}:
                raise ValueError("invalid train/regularization data state")
            rng = state["rng"]
            random.Random().setstate(rng["python"])
            np.random.RandomState().set_state(rng["numpy"])
            torch.Generator(device="cpu").set_state(rng["torch"])
            if rng.get("cuda") is not None and not all(torch.is_tensor(item) for item in rng["cuda"]):
                raise ValueError("invalid CUDA RNG state")
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(
                f"Raw checkpoint state is invalid: {exc}. Use resume_mode: weights_only for an explicit reset."
            ) from exc
        self._resume_state = state
        if state.get("tread_seed") is not None:
            self._resume_tread_seed = int(state["tread_seed"])

    def _validate_resume_runtime_support(self):
        self._resume_exact = False
        if self.resume_mode == "weights_only":
            return
        supported, reasons = self._deterministic_resume_supported()
        if self.resume_mode == "exact" and not supported:
            raise ValueError(
                "train.resume_mode=exact requires a single-process CPU run with "
                "num_workers=0, no buckets, accumulation=1, and compile disabled; "
                + "; ".join(reasons) + ". Use resume_mode: continue for non-deterministic continuation."
            )
        if self._resume_state is None:
            if self.resume_mode in {"auto", "continue"} and getattr(self.accelerator, "num_processes", 1) != 1:
                raise ValueError(
                    "Raw training continuation requires single-process execution. "
                    "A distributed auto or continue run cannot restart its own raw trajectory."
                )
            self._resume_exact = supported and self.resume_mode != "continue"
            return
        saved_distributed = (
            self._resume_state.get("num_processes", 1) != 1
            or "distributed/multi-process execution" in self._resume_state["determinism"].get("reasons", ())
        )
        if getattr(self.accelerator, "num_processes", 1) != 1 or saved_distributed:
            raise ValueError(
                "Raw training continuation does not support distributed/multi-process execution. "
                "Use resume_mode: weights_only in a new output folder for an explicit reset."
            )
        saved_supported = self._resume_state.get("determinism", {}).get("supported", False)
        if self.resume_mode == "exact" and not saved_supported:
            raise ValueError(
                "Raw checkpoint exact replay is unsupported for the saved run. "
                "Use resume_mode: continue for non-deterministic continuation."
            )
        # accept the digest from every identity version: states already on
        # disk were saved under older exclusion rules and stay resumable
        # until they are re-saved with the current identity.
        saved_identity = self._resume_state.get("recipe_identity")
        if saved_identity not in {
            self._resume_recipe_identity(version=version)
            for version in range(len(BaseSDTrainProcess._RESUME_RECIPE_EXCLUSIONS))
        } and not self._resume_snapshot_matches_current_recipe():
            raise ValueError(self._resume_identity_mismatch_message())
        BaseSDTrainProcess._refuse_gradient_checkpointing_flip_under_compile(self)
        if getattr(self.train_config, "merge_network_on_save", False):
            raise ValueError(
                "Raw continuation cannot reconstruct a base model mutated by merge_network_on_save. "
                "Use resume_mode: weights_only in a new output folder for an explicit warm start."
            )
        self._resume_exact = supported and saved_supported and self.resume_mode != "continue"

    @staticmethod
    def _drop_leaked_network_targets(snapshot: dict, current: dict) -> dict:
        """Raw states saved before the network_kwargs copy fix (model.target_lora_modules written into the config's
        own network.network_kwargs at network build) carry a target_lin_modules the config never had. Drop it from
        the snapshot when the current config doesn't set one, so those states still resume. Models with
        target_lora_modules overwrite the key at build anyway; for others a real change of targets is still refused
        by the optimizer/network state check."""
        snap_kwargs = ((snapshot or {}).get("network") or {}).get("network_kwargs")
        if not isinstance(snap_kwargs, dict) or "target_lin_modules" not in snap_kwargs:
            return snapshot
        cur_kwargs = ((current or {}).get("network") or {}).get("network_kwargs") or {}
        if "target_lin_modules" in cur_kwargs:
            return snapshot
        snapshot = copy.deepcopy(snapshot)
        kwargs = snapshot["network"]["network_kwargs"]
        kwargs.pop("target_lin_modules", None)
        if not kwargs and "network_kwargs" not in ((current or {}).get("network") or {}):
            snapshot["network"].pop("network_kwargs", None)
        return snapshot

    def _resume_snapshot_matches_current_recipe(self) -> bool:
        """States saved since the snapshot was introduced carry
        recipe_config_snapshot — the full pre-exclusion config since v4 (the
        digest dict before that). Re-applying the CURRENT exclusions to both
        sides keeps such states resumable even if the exclusion rules change
        again."""
        snapshot = (self._resume_state or {}).get("recipe_config_snapshot")
        if not isinstance(snapshot, dict):
            return False

        def _normalized(recipe):
            return json.dumps(
                self._apply_resume_recipe_exclusions(recipe),
                sort_keys=True, default=str, separators=(",", ":"),
            )

        snapshot = self._drop_leaked_network_targets(snapshot, self.config)
        return _normalized(snapshot) == _normalized(self.config)

    @staticmethod
    def _refuse_gradient_checkpointing_flip_under_compile(process):
        # v4 removed train.gradient_checkpointing from the digest because the
        # flag is a recompute-vs-store tradeoff with identical gradients; the
        # one unsafe interaction is that with model.compile AND
        # model.block_compile both enabled it selects whole-model vs block
        # torch.compile (_use_block_compile), i.e. compiled numerics. The
        # snapshot is the full pre-exclusion config, so both sides stay
        # readable even for states saved under v4 rules.
        snapshot = (getattr(process, "_resume_state", None) or {}).get("recipe_config_snapshot")
        if not isinstance(snapshot, dict):
            return
        saved_model = snapshot.get("model")
        if not (
            isinstance(saved_model, dict)
            and saved_model.get("compile")
            and saved_model.get("block_compile")
        ):
            return
        saved_train = snapshot.get("train")
        if not isinstance(saved_train, dict):
            saved_train = {}
        current_train = (getattr(process, "config", None) or {}).get("train")
        if not isinstance(current_train, dict):
            current_train = {}
        if saved_train.get("gradient_checkpointing", True) == current_train.get(
            "gradient_checkpointing", True
        ):
            return
        raise ValueError(
            "train.gradient_checkpointing differs from the saved run while "
            "model.compile and model.block_compile are both enabled: the flag "
            "selects whole-model vs block torch.compile, so flipping it changes "
            "compiled numerics. Restore the original gradient_checkpointing "
            "value to continue this trajectory."
        )

    def _resume_identity_mismatch_message(self) -> str:
        snapshot = (self._resume_state or {}).get("recipe_config_snapshot")
        detail = ""
        if isinstance(snapshot, dict):
            snap = self._apply_resume_recipe_exclusions(
                self._drop_leaked_network_targets(snapshot, self.config)
            )
            current = self._resume_recipe_dict()
            differing = sorted(
                key for key in set(snap) | set(current)
                if json.dumps(snap.get(key), sort_keys=True, default=str)
                != json.dumps(current.get(key), sort_keys=True, default=str)
            )
            if differing:
                detail = f" Differing top-level config sections: {', '.join(differing)}."
        return (
            "Raw checkpoint recipe/config identity differs from the current run."
            + detail
            + " Restore the original training recipe to continue this trajectory,"
            " or start resume_mode: weights_only in a NEW output folder for a"
            " deliberate fresh start (the optimizer/scheduler trajectory in this"
            " folder is then abandoned — weights_only over an existing raw state"
            " is refused). Sample prompts and sample settings are exempt and can"
            " be edited freely between resumes."
        )

    def _restore_resume_optimizer_state(self):
        state = self._resume_state
        if state is None:
            return
        params = [
            parameter
            for group in self.optimizer.param_groups
            for parameter in group.get("params", ())
        ]
        saved_params = state["params"]
        if len(params) != len(saved_params):
            raise ValueError(
                "Raw checkpoint parameter count differs from the current optimizer; "
                "use resume_mode: weights_only for a deliberate warm start."
            )
        saved_identity = state.get("parameter_identity")
        if saved_identity is not None and saved_identity != self._resume_parameter_identity():
            raise ValueError("Raw checkpoint parameter identity differs from the current model.")
        saved_type = state.get("optimizer_type")
        if saved_type is not None and saved_type != self._resume_component_type(self.optimizer, optimizer=True):
            raise ValueError("Raw checkpoint optimizer type differs from the current recipe.")
        saved_groups = state["optimizer"]["param_groups"]
        if len(saved_groups) != len(self.optimizer.param_groups) or any(
            len(saved["params"]) != len(current["params"])
            for saved, current in zip(saved_groups, self.optimizer.param_groups)
        ):
            raise ValueError("Raw checkpoint optimizer parameter groups differ from the current recipe.")
        saved_ids = [item for group in saved_groups for item in group["params"]]
        for index, (parameter, saved, saved_id) in enumerate(zip(params, saved_params, saved_ids)):
            if tuple(parameter.shape) != tuple(saved.shape) or parameter.dtype != saved.dtype:
                raise ValueError(
                    f"Raw checkpoint parameter {index} shape/dtype differs from the current model; "
                    "use resume_mode: weights_only for a deliberate warm start."
                )
            for key, value in state["optimizer"]["state"].get(saved_id, {}).items():
                if key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer") and torch.is_tensor(value):
                    if value.shape != parameter.shape:
                        raise ValueError(f"Raw checkpoint optimizer parameter {index} state {key} shape differs.")
        with torch.no_grad():
            for parameter, saved in zip(params, saved_params):
                parameter.copy_(saved.to(device=parameter.device))
        try:
            self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        except Exception as exc:
            raise ValueError(
                f"Raw checkpoint optimizer state does not match this recipe: {exc}. "
                "Use resume_mode: weights_only for a deliberate reset."
            ) from exc
        snapshot = state["snapshot"]
        self.step_num = int(snapshot["step"])
        self.start_step = self.step_num
        self.epoch_num = int(snapshot["epoch"])
        self.completed_update_id = int(snapshot["completed_update_id"])
        self._resume_next_step = None
        self.grad_accumulation_step = 1
        self._pending_resume_ema_state = state["ema"]
        self._pending_resume_scheduler_state = state["scheduler"]
        self._resume_state_restored = True

    def _restore_resume_scheduler_state(self):
        if self._resume_state is None:
            return
        saved_type = self._resume_state.get("scheduler_type")
        if saved_type is not None and saved_type != self._resume_component_type(self.lr_scheduler):
            raise ValueError("Raw checkpoint scheduler type differs from the current recipe.")
        try:
            if set(self._pending_resume_scheduler_state) != set(self.lr_scheduler.state_dict()):
                raise ValueError("scheduler state layout differs")
            self.lr_scheduler.load_state_dict(copy.deepcopy(self._pending_resume_scheduler_state))
        except Exception as exc:
            raise ValueError(
                f"Raw checkpoint scheduler state does not match this recipe: {exc}. "
                "Use resume_mode: weights_only for a deliberate reset."
            ) from exc

    @staticmethod
    def _saved_pass_complete(train_loader_state) -> bool:
        """True when the saved train loader had handed out every index of its pass. epoch_num only advances when
        the next fetch finds the pass empty (StopIteration), but a resumed loader starts a fresh pass with no such
        fetch, so the counter would stay one epoch behind for the rest of the run."""
        if not isinstance(train_loader_state, dict):
            return False
        sampler = train_loader_state.get("sampler")
        if not isinstance(sampler, dict) or sampler.get("indices") is None:
            return False
        return int(sampler.get("cursor", 0)) >= len(sampler["indices"]) > 0

    def _restore_resume_loader_state(self):
        if self._resume_state is None:
            return
        loader_state = self._resume_state["data"]
        if not isinstance(loader_state, dict):
            raise ValueError(
                "Raw checkpoint has no data-order state. "
                "Use resume_mode: weights_only for an explicit reset."
            )
        try:
            saved_train = loader_state.get("train")
            saved_reg = loader_state.get("reg")
            if (self.data_loader is None) != (saved_train is None):
                raise ValueError("checkpoint train-loader presence differs from the current run")
            if (self.data_loader_reg is None) != (saved_reg is None):
                raise ValueError("checkpoint regularization-loader presence differs from the current run")
            for loader, saved in ((self.data_loader, saved_train), (self.data_loader_reg, saved_reg)):
                if loader is None:
                    continue
                if self._resume_exact:
                    load_dataloader_state(loader, saved)
                    continue
                current = get_dataloader_state(loader)
                if not isinstance(saved, dict) or saved.get("schema") != current["schema"]:
                    raise ValueError("unsupported checkpoint dataloader state schema")
                if saved.get("num_workers") != current["num_workers"]:
                    raise ValueError("checkpoint dataloader worker count differs")
                saved_datasets = saved.get("datasets")
                if not isinstance(saved_datasets, list) or len(saved_datasets) != len(current["datasets"]):
                    raise ValueError("checkpoint dataset count differs")
                for previous, present in zip(saved_datasets, current["datasets"]):
                    if sorted(previous.get("file_ids", ())) != sorted(present["file_ids"]):
                        raise ValueError("checkpoint dataset membership differs")
        except Exception as exc:
            raise ValueError(
                f"Raw checkpoint data order does not match this recipe: {exc}. "
                "Use the original dataset/config or resume_mode: weights_only."
            ) from exc
        if self._saved_pass_complete(loader_state.get("train")):
            self.epoch_num += 1
            print_acc(
                f"[resume] the saved run had finished epoch {self.epoch_num}; continuing at epoch {self.epoch_num + 1}"
            )
        rng = self._resume_state["rng"]
        random.setstate(rng["python"])
        torch.random.set_rng_state(rng["torch"].cpu())
        np.random.set_state(rng["numpy"])
        if torch.cuda.is_available() and rng.get("cuda") is not None:
            torch.cuda.set_rng_state_all([item.cpu() for item in rng["cuda"]])
        if not self._resume_exact:
            print_acc(
                "Continuing raw training state without deterministic data replay: loader traversal, "
                "prefetch cursor, worker RNG, and augmentation ordering restart."
            )
        if self.loss_watch is not None and self._resume_state.get("loss_watch") is not None:
            self.loss_watch.load_state_dict(copy.deepcopy(self._resume_state["loss_watch"]))
            # The reset cursor and watcher history describe the same checkpoint.
            # Using the current sidecar cursor here would lose caption changes
            # that happened after this checkpoint was saved.
            if "recaption_reset_seq" in self._resume_state:
                self._recaption_peer_seq = int(self._resume_state["recaption_reset_seq"])
            else:
                # Legacy checkpoints cannot distinguish resets already reflected
                # in the saved history from later caption edits. Preserve that
                # history rather than replaying the entire reset log.
                from toolkit.recaption import STATE_FILENAME
                self._recaption_peer_seq = 0
                try:
                    with open(os.path.join(self.save_root, STATE_FILENAME), "r", encoding="utf-8") as f:
                        self._recaption_peer_seq = int(json.load(f).get("reset_seq", 0))
                except (OSError, ValueError, TypeError):
                    pass
                if self._recaption_peer_seq:
                    print_acc(
                        "[recaption] legacy checkpoint has no reset cursor; preserving restored watcher "
                        "history at the current reset sequence. Post-checkpoint caption changes cannot "
                        "be distinguished from older resets."
                    )
        if self.category_stop is not None and self._resume_state.get("category_stop") is not None:
            category_state = self._resume_state["category_stop"]
            self.category_stop._announced = set(category_state.get("announced", ()))
            self.category_stop.skipped = int(category_state.get("skipped", 0))

    def _capture_training_state(self, snapshot=None):
        # Base.save is also used by extraction/export processes.  Those paths
        # have no optimizer/scheduler trajectory and must not emit a file that
        # looks like an exact-resume checkpoint.
        if self.optimizer is None or self.lr_scheduler is None:
            return None
        if self._optimizer_window_active or not getattr(self, "_last_optimizer_update_success", True):
            return None
        params = [
            parameter
            for group in self.optimizer.param_groups
            for parameter in group.get("params", ())
        ] if self.optimizer is not None else []
        ema_state = self.ema.state_dict() if self.ema is not None else None
        category_state = None
        if self.category_stop is not None:
            category_state = {
                "announced": sorted(self.category_stop._announced),
                "skipped": int(self.category_stop.skipped),
            }
        train_data = get_dataloader_state(self.data_loader) if self.data_loader is not None else None
        reg_data = get_dataloader_state(self.data_loader_reg) if self.data_loader_reg is not None else None
        supported, reasons = self._deterministic_resume_supported()
        return {
            "kind": "ai_toolkit.raw_training_state",
            "schema": 1,
            "recipe_identity": self._resume_recipe_identity(),
            # the full pre-exclusion config, not the digest dict: future
            # exclusion rules and the gradient_checkpointing compile guard
            # must be able to read fields the current rules pop
            "recipe_config_snapshot": copy.deepcopy(self.config),
            "determinism": {"supported": supported, "reasons": reasons},
            "num_processes": int(getattr(self.accelerator, "num_processes", 1)),
            "snapshot": dict(snapshot or self.get_completed_update_snapshot()),
            "params": [parameter.detach().cpu().clone() for parameter in params],
            "parameter_identity": self._resume_parameter_identity(),
            "optimizer_type": self._resume_component_type(self.optimizer, optimizer=True),
            "scheduler_type": self._resume_component_type(self.lr_scheduler),
            "tread_seed": read_tread_seed(self.sd),
            "optimizer": self._cpu_state(self.optimizer.state_dict()) if self.optimizer is not None else None,
            "scheduler": self._cpu_state(self.lr_scheduler.state_dict()) if self.lr_scheduler is not None else None,
            "ema": self._cpu_state(ema_state),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.random.get_rng_state().cpu().clone(),
                "cuda": [item.cpu().clone() for item in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available() else None,
            },
            "data": {"train": train_data, "reg": reg_data},
            "loss_watch": self._cpu_state(self.loss_watch.state_dict()) if self.loss_watch is not None else None,
            "recaption_reset_seq": (
                int(self.recaption.reset_seq) if getattr(self, "recaption", None) is not None
                else int(getattr(self, "_recaption_peer_seq", 0))
            ),
            "category_stop": category_state,
        }

    def _atomic_save_training_state(self, state):
        BaseSDTrainProcess._refuse_weights_only_over_existing_trajectory(self)
        os.makedirs(self.save_root, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(prefix=".training_state_", suffix=".pt", dir=self.save_root)
        os.close(fd)
        try:
            torch.save(state, temp_path)
            os.replace(temp_path, self._resume_state_path)
            if getattr(self, "resume_mode", None) == "weights_only":
                self._weights_only_owns_raw_state = True
        except Exception:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise

    def clean_up_saves(self):
        if not self.accelerator.is_main_process:
            return
        # remove old saves
        # get latest saved step
        latest_item = None
        if os.path.exists(self.save_root):
            # pattern is {job_name}_{zero_filled_step} for both files and directories
            pattern = f"{self.job.name}_*"
            items = glob.glob(os.path.join(self.save_root, pattern))

            # A file WITHOUT a 9-digit step suffix is a completion marker
            # (e.g. {name}_ema.safetensors, {trigger}_ema.safetensors, the
            # diffusers {name}_ema folder), never a step save. Before the
            # _ema tag the markers did not match the {name}_* pattern at all;
            # now they do, so they must be excluded here or they burn a
            # keep slot and can get pruned by a later step save.
            def is_step_save(path: str) -> bool:
                stem = os.path.splitext(os.path.basename(path))[0]
                # step suffix is _{step:0>9} — always at least 9 digits
                return re.search(r'_\d{9,}$', stem) is not None

            # Separate files and directories
            safetensors_files = [f for f in items if f.endswith('.safetensors') and is_step_save(f)]
            pt_files = [f for f in items if f.endswith('.pt') and is_step_save(f)]
            directories = [d for d in items if os.path.isdir(d) and not d.endswith('.safetensors') and is_step_save(d)]
            embed_files = []
            # do embedding files
            if self.embed_config is not None:
                embed_pattern = f"{self.embed_config.trigger}_*"
                embed_items = glob.glob(os.path.join(self.save_root, embed_pattern))
                # will end in safetensors or pt
                embed_files = [f for f in embed_items if (f.endswith('.safetensors') or f.endswith('.pt')) and is_step_save(f)]

            # check for critic files
            critic_pattern = f"CRITIC_{self.job.name}_*"
            critic_items = glob.glob(os.path.join(self.save_root, critic_pattern))

            # EMA dual-save twins (RAW_<name>_...). They never match the
            # {job.name}_* pattern above, so they are not counted toward
            # max_step_saves_to_keep — they are removed with their sibling below
            raw_items = glob.glob(os.path.join(self.save_root, "RAW_*"))

            # Sort the lists by creation time if they are not empty
            if safetensors_files:
                safetensors_files.sort(key=os.path.getctime)
            if pt_files:
                pt_files.sort(key=os.path.getctime)
            if directories:
                directories.sort(key=os.path.getctime)
            if embed_files:
                embed_files.sort(key=os.path.getctime)
            if critic_items:
                critic_items.sort(key=os.path.getctime)

            # Combine and sort the lists
            combined_items = safetensors_files + directories + pt_files
            combined_items.sort(key=os.path.getctime)
            
            num_saves_to_keep = self.save_config.max_step_saves_to_keep
            
            if hasattr(self.sd, 'max_step_saves_to_keep_multiplier'):
                num_saves_to_keep *= self.sd.max_step_saves_to_keep_multiplier

            # Use slicing with a check to avoid 'NoneType' error
            safetensors_to_remove = safetensors_files[
                                    :-num_saves_to_keep] if safetensors_files else []
            pt_files_to_remove = pt_files[:-num_saves_to_keep] if pt_files else []
            directories_to_remove = directories[:-num_saves_to_keep] if directories else []
            embeddings_to_remove = embed_files[:-num_saves_to_keep] if embed_files else []
            critic_to_remove = critic_items[:-num_saves_to_keep] if critic_items else []

            items_to_remove = safetensors_to_remove + pt_files_to_remove + directories_to_remove + embeddings_to_remove + critic_to_remove

            # remove all but the latest max_step_saves_to_keep
            # items_to_remove = combined_items[:-num_saves_to_keep]

            # remove duplicates
            items_to_remove = list(dict.fromkeys(items_to_remove))

            # take the RAW_ twin along with its sibling so the pairs stay in
            # sync. EMA siblings carry the _ema tag right before the step
            # suffix and the raw twin drops it (RAW_<name>_<step> pairs with
            # <name>_ema_<step>), so strip the LAST _ema occurrence — the tag
            # is always the last one.
            for item in list(items_to_remove):
                base = os.path.basename(item)
                if '_ema' in base:
                    head, _, tail = base.rpartition('_ema')
                    base = head + tail
                twin = os.path.join(os.path.dirname(item), 'RAW_' + base)
                if twin in raw_items:
                    items_to_remove.append(twin)

            for item in items_to_remove:
                print_acc(f"Removing old save: {item}")
                if os.path.isdir(item):
                    shutil.rmtree(item)
                else:
                    os.remove(item)
                # see if a yaml file with same name exists
                yaml_file = os.path.splitext(item)[0] + ".yaml"
                if os.path.exists(yaml_file):
                    os.remove(yaml_file)
            if combined_items:
                latest_item = combined_items[-1]
        return latest_item

    def post_save_hook(self, save_path):
        # override in subclass
        pass
    
    def done_hook(self):
        pass
    
    def end_step_hook(self):
        pass

    def drop_optimizer_state(self, params):
        # params that start over: the optimizer rebuilds their state on the next step
        if self.optimizer is None:
            return
        for param in params:
            self.optimizer.state.pop(param, None)

    def _save_live_weights(self, step_num: str, save_meta, prefix: str = '') -> str:
        # Serialize whichever weights are currently live in the network /
        # embedding / decorator / adapter (or the full model for fine-tuning and
        # merge-on-save) as <prefix><name><step_num>.safetensors and return the
        # primary checkpoint path. EMA dual-save calls this once with the shadow
        # weights live and once with the raw training weights live; everything
        # that must happen once per save event (optimizer state, prune, hooks)
        # stays in save().
        # EMA-on checkpoints carry an _ema tag before the step suffix (matching
        # the _LoRA/_refiner/_t2i naming convention) so the weight set is
        # visible in the filename. The RAW_ dual-save pass is raw by
        # construction and does not get the tag.
        ema_tag = '_ema' if (prefix == '' and self.ema is not None) else ''
        filename = f'{prefix}{self.job.name}{ema_tag}{step_num}.safetensors'
        file_path = os.path.join(self.save_root, filename)

        if not self.is_fine_tuning and not self.train_config.merge_network_on_save:
            if self.network is not None:
                lora_name = prefix + self.job.name
                if self.named_lora:
                    # add _lora to name
                    lora_name += '_LoRA'

                filename = f'{lora_name}{ema_tag}{step_num}.safetensors'
                file_path = os.path.join(self.save_root, filename)
                prev_multiplier = self.network.multiplier
                self.network.multiplier = 1.0

                # if we are doing embedding training as well, add that
                embedding_dict = self.embedding.state_dict() if self.embedding else None
                self.network.save_weights(
                    file_path,
                    dtype=get_torch_dtype(self.save_config.dtype),
                    metadata=save_meta,
                    extra_state_dict=embedding_dict
                )
                self.network.multiplier = prev_multiplier
                # if we have an embedding as well, pair it with the network

            # even if added to lora, still save the trigger version
            if self.embedding is not None:
                emb_filename = f'{prefix}{self.embed_config.trigger}{ema_tag}{step_num}.safetensors'
                emb_file_path = os.path.join(self.save_root, emb_filename)
                # for combo, above will get it
                # set current step
                self.embedding.step = self.step_num
                # change filename to pt if that is set
                if self.embed_config.save_format == "pt":
                    # replace extension
                    emb_file_path = os.path.splitext(emb_file_path)[0] + ".pt"
                self.embedding.save(emb_file_path)

            if self.decorator is not None:
                dec_filename = f'{prefix}{self.job.name}{ema_tag}{step_num}.safetensors'
                dec_file_path = os.path.join(self.save_root, dec_filename)
                decorator_state_dict = self.decorator.state_dict()
                for key, value in decorator_state_dict.items():
                    if isinstance(value, torch.Tensor):
                        decorator_state_dict[key] = value.clone().to('cpu', dtype=get_torch_dtype(self.save_config.dtype))
                save_file(
                    decorator_state_dict,
                    dec_file_path,
                    metadata=save_meta,
                )

            if self.adapter is not None and self.adapter_config.train:
                adapter_name = prefix + self.job.name
                if self.network_config is not None or self.embedding is not None:
                    # add _lora to name
                    if self.adapter_config.type == 't2i':
                        adapter_name += '_t2i'
                    elif self.adapter_config.type == 'control_net':
                        adapter_name += '_cn'
                    elif self.adapter_config.type == 'clip':
                        adapter_name += '_clip'
                    elif self.adapter_config.type.startswith('ip'):
                        adapter_name += '_ip'
                    else:
                        adapter_name += '_adapter'

                filename = f'{adapter_name}{ema_tag}{step_num}.safetensors'
                file_path = os.path.join(self.save_root, filename)
                # save adapter
                state_dict = self.adapter.state_dict()
                if self.adapter_config.type == 't2i':
                    save_t2i_from_diffusers(
                        state_dict,
                        output_file=file_path,
                        meta=save_meta,
                        dtype=get_torch_dtype(self.save_config.dtype)
                    )
                elif self.adapter_config.type == 'control_net':
                    # save in diffusers format
                    name_or_path = file_path.replace('.safetensors', '')
                    # move it to the new dtype and cpu
                    orig_device = self.adapter.device
                    orig_dtype = self.adapter.dtype
                    self.adapter = self.adapter.to(torch.device('cpu'), dtype=get_torch_dtype(self.save_config.dtype))
                    self.adapter.save_pretrained(
                        name_or_path,
                        dtype=get_torch_dtype(self.save_config.dtype),
                        safe_serialization=True
                    )
                    meta_path = os.path.join(name_or_path, 'aitk_meta.yaml')
                    with open(meta_path, 'w') as f:
                        yaml.dump(self.meta, f)
                    # move it back
                    self.adapter = self.adapter.to(orig_device, dtype=orig_dtype)
                else:
                    direct_save = False
                    if self.adapter_config.train_only_image_encoder:
                        direct_save = True
                    elif isinstance(self.adapter, CustomAdapter):
                        direct_save = self.adapter.do_direct_save
                    save_ip_adapter_from_diffusers(
                        state_dict,
                        output_file=file_path,
                        meta=save_meta,
                        dtype=get_torch_dtype(self.save_config.dtype),
                        direct_save=direct_save
                    )
        else:
            if self.network is not None and self.train_config.merge_network_on_save:
                # merge the network weights into a full model and save that.
                # torchao quantized weights can be force merged here (dequantize -> merge -> re-quantize)
                # even though can_merge_in is False (kept False so sampling never merges). quanto and
                # layer_offloading still cannot merge.
                from toolkit.util.quantize import get_torchao_config
                can_force_quantized_merge = (
                    self.model_config.quantize and not self.model_config.layer_offloading
                    and get_torchao_config(self.model_config.qtype) is not None
                )
                if not self.network.can_merge_in and not can_force_quantized_merge:
                    raise ValueError("Network cannot merge in weights. Cannot save full model.")

                print_acc("Merging network weights into full model for saving...")

                self.network.merge_in(merge_weight=self.train_config.merge_network_on_save_strength)
                # Restart the LoRA on the newly merged base weights.
                restarted = self.network.reset_weights()
                self.drop_optimizer_state(restarted)
                if self.ema is not None:
                    self.ema.reset_parameters(restarted)
                self.network.is_merged_in = False

                print_acc("Done merging network weights. Saving model...")

            if self.save_config.save_format == "diffusers":
                # saving as a folder path
                file_path = file_path.replace('.safetensors', '')
                # convert it back to normal object
                save_meta = parse_metadata_from_safetensors(save_meta)

            if self.sd.refiner_unet and self.train_config.train_refiner:
                # save refiner
                refiner_name = self.job.name + '_refiner'
                filename = f'{refiner_name}{ema_tag}{step_num}.safetensors'
                file_path = os.path.join(self.save_root, filename)
                self.sd.save_refiner(
                    file_path,
                    save_meta,
                    get_torch_dtype(self.save_config.dtype)
                )
            if self.train_config.train_unet or self.train_config.train_text_encoder:
                self.sd.save(
                    file_path,
                    save_meta,
                    get_torch_dtype(self.save_config.dtype)
                )
        return file_path

    def save(self, step=None):
        if not self.accelerator.is_main_process:
            return
        BaseSDTrainProcess._refuse_weights_only_over_existing_trajectory(self)
        flush()
        # Capture raw training state before switching the live modules to EMA
        # export weights.  Inference exports and raw trajectory state are
        # intentionally separate artifacts.
        if self.ema is not None:
            self.ema.train()
        snapshot = self.get_completed_update_snapshot()
        if getattr(self, "_resume_next_step", None) is not None:
            snapshot["step"] = int(self._resume_next_step)
        training_state = self._capture_training_state(snapshot)
        if self.ema is not None:
            # always save params as ema
            self.ema.eval()

        if not os.path.exists(self.save_root):
            os.makedirs(self.save_root, exist_ok=True)

        step_num = ''
        if step is not None:
            self.last_save_step = step
            # zeropad 9 digits
            step_num = f"_{str(step).zfill(9)}"

        self.update_training_metadata()

        save_meta = copy.deepcopy(self.meta)
        # get extra meta
        if self.adapter is not None and isinstance(self.adapter, CustomAdapter):
            additional_save_meta = self.adapter.get_additional_save_metadata()
            if additional_save_meta is not None:
                for key, value in additional_save_meta.items():
                    save_meta[key] = value

        # prepare meta
        save_meta = get_meta_for_safetensors(save_meta, self.job.name)

        file_path = self._save_live_weights(step_num, save_meta)

        # EMA dual-save: the pass above wrote the shadow weights. Write the raw
        # training weights alongside them so one run yields both for A/B. The
        # RAW_ prefix keeps these invisible to get_latest_save_path globs
        # (auto-resume) and to the keep-count in clean_up_saves; twins are
        # pruned together with their sibling. Full-model / merged saves skip
        # the raw pass — doubling a whole unet is not worth it.
        if (
            self.ema is not None
            and self.train_config.ema_config.save_raw_weights
            and not self.is_fine_tuning
            and not self.train_config.merge_network_on_save
        ):
            self.ema.restore()  # raw training weights back into the live modules
            raw_path = self._save_live_weights(step_num, save_meta, prefix='RAW_')
            print_acc(f"Saved raw (non-EMA) checkpoint to {raw_path}")
            # the ema.train() at the end of save() restores again; collected_params
            # is never cleared, so that second restore is an idempotent copy

        # save learnable params as json if we have thim
        if self.snr_gos:
            json_data = {
                'offset_1': self.snr_gos.offset_1.item(),
                'offset_2': self.snr_gos.offset_2.item(),
                'scale': self.snr_gos.scale.item(),
                'gamma': self.snr_gos.gamma.item(),
            }
            path_to_save = file_path = os.path.join(self.save_root, 'learnable_snr.json')
            with open(path_to_save, 'w') as f:
                json.dump(json_data, f, indent=4)

        if self.loss_watch is not None:
            try:
                path_to_save = os.path.join(self.save_root, 'loss_watch_state.json')
                with open(path_to_save, 'w') as f:
                    json.dump(self.loss_watch.state_dict(), f, indent=2)
            except Exception as e:
                print_acc(f"[adaptive-lr] could not save watch state: {e}")

        print_acc(f"Saved checkpoint to {file_path}")

        if training_state is not None:
            try:
                self._atomic_save_training_state(training_state)
                print_acc(f"Saved complete raw training state to {self._resume_state_path}")
            except Exception as exc:
                # A visible inference export without its matching raw state must
                # never be advertised as resumable.
                raise RuntimeError(
                    f"Could not save complete raw training state to {self._resume_state_path}: {exc}"
                ) from exc

        self.clean_up_saves()
        self.post_save_hook(file_path)

        if self.ema is not None:
            self.ema.train()
        flush()

    # Called before the model is loaded
    def hook_before_model_load(self):
        # override in subclass
        pass

    def hook_after_model_load(self):
        # override in subclass
        pass

    def hook_add_extra_train_params(self, params):
        # override in subclass
        return params

    def hook_before_train_loop(self):
        if self.accelerator.is_main_process:
            self.logger.start()
        self.prepare_accelerator()
        self._maybe_start_training_maps()

    def _maybe_start_training_maps(self):
        """Training maps (toolkit/training_maps.py): heatmap probes over a few
        fixed dataset pictures -- where the model is still wrong and where the
        LoRA acts -- captured before training and at every preview round. Off or
        unsupported configs return quietly; any failure is never fatal. The hook
        can fire more than once (trainer chains); only the first starts maps."""
        if getattr(self, '_training_maps_started', False):
            return
        self._training_maps_started = True
        self.training_maps = None
        if not getattr(self.train_config, 'training_maps', False):
            return
        if not self.accelerator.is_main_process:
            return
        try:
            from toolkit.training_maps import TrainingMaps
            maps = TrainingMaps.maybe_create(self)
            if maps is None:
                return
            # an actual loaded trajectory state (NOT a start_step warm start, which
            # sets step_num > 0 on a fresh run): only that keeps the old maps and
            # skips the baseline capture
            resume = getattr(self, '_resume_state', None) is not None
            maps.start(resume=resume)
            if not resume:
                maps.capture_baseline()
            self.training_maps = maps
        except Exception as e:
            self.training_maps = None
            print_acc(
                f"[maps] training maps could not start "
                f"({type(e).__name__}: {str(e)[:200]}); training carries on."
            )

    def sample_step_hook(self, img_num, total_imgs):
        pass
    
    def prepare_accelerator(self):
        # set some config
        self.accelerator.even_batches=False
        
        # # prepare all the models stuff for accelerator (hopefully we dont miss any)
        if self.sd.vae is not None:
            self.sd.vae = self.accelerator.prepare(self.sd.vae)
        if self.sd.unet is not None:
            self.sd.unet = self.accelerator.prepare(self.sd.unet)
            # todo always tdo it?
            self.modules_being_trained.append(self.sd.unet)
        if self.sd.text_encoder is not None and self.train_config.train_text_encoder:
            if isinstance(self.sd.text_encoder, list):
                self.sd.text_encoder = [self.accelerator.prepare(model) for model in self.sd.text_encoder]
                self.modules_being_trained.extend(self.sd.text_encoder)
            else:
                self.sd.text_encoder = self.accelerator.prepare(self.sd.text_encoder)
                self.modules_being_trained.append(self.sd.text_encoder)
        if self.sd.refiner_unet is not None and self.train_config.train_refiner:
            self.sd.refiner_unet = self.accelerator.prepare(self.sd.refiner_unet)
            self.modules_being_trained.append(self.sd.refiner_unet)
        # todo, do we need to do the network or will "unet" get it?
        if self.sd.network is not None:
            self.sd.network = self.accelerator.prepare(self.sd.network)
            self.modules_being_trained.append(self.sd.network)
        if self.adapter is not None and self.adapter_config.train:
            # todo adapters may not be a module. need to check
            self.adapter = self.accelerator.prepare(self.adapter)
            self.modules_being_trained.append(self.adapter)
        
        # prepare other things
        self.optimizer = self.accelerator.prepare(self.optimizer)
        if self.lr_scheduler is not None:
            self.lr_scheduler = self.accelerator.prepare(self.lr_scheduler)
        # self.data_loader = self.accelerator.prepare(self.data_loader)
        # if self.data_loader_reg is not None:
        #     self.data_loader_reg = self.accelerator.prepare(self.data_loader_reg)
            

    # ---- auto-recaption for stuck images (toolkit/recaption.py) ----------------------

    def _adaptive_lr_mode(self) -> str:
        if getattr(self.train_config, 'per_image_adaptive_lr_stats_only', False):
            return 'stats_only'
        return 'lr' if uses_adaptive_lr_step_scale(self.train_config) else 'loss'

    def _log_adaptive_lr_window(self, window_idx, dataloader):
        """Record this window's verdicts for the UI's Loss Report. Main process, UI logger only;
        never raises into training."""
        try:
            if (self.loss_watch is None or not self.accelerator.is_main_process
                    or not isinstance(getattr(self, 'logger', None), UILogger)):
                return
            from toolkit.recaption import caption_target, group_file_items
            watch = self.loss_watch
            if not watch.verdicts:
                return  # still warming up: an empty window would read as "all healthy"
            verdicts = []
            for key, verdict in watch.verdicts.items():
                d = watch.last_details.get(key, {})
                verdicts.append((
                    key, verdict, float(watch.multiplier(key)),
                    d.get("residual"), d.get("rank"),
                    None if "improving" not in d else int(bool(d["improving"])),
                    d.get("windows_seen"), d.get("stuck_windows"),
                ))
            logged = getattr(self, '_ui_caption_targets_logged', None)
            if logged is None:
                logged = self._ui_caption_targets_logged = set()
            captions = []
            pending = [key for key in watch.verdicts if key not in logged]
            if pending:
                items = group_file_items(get_dataloader_datasets(dataloader))
                for key in pending:
                    file_items = items.get(key)
                    if not file_items:
                        continue
                    target = caption_target(file_items[0])
                    captions.append((key, target["kind"], target["path"],
                                     target.get("key"), target.get("field")))
                    logged.add(key)
            self.logger.log_adaptive_lr_window(
                self.step_num, window_idx, self._adaptive_lr_mode(), verdicts,
                watch.last_resolution_avgs, captions,
            )
        except Exception as e:
            print_acc(f"[adaptive-lr] could not record window for the Loss Report ({e})")

    def _replay_caption_resets(self):
        """Forget watcher history for images whose caption changed since the checkpoint this
        run resumed from (recaption, or a caption edited from the Loss Report while the job was
        stopped). Runs whenever a watcher exists; recaption setup also calls it."""
        if self.loss_watch is None:
            return
        from toolkit.recaption import STATE_FILENAME, sync_peer_resets
        before = self._recaption_peer_seq
        self._recaption_peer_seq = sync_peer_resets(
            os.path.join(self.save_root, STATE_FILENAME), self.loss_watch, self._recaption_peer_seq)
        if self._recaption_peer_seq != before:
            print_acc(f"[adaptive-lr] caption changes since the checkpoint: those images are judged from scratch")

    def _setup_recaption(self, dataloader):
        # Before any early return: a caption edited while recaption is off (or blocked) must
        # still clear that image's history. The recaption path's own sync below is then a no-op.
        try:
            self._replay_caption_resets()
        except Exception as e:
            print_acc(f"[adaptive-lr] could not replay caption changes ({e})")
        cfg = getattr(self.train_config, 'per_image_adaptive_lr_recaption', None)
        if cfg is None or not cfg.enabled or self.loss_watch is None:
            return
        if self.train_config.unload_text_encoder and not self.is_caching_text_embeddings:
            print_acc("[recaption] off: unload_text_encoder trains on the trigger/blank prompt only, "
                      "so captions aren't used")
            return
        reason = None
        if self.is_caching_text_embeddings:
            reason = ("text embeddings are cached and the text encoder is unloaded, so a new caption "
                      "can't be encoded mid-run; turn off Cache Text Embeddings to apply captions live")
        elif self.train_config.per_image_adaptive_lr_stats_only:
            if cfg.apply_under_stats_only:
                print_acc("[recaption] stats-only with proposals_only: false: new captions are applied "
                          "live, so this run's training is no longer identical to stats-only")
            else:
                reason = "stats-only mode (set proposals_only: false to apply captions live)"
        from toolkit.recaption import RecaptionManager, STATE_FILENAME, sync_peer_resets
        self._recaption_dataloader = dataloader
        try:
            # Both ranks start from the checkpoint cursor, not the latest
            # sidecar sequence: replay only post-checkpoint caption changes.
            self._recaption_peer_seq = sync_peer_resets(
                os.path.join(self.save_root, STATE_FILENAME), self.loss_watch, self._recaption_peer_seq)
            if (self._resume_state is not None and self._resume_state.get("loss_watch") is not None
                    and not self.train_config.per_image_adaptive_lr_stats_only):
                for ds in get_dataloader_datasets(dataloader):
                    for file_item in retain_mutable_items(getattr(ds, 'file_list', [])):
                        file_item.loss_multiplier = self.loss_watch.multiplier(file_item.path)
            if self.accelerator.is_main_process:
                self.recaption = RecaptionManager(
                    cfg,
                    save_root=self.save_root,
                    total_steps=self.train_config.steps,
                    world_size=self.accelerator.num_processes,
                    proposals_only_reason=reason,
                    log_fn=print_acc,
                    model_arch=getattr(self.model_config, 'arch', None),
                )
                # A sidecar save can lag behind the raw checkpoint. Never reuse
                # reset sequence numbers already included in restored history.
                self.recaption.reset_seq = max(self.recaption.reset_seq, self._recaption_peer_seq)
            else:
                self._recaption_peer = True
        except Exception as e:
            print_acc(f"[recaption] off: setup failed ({e})")
            self.recaption = None

    def _recaption_items(self):
        from toolkit.recaption import group_file_items
        return group_file_items(get_dataloader_datasets(self._recaption_dataloader), mutable=True)

    def _recaption_on_window(self):
        try:
            if self.recaption is not None:
                self.recaption.on_window(self.step_num, self.loss_watch, self._recaption_items())
            elif self._recaption_peer:
                from toolkit.recaption import STATE_FILENAME, sync_peer_resets
                self._recaption_peer_seq = sync_peer_resets(
                    os.path.join(self.save_root, STATE_FILENAME), self.loss_watch, self._recaption_peer_seq)
        except Exception as e:
            print_acc(f"[recaption] window update failed ({e})")

    def _recaption_poll(self):
        if self.recaption is None or not self.recaption.has_results():
            return
        try:
            self.recaption.poll(self.loss_watch, self._recaption_items())
        except Exception as e:
            print_acc(f"[recaption] applying a caption failed ({e})")

    def _recaption_close(self):
        manager = self.recaption
        if manager is None:
            return
        try:
            self._recaption_poll()
            manager.summary(self.loss_watch)
        except Exception as e:
            print_acc(f"[recaption] shutdown failed ({e})")
        finally:
            try:
                manager.close()
            except Exception as e:
                print_acc(f"[recaption] shutdown failed ({e})")
            finally:
                self._recaption_peer_seq = manager.reset_seq
                self.recaption = None

    def _record_adaptive_lr_members(self, batch):
        if not uses_adaptive_lr_step_scale(self.train_config):
            return
        runtime = self.optimizer_runtime
        if runtime is None or runtime.update_phase != "step":
            return
        file_items = getattr(batch, "file_items", None)
        multipliers = getattr(batch, "loss_multiplier_list", None)
        if not file_items or multipliers is None:
            return
        members = self._adaptive_lr_members
        for item, mult in zip(file_items, multipliers):
            path = getattr(item, "path", None)
            if path is None:
                continue
            # Last occurrence wins; unique paths, not per-sample weights.
            members[path] = float(mult)

    def _consume_adaptive_lr_window_scale(self) -> float:
        members = self._adaptive_lr_members
        scale = mean_window_scale(members)
        self._last_lr_window_members = list(members.values())
        self._last_lr_window_scale = scale
        self._adaptive_lr_members = {}
        return scale

    def _batch_adaptive_lr_scale(self, batch) -> float:
        members = {}
        file_items = getattr(batch, "file_items", None) or []
        multipliers = getattr(batch, "loss_multiplier_list", None) or []
        for item, mult in zip(file_items, multipliers):
            path = getattr(item, "path", None)
            if path is None:
                continue
            members[path] = float(mult)
        scale = mean_window_scale(members)
        self._last_lr_window_members = list(members.values())
        self._last_lr_window_scale = scale
        return scale

    def _remember_routing_active_params(self, active) -> None:
        if active is None:
            self._post_step_active_ids = None
            self._post_step_active_resolved = True
            return
        ids = frozenset(id(p) for p in active)
        if not self._post_step_active_resolved:
            self._post_step_active_ids = ids
            self._post_step_active_resolved = True
            return
        if self._post_step_active_ids is None:
            return
        self._post_step_active_ids = self._post_step_active_ids | ids

    def _reset_routing_window(self) -> None:
        self._post_step_active_ids = None
        self._post_step_active_resolved = False
        self._category_window_kinds = set()
        router = getattr(self, "modality_router", None)
        if router is not None:
            router.reset_window()

    def _open_optimizer_runtime_window(self, *, phase: str, batch=None) -> bool:
        runtime = getattr(self, "optimizer_runtime", None)
        if runtime is None or runtime.update_phase != phase:
            return False
        apply_scale = 1.0
        if uses_adaptive_lr_step_scale(self.train_config):
            if phase == "backward":
                apply_scale = self._batch_adaptive_lr_scale(batch)
            else:
                apply_scale = self._consume_adaptive_lr_window_scale()
        settings = getattr(self.sd, "dopsd_settings", None)
        if settings is not None and settings.identity_first:
            teacher = identity_first_teacher_active(
                self.completed_update_id,
                settings.identity_first_steps,
                identity_first=True,
                dopsd_enabled=True,
            )
            apply_scale *= identity_first_step_scale(
                teacher,
                identity_first=True,
                lr_scale=settings.identity_first_lr_scale,
            )
            if (
                not teacher
                and not getattr(self, "_dopsd_phase2_logged", False)
                and settings.identity_first_steps > 0
            ):
                self._dopsd_phase2_logged = True
                print_acc(
                    f"[dopsd] identity-first phase 1 complete after "
                    f"{settings.identity_first_steps} optimizer update(s) — "
                    f"dropping the teacher; photos train at full LR, one forward, "
                    f"no reference cache."
                )
        category_stop = getattr(self, "category_stop", None)
        if category_stop is not None:
            kinds = (
                category_kinds(batch)
                if phase == "backward"
                else self._category_window_kinds
            )
            apply_scale *= category_stop.step_scale(
                kinds, self.completed_update_id
            )
        isolation_scale = isolation_lr_multiplier(self)
        apply_scale *= isolation_scale
        if getattr(self, "_low_noise_schedule", None) is not None:
            # refresh epochs of train.low_noise_share_schedule run at half LR
            apply_scale *= self._low_noise_lr_scale
            self.additional_logs["low_noise_schedule/lr_scale"] = self._low_noise_lr_scale
        if getattr(self, "isolation_config", None) is not None:
            self.additional_logs["isolation/lr_multiplier"] = isolation_scale
            opt = unwrap_runtime_optimizer(self.optimizer)
            for index, group in enumerate(opt.param_groups):
                self.additional_logs[f"isolation/effective_lr_group_{index}"] = float(group["lr"]) * apply_scale
        active = None
        router = getattr(self, "modality_router", None)
        if router is not None:
            if phase == "backward":
                active = router.active_params_for_batch(batch)
            else:
                active = router.consume_window()
        if apply_scale == 1.0 and active is None:
            if router is not None:
                self._remember_routing_active_params(None)
            return False
        runtime.begin_window(self.optimizer, apply_scale, active)
        self._remember_routing_active_params(active)
        return True


    def _record_adaptive_lr_log_metrics(self):
        if not uses_adaptive_lr_step_scale(self.train_config):
            return
        opt = unwrap_runtime_optimizer(self.optimizer) if self.optimizer is not None else None
        scheduled = 0.0
        if opt is not None and getattr(opt, "param_groups", None):
            lr = opt.param_groups[0].get("lr", 0.0)
            try:
                scheduled = float(lr.item() if torch.is_tensor(lr) else lr)
            except Exception:
                scheduled = 0.0
        scale = float(self._last_lr_window_scale if self._last_lr_window_scale is not None else 1.0)
        members = self._last_lr_window_members or []
        self._last_lr_scheduled = scheduled
        self._last_lr_window_scale = scale
        self._last_lr_effective = scheduled * scale
        self._last_lr_member_count = float(len(members))

    def ensure_params_requires_grad(self, force=False):
        if self.train_config.do_paramiter_swapping and not force:
            # the optimizer will handle this if we are not forcing
            return
        for group in self.params:
            for param in group['params']:
                if isinstance(param, torch.nn.Parameter):  # Ensure it's a proper parameter
                    param.requires_grad_(True)

    def setup_ema(self):
        if self.train_config.ema_config.use_ema:
            # our params are in groups. We need them as a single iterable
            params = []
            for group in self.optimizer.param_groups:
                for param in group['params']:
                    params.append(param)
            self.ema = ExponentialMovingAverage(
                params,
                decay=self.train_config.ema_config.ema_decay,
                use_num_updates=self.train_config.ema_config.warmup,
                use_feedback=self.train_config.ema_config.use_feedback,
                feedback_rate=self.train_config.ema_config.feedback_rate,
                param_multiplier=self.train_config.ema_config.param_multiplier,
            )
            if self.train_config.ema_config.warmup and self.completed_update_id > 0:
                # EMA warmup follows successful optimizer updates, not input
                # windows (which can accumulate, be empty, or be AMP-skipped).
                self.ema.num_updates = int(self.completed_update_id)
            if self._resume_state is not None:
                if self._resume_state["ema"] is None:
                    raise ValueError(
                        "Raw checkpoint has no EMA state while EMA is enabled; "
                        "use resume_mode: weights_only for an explicit reset."
                    )
                try:
                    shadows = self._resume_state["ema"]["shadow_params"]
                    if len(shadows) != len(params) or any(
                        not torch.is_tensor(saved) or saved.shape != parameter.shape
                        for saved, parameter in zip(shadows, params)
                    ):
                        raise ValueError("EMA parameter shape/layout differs")
                    if self.train_config.ema_config.warmup and self._resume_state["ema"]["num_updates"] != self.completed_update_id:
                        raise ValueError("EMA warmup count differs from completed updates")
                    self.ema.load_state_dict(copy.deepcopy(self._resume_state["ema"]))
                except Exception as exc:
                    raise ValueError(
                        f"Raw checkpoint EMA state does not match this recipe: {exc}. "
                        "Use resume_mode: weights_only for a deliberate reset."
                    ) from exc
            # expose to the model: models that run an EMA-teacher forward during training
            # (e.g. wan21_pixel self_flow) read it from here
            self.sd.ema = self.ema
        elif self._resume_state is not None and self._resume_state["ema"] is not None:
            raise ValueError("Raw checkpoint contains EMA state while EMA is disabled.")

    def before_dataset_load(self):
        pass

    def get_params(self):
        # you can extend this in subclass to get params
        # otherwise params will be gathered through normal means
        return None

    def _repair_pending_text_embeddings(self, batch, dataloader):
        pending = getattr(batch, "pending_text_embedding_items", None)
        if not pending:
            return
        for dataset in get_dataloader_datasets(dataloader):
            repair = getattr(dataset, "repair_pending_text_embeddings", None)
            if repair is not None:
                repair(batch)
        remaining = [
            item.path for item in getattr(batch, "file_items", [])
            if getattr(item, "pending_text_embedding", False)
        ]
        if remaining:
            raise RuntimeError(
                f"Caption cache regeneration did not complete before training: {remaining}"
            )
        batch.rebuild_prompt_embeddings()

    def hook_train_loop(self, batch):
        # return loss
        return 0.0

    def hook_train_loop_oom(self):
        """Discard trainer-specific pending state from an aborted optimizer window."""

    
    def hook_after_sd_init_before_load(self):
        pass

    def get_latest_save_path(self, name=None, post='', include_pretrained_lora=True):
        if getattr(self, "_resume_state", None) is not None:
            # Raw params are authoritative; inference exports may be EMA or
            # newer than the last complete optimizer boundary.
            return None
        if name == None:
            name = self.job.name
        # get latest saved step
        latest_path = None
        if os.path.exists(self.save_root):
            # Define patterns for both files and directories
            patterns = [
                f"{name}*{post}.safetensors",
                f"{name}*{post}.pt",
                f"{name}*{post}"
            ]
            # Search for both files and directories
            paths = []
            for pattern in patterns:
                paths.extend(glob.glob(os.path.join(self.save_root, pattern)))

            # Filter out non-existent paths and sort by creation time
            if paths:
                paths = [p for p in paths if os.path.exists(p)]
                # remove false positives
                if '_LoRA' not in name:
                    paths = [p for p in paths if '_LoRA' not in p]
                if '_refiner' not in name:
                    paths = [p for p in paths if '_refiner' not in p]
                if '_t2i' not in name:
                    paths = [p for p in paths if '_t2i' not in p]
                if '_cn' not in name:
                    paths = [p for p in paths if '_cn' not in p]

                if len(paths) > 0:
                    latest_path = max(paths, key=os.path.getctime)
        
        if latest_path is not None and self.resume_mode != "weights_only":
            raise ValueError(
                f"Found inference/legacy checkpoint {latest_path} without a complete raw "
                f"state at {self._resume_state_path}. Use resume_mode: weights_only in a new output folder for an explicit warm start."
            )
        if include_pretrained_lora and latest_path is None and self.network_config is not None and self.network_config.pretrained_lora_path is not None:
            # set pretrained lora path as load path if we do not have a checkpoint to resume from
            if os.path.exists(self.network_config.pretrained_lora_path):
                latest_path = self.network_config.pretrained_lora_path
                print_acc(f"Using pretrained lora path from config: {latest_path}")
            else:
                # no pretrained lora found
                print_acc(f"Pretrained lora path from config does not exist: {self.network_config.pretrained_lora_path}")

        return latest_path


    def load_weights(self, path):
        if self.network is not None:
            extra_weights = self.network.load_weights(path)
            return extra_weights
        else:
            print_acc("load_weights not implemented for non-network models")
            return None

    def apply_snr(self, seperated_loss, timesteps):
        if self.train_config.learnable_snr_gos:
            # add snr_gamma
            seperated_loss = apply_learnable_snr_gos(seperated_loss, timesteps, self.snr_gos)
        elif self.train_config.snr_gamma is not None and self.train_config.snr_gamma > 0.000001:
            # add snr_gamma
            seperated_loss = apply_snr_weight(seperated_loss, timesteps, self.sd.noise_scheduler, self.train_config.snr_gamma, fixed=True)
        elif self.train_config.min_snr_gamma is not None and self.train_config.min_snr_gamma > 0.000001:
            # add min_snr_gamma
            seperated_loss = apply_snr_weight(seperated_loss, timesteps, self.sd.noise_scheduler, self.train_config.min_snr_gamma)

        return seperated_loss

    def load_lorm(self):
        latest_save_path = self.get_latest_save_path()
        if latest_save_path is not None:
            # hacky way to reload weights for now
            # todo, do this
            state_dict = load_file(latest_save_path, device=self.device)
            self.sd.unet.load_state_dict(state_dict)


    # def get_sigmas(self, timesteps, n_dim=4, dtype=torch.float32):
    #     self.sd.noise_scheduler.set_timesteps(1000, device=self.device_torch)
    #     sigmas = self.sd.noise_scheduler.sigmas.to(device=self.device_torch, dtype=dtype)
    #     schedule_timesteps = self.sd.noise_scheduler.timesteps.to(self.device_torch, )
    #     timesteps = timesteps.to(self.device_torch, )
    #
    #     # step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
    #     step_indices = [t for t in timesteps]
    #
    #     sigma = sigmas[step_indices].flatten()
    #     while len(sigma.shape) < n_dim:
    #         sigma = sigma.unsqueeze(-1)
    #     return sigma

    def load_additional_training_modules(self, params):
        # override in subclass
        return params

    def get_sigmas(self, timesteps, n_dim=4, dtype=torch.float32):
        if getattr(self.sd, 'is_flow_matching', False):
            # flow-match sigma is the timestep on the training grid by
            # construction (add_noise uses timesteps / num_train_timesteps).
            # A lookup into scheduler.sigmas by exact timestep match cannot
            # resolve the repeated values stochastic train grids contain.
            total = self.sd.noise_scheduler.config.num_train_timesteps
            sigma = (timesteps / total).to(device=self.device, dtype=dtype).reshape(-1)
            while len(sigma.shape) < n_dim:
                sigma = sigma.unsqueeze(-1)
            return sigma

        sigmas = self.sd.noise_scheduler.sigmas.to(device=self.device, dtype=dtype)
        schedule_timesteps = self.sd.noise_scheduler.timesteps.to(self.device)
        timesteps = timesteps.to(self.device)

        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma
    
    def get_optimal_noise(self, latents, dtype=torch.float32):
        # same distribution as keeping the best aligned of N noises, from one draw
        num_candidates = self.train_config.optimal_noise_pairing_samples
        noise = torch.randn_like(latents, dtype=dtype)
        # one pick per channel
        group_dims = tuple(range(2, latents.dim()))
        float_latents = latents.float()
        # clamp so an all zero latent gets plain noise instead of nan
        latent_direction = float_latents / torch.linalg.vector_norm(float_latents, dim=group_dims, keepdim=True).clamp_min(1e-8)
        current_alignment = (noise.float() * latent_direction).sum(dim=group_dims, keepdim=True)
        picked_alignment = torch.randn(*current_alignment.shape, abs(num_candidates), device=latents.device).amax(dim=-1)
        # negative count keeps the worst aligned instead
        if num_candidates < 0:
            picked_alignment = -picked_alignment
        correction = (picked_alignment - current_alignment) * latent_direction
        return noise + correction.to(dtype)
    
    def get_consistent_noise(self, latents, batch: 'DataLoaderBatchDTO', dtype=torch.float32):
        batch_num = latents.shape[0]
        chunks = torch.chunk(latents, batch_num, dim=0)
        noise_chunks = []
        for idx, chunk in enumerate(chunks):
            # get seed from path
            file_item = batch.file_items[idx]
            img_path = file_item.path
            # add augmentors
            if file_item.flip_x:
                img_path += '_fx'
            if file_item.flip_y:
                img_path += '_fy'
            seed = int(hashlib.md5(img_path.encode()).hexdigest(), 16) & 0xffffffff
            generator = torch.Generator("cpu").manual_seed(seed)
            noise_chunk = torch.randn(chunk.shape, generator=generator).to(chunk.device, dtype=dtype)
            noise_chunks.append(noise_chunk)
        noise = torch.cat(noise_chunks, dim=0).to(dtype=dtype)
        return noise
            

    def get_noise(
        self, 
        latents, 
        batch_size, 
        dtype=torch.float32, 
        batch: 'DataLoaderBatchDTO' = None,
        timestep=None,
    ):
        if abs(self.train_config.optimal_noise_pairing_samples) > 1:
            noise = self.get_optimal_noise(latents, dtype=dtype)
        elif self.train_config.force_consistent_noise:
            if batch is None:
                raise ValueError("Batch must be provided for consistent noise")
            noise = self.get_consistent_noise(latents, batch, dtype=dtype)
        else:
            if hasattr(self.sd, 'get_latent_noise_from_latents'):
                noise = self.sd.get_latent_noise_from_latents(
                    latents,
                    noise_offset=self.train_config.noise_offset
                ).to(self.device_torch, dtype=dtype)
            else:
                # get noise
                noise = self.sd.get_latent_noise(
                    height=latents.shape[2],
                    width=latents.shape[3],
                    num_channels=latents.shape[1],
                    batch_size=batch_size,
                    noise_offset=self.train_config.noise_offset,
                ).to(self.device_torch, dtype=dtype)
        
        if self.train_config.blended_blur_noise:
            noise = get_blended_blur_noise(
                latents, noise, timestep
            )

        return noise

    def process_general_training_batch(self, batch: 'DataLoaderBatchDTO'):
        with torch.no_grad():
            with self.timer('prepare_prompt'):
                prompts = batch.get_caption_list()
                is_reg_list = batch.get_is_reg_list()

                is_any_reg = any([is_reg for is_reg in is_reg_list])

                do_double = self.train_config.short_and_long_captions and not is_any_reg

                if self.train_config.short_and_long_captions and do_double:
                    # dont do this with regs. No point

                    # double batch and add short captions to the end
                    prompts = prompts + batch.get_caption_short_list()
                    is_reg_list = is_reg_list + is_reg_list
                if self.model_config.refiner_name_or_path is not None and self.train_config.train_unet:
                    prompts = prompts + prompts
                    is_reg_list = is_reg_list + is_reg_list

                conditioned_prompts = []

                for prompt, is_reg in zip(prompts, is_reg_list):

                    # make sure the embedding is in the prompts
                    if self.embedding is not None:
                        prompt = self.embedding.inject_embedding_to_prompt(
                            prompt,
                            expand_token=True,
                            add_if_not_present=not is_reg,
                        )

                    if self.adapter and isinstance(self.adapter, ClipVisionAdapter):
                        prompt = self.adapter.inject_trigger_into_prompt(
                            prompt,
                            expand_token=True,
                            add_if_not_present=not is_reg,
                        )

                    # make sure trigger is in the prompts if not a regularization run
                    if self.trigger_word is not None and getattr(self, "isolation_config", None) is None:
                        prompt = self.sd.inject_trigger_into_prompt(
                            prompt,
                            trigger=self.trigger_word,
                            add_if_not_present=not is_reg,
                        )

                    if not is_reg and self.train_config.prompt_saturation_chance > 0.0:
                        # do random prompt saturation by expanding the prompt to hit at least 77 tokens
                        if random.random() < self.train_config.prompt_saturation_chance:
                            est_num_tokens = len(prompt.split(' '))
                            if est_num_tokens < 77:
                                num_repeats = int(77 / est_num_tokens) + 1
                                prompt = ', '.join([prompt] * num_repeats)


                    conditioned_prompts.append(prompt)

            with self.timer('prepare_latents'):
                dtype = get_torch_dtype(self.train_config.dtype)
                imgs = None
                is_reg = any(batch.get_is_reg_list())
                if batch.tensor is not None:
                    imgs = batch.tensor
                    # waveforms stay fp32 into the audio encoder
                    imgs = imgs.to(self.device_torch, dtype=torch.float32 if getattr(self.sd, 'is_audio_model', False) else dtype)
                    # dont adjust for regs.
                    if self.train_config.img_multiplier is not None and not is_reg:
                        # do it ad contrast
                        imgs = reduce_contrast(imgs, self.train_config.img_multiplier)
                if batch.latents is not None:
                    latents = batch.latents.to(self.device_torch, dtype=dtype)
                    batch.latents = latents
                else:
                    # normalize to
                    if self.train_config.standardize_images:
                        if self.sd.is_xl or self.sd.is_vega or self.sd.is_ssd:
                            target_mean_list = [0.0002, -0.1034, -0.1879]
                            target_std_list = [0.5436, 0.5116, 0.5033]
                        else:
                            target_mean_list = [-0.0739, -0.1597, -0.2380]
                            target_std_list = [0.5623, 0.5295, 0.5347]
                        # Mean: tensor([-0.0739, -0.1597, -0.2380])
                        # Standard Deviation: tensor([0.5623, 0.5295, 0.5347])
                        imgs_channel_mean = imgs.mean(dim=(2, 3), keepdim=True)
                        imgs_channel_std = imgs.std(dim=(2, 3), keepdim=True)
                        imgs = (imgs - imgs_channel_mean) / imgs_channel_std
                        target_mean = torch.tensor(target_mean_list, device=self.device_torch, dtype=dtype)
                        target_std = torch.tensor(target_std_list, device=self.device_torch, dtype=dtype)
                        # expand them to match dim
                        target_mean = target_mean.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                        target_std = target_std.unsqueeze(0).unsqueeze(2).unsqueeze(3)

                        imgs = imgs * target_std + target_mean
                        batch.tensor = imgs

                        # show_tensors(imgs, 'imgs')

                    latents = self.sd.encode_images(imgs)
                    batch.latents = latents

                if batch.unconditional_tensor is not None and batch.unconditional_latents is None:
                    unconditional_imgs = batch.unconditional_tensor
                    unconditional_imgs = unconditional_imgs.to(self.device_torch, dtype=dtype)
                    unconditional_latents = self.sd.encode_images(unconditional_imgs)
                    batch.unconditional_latents = unconditional_latents

                unaugmented_latents = None
                if self.train_config.loss_target == 'differential_noise':
                    # we determine noise from the differential of the latents
                    unaugmented_latents = self.sd.encode_images(batch.unaugmented_tensor)

            with self.timer('prepare_scheduler'):
                
                batch_size = len(batch.file_items)
                min_noise_steps = self.train_config.min_denoising_steps
                max_noise_steps = self.train_config.max_denoising_steps
                if self.model_config.refiner_name_or_path is not None:
                    # if we are not training the unet, then we are only doing refiner and do not need to double up
                    if self.train_config.train_unet:
                        max_noise_steps = round(self.train_config.max_denoising_steps * self.model_config.refiner_start_at)
                        do_double = True
                    else:
                        min_noise_steps = round(self.train_config.max_denoising_steps * self.model_config.refiner_start_at)
                        do_double = False

                num_train_timesteps = self.train_config.num_train_timesteps

                if self.train_config.noise_scheduler in ['custom_lcm']:
                    # we store this value on our custom one
                    self.sd.noise_scheduler.set_timesteps(
                        self.sd.noise_scheduler.train_timesteps, device=self.device_torch
                    )
                elif self.train_config.noise_scheduler in ['lcm']:
                    self.sd.noise_scheduler.set_timesteps(
                        num_train_timesteps, device=self.device_torch, original_inference_steps=num_train_timesteps
                    )
                elif self.train_config.noise_scheduler == 'flowmatch':
                    linear_timesteps = any([
                        self.train_config.linear_timesteps,
                        self.train_config.linear_timesteps2,
                        self.train_config.timestep_type == 'linear',
                        self.train_config.timestep_type in ['one_step', 'two_step', 'four_step', 'eight_step'],
                    ])
                    
                    timestep_type = 'linear' if linear_timesteps else None
                    if timestep_type is None:
                        timestep_type = self.train_config.timestep_type
                    
                    if self.train_config.timestep_type == 'next_sample':
                        # simulate a sample
                        num_train_timesteps = self.train_config.next_sample_timesteps
                        timestep_type = 'shift'
                    
                    patch_size = 1
                    if self.sd.is_flux or 'flex' in self.sd.arch:
                        # flux is a patch size of 1, but latents are divided by 2, so we need to double it
                        patch_size = 2
                    elif hasattr(self.sd.unet, 'config') and hasattr(self.sd.unet.config, 'patch_size'):
                        patch_size = self.sd.unet.config.patch_size
                    
                    shift_kwargs = {}
                    if self._low_noise_shift is not None:
                        shift_kwargs['shift_override'] = self._low_noise_shift
                    logit_kwargs = {}
                    if timestep_type == 'trunc_logit_normal':
                        logit_kwargs = {
                            'logit_loc': self.train_config.timestep_logit_loc,
                            'logit_scale': self.train_config.timestep_logit_scale,
                            'sigma_cutoff': self.train_config.timestep_sigma_cutoff,
                            'uniform_frac': self.train_config.timestep_uniform_frac,
                        }
                    if self._low_noise_schedule is not None and timestep_type == self._low_noise_schedule.timestep_type:
                        # this epoch's share below sigma 0.5 (toolkit/low_noise_schedule.py)
                        overrides, self._low_noise_lr_scale = self._low_noise_schedule.for_epoch(self.epoch_num)
                        if 'shift_override' in overrides:
                            shift_kwargs['shift_override'] = overrides['shift_override']
                        else:
                            logit_kwargs.update(overrides)
                    self.sd.noise_scheduler.set_train_timesteps(
                        num_train_timesteps,
                        device=self.device_torch,
                        timestep_type=timestep_type,
                        latents=latents,
                        patch_size=patch_size,
                        **shift_kwargs,
                        **logit_kwargs,
                    )
                else:
                    self.sd.noise_scheduler.set_timesteps(
                        num_train_timesteps, device=self.device_torch
                    )
            if self.sd.is_multistage:
                with self.timer('adjust_multistage_timesteps'):
                    # get our current sample range
                    boundaries = [1] + self.sd.multistage_boundaries
                    boundary_max, boundary_min = boundaries[self.current_boundary_index], boundaries[self.current_boundary_index + 1]
                    asc_timesteps = torch.flip(self.sd.noise_scheduler.timesteps, dims=[0])
                    lo = len(asc_timesteps) - torch.searchsorted(asc_timesteps, torch.tensor(boundary_max * 1000, device=asc_timesteps.device), right=False)
                    hi = len(asc_timesteps) - torch.searchsorted(asc_timesteps, torch.tensor(boundary_min * 1000, device=asc_timesteps.device), right=True)
                    first_idx = (lo - 1).item() if hi > lo else 0
                    last_idx  = (hi - 1).item() if hi > lo else 999
                    min_noise_steps = first_idx
                    max_noise_steps = last_idx

            # clip min max indicies
            min_noise_steps = max(min_noise_steps, 0)
            max_noise_steps = min(max_noise_steps, num_train_timesteps - 1)
            
                    
            with self.timer('prepare_timesteps_indices'):

                content_or_style = self.train_config.content_or_style
                if is_reg:
                    content_or_style = self.train_config.content_or_style_reg

                if getattr(self.sd.noise_scheduler, 'fixed_train_sigmas', None) is not None:
                    # the scheduler's timesteps are the model's own sampling schedule
                    timestep_indices = torch.randint(
                        0,
                        len(self.sd.noise_scheduler.timesteps),
                        (batch_size,),
                        device=self.device_torch
                    )
                    timestep_indices = timestep_indices.long()
                elif self.train_config.timestep_type in ['two_step', 'four_step', 'eight_step']:
                    if self.train_config.timestep_type == 'two_step':
                        indice_choices = [0, 499]
                    elif self.train_config.timestep_type == 'four_step':
                        indice_choices = [0, 250, 500, 750]
                    elif self.train_config.timestep_type == 'eight_step':
                        indice_choices = [0, 125, 250, 375, 500, 625, 750, 875]
                    timestep_indices = torch.tensor(random.choices(indice_choices, k=batch_size), device=self.device_torch)
                    timestep_indices = timestep_indices.long()
                elif self.train_config.timestep_type == 'next_sample':
                    timestep_indices = torch.randint(
                            0,
                            num_train_timesteps - 2, # -1 for 0 idx, -1 so we can step
                            (batch_size,),
                            device=self.device_torch
                        )
                    timestep_indices = timestep_indices.long()
                elif self.train_config.timestep_type == 'one_step':
                    timestep_indices = torch.zeros((batch_size,), device=self.device_torch, dtype=torch.long)
                elif content_or_style in ['style', 'content']:
                    # this is from diffusers training code
                    # Cubic sampling for favoring later or earlier timesteps
                    # For more details about why cubic sampling is used for content / structure,
                    # refer to section 3.4 of https://arxiv.org/abs/2302.08453

                    # for content / structure, it is best to favor earlier timesteps
                    # for style, it is best to favor later timesteps

                    orig_timesteps = torch.rand((batch_size,), device=latents.device)

                    if content_or_style == 'content':
                        timestep_indices = orig_timesteps ** 3 * self.train_config.num_train_timesteps
                    elif content_or_style == 'style':
                        timestep_indices = (1 - orig_timesteps ** 3) * self.train_config.num_train_timesteps

                    timestep_indices = value_map(
                        timestep_indices,
                        0,
                        self.train_config.num_train_timesteps - 1,
                        min_noise_steps,
                        max_noise_steps
                    )
                    timestep_indices = timestep_indices.long().clamp(
                        min_noise_steps,
                        max_noise_steps
                    )
                    
                elif content_or_style == 'balanced':
                    if min_noise_steps == max_noise_steps:
                        timestep_indices = torch.ones((batch_size,), device=self.device_torch) * min_noise_steps
                    else:
                        # todo, some schedulers use indices, otheres use timesteps. Not sure what to do here
                        min_idx = min_noise_steps + 1
                        max_idx = max_noise_steps - 1
                        if self.train_config.noise_scheduler == 'flowmatch':
                            # flowmatch uses indices, so we need to use indices
                            min_idx = min_noise_steps
                            max_idx = max_noise_steps
                        timestep_indices = torch.randint(
                            min_idx,
                            max_idx,
                            (batch_size,),
                            device=self.device_torch
                        )
                    timestep_indices = timestep_indices.long()
                else:
                    raise ValueError(f"Unknown content_or_style {content_or_style}")

                if self.timestep_focus is not None and self.timestep_focus.enabled:
                    timestep_indices = self.timestep_focus(
                        timestep_indices,
                        self.sd.noise_scheduler.timesteps,
                        min_noise_steps,
                        max_noise_steps,
                    )

                if self.train_config.first_timestep_chance > 0.0:
                    # index 0 is full noise; per-sample chance to force it
                    force_first = torch.rand((batch_size,), device=timestep_indices.device) < self.train_config.first_timestep_chance
                    timestep_indices = torch.where(force_first, torch.zeros_like(timestep_indices), timestep_indices)
            with self.timer('convert_timestep_indices_to_timesteps'):
                # convert the timestep_indices to a timestep
                timesteps = self.sd.noise_scheduler.timesteps[timestep_indices.long()]
                
            with self.timer('prepare_noise'):
                # get noise
                noise = self.get_noise(latents, batch_size, dtype=dtype, batch=batch, timestep=timesteps)

                # add dynamic noise offset. Dynamic noise is offsetting the noise to the same channelwise mean as the latents
                # this will negate any noise offsets
                if self.train_config.dynamic_noise_offset and not is_reg:
                    latents_channel_mean = latents.mean(dim=(2, 3), keepdim=True) / 2
                    # subtract channel mean to that we compensate for the mean of the latents on the noise offset per channel
                    noise = noise + latents_channel_mean

                if self.train_config.loss_target == 'differential_noise':
                    differential = latents - unaugmented_latents
                    # add noise to differential
                    # noise = noise + differential
                    noise = noise + (differential * 0.5)
                    # noise = value_map(differential, 0, torch.abs(differential).max(), 0, torch.abs(noise).max())
                    latents = unaugmented_latents

                noise_multiplier = self.train_config.noise_multiplier
                
                s = (noise.shape[0], noise.shape[1], 1, 1)
                if len(noise.shape) == 5:
                    # if we have a 5d tensor, then we need to do it on a per batch item, per channel basis, per frame
                    s = (noise.shape[0], noise.shape[1], noise.shape[2], 1, 1)
                
                noise = noise * noise_multiplier
                
                if self.train_config.do_signal_correction_noise:
                    # inverted copy of the latent, tapered to zero at pure noise so the input never inverts
                    scn_scale = self.train_config.signal_correction_noise_scale
                    scn_t = (timesteps.to(noise.device, dtype=torch.float32) / 1000.0).view(-1, *([1] * (noise.dim() - 1)))
                    scn_strength = scn_scale * (1.0 - scn_t) / (1.0 - scn_t + scn_scale * scn_t)
                    noise = noise - latents.to(noise.device, dtype=noise.dtype) * scn_strength.to(noise.dtype)
                
                if self.train_config.do_batch_noise_correction:
                    if latents.shape[0] == 1:
                        # if we only have a batch size of 1, then we cant do batch noise correction, so we skip it
                        print_acc("Skipping batch noise correction because batch size is 1, increase batch size and num_repeats to use this feature")
                    else:
                        # shuffle tensors ensuring that no tensor is in the same position as before
                        batch_noise = latents.clone().roll(shifts=torch.randint(1, latents.shape[0], (1,)).item(), dims=0).to(noise.device, dtype=noise.dtype)
                        batch_noise_scale = torch.randn(
                            batch_noise.shape[0], batch_noise.shape[1], 1, 1,
                            device=batch_noise.device,
                            dtype=batch_noise.dtype
                        ) * self.train_config.batch_noise_correction_scale
                        batch_noise = batch_noise * batch_noise_scale
                        noise = noise + batch_noise
                
                if self.train_config.random_noise_shift > 0.0:
                    # get random noise -1 to 1
                    noise_shift = torch.randn(
                        s,
                        device=noise.device,
                        dtype=noise.dtype
                    ) * self.train_config.random_noise_shift
                    # add to noise
                    noise += noise_shift
                
                if self.train_config.random_noise_multiplier > 0.0:
                    sigma = self.train_config.random_noise_multiplier
                    noise_multiplier = torch.exp(torch.randn(s, device=noise.device, dtype=noise.dtype) * sigma)
                    noise = noise * noise_multiplier
            with self.timer('make_noisy_latents'):

                # handle adaptive scaling mased on std
                if self.train_config.adaptive_scaling_factor:
                    std = latents.std(dim=(2, 3), keepdim=True)
                    latents = latents * (1 / (std + 1e-6))

                if self.train_config.do_blank_stabilization:
                    # zero out latents with blank prompts
                    blank_latent = torch.zeros_like(latents)
                    for i, prompt in enumerate(conditioned_prompts):
                        if prompt.strip() == '':
                            latents[i] = blank_latent[i]

                batch.latents = latents

                # normalize latents to a mean of 0 and an std of 1
                # mean_zero_latents = latents - latents.mean()
                # latents = mean_zero_latents / mean_zero_latents.std()

                noisy_latents = self.sd.add_noise(latents, noise, timesteps)

                # determine scaled noise
                # todo do we need to scale this or does it always predict full intensity
                # noise = noisy_latents - latents

                # https://github.com/huggingface/diffusers/blob/324d18fba23f6c9d7475b0ff7c777685f7128d40/examples/t2i_adapter/train_t2i_adapter_sdxl.py#L1170C17-L1171C77
                if self.train_config.loss_target == 'source' or self.train_config.loss_target == 'unaugmented':
                    sigmas = self.get_sigmas(timesteps, len(noisy_latents.shape), noisy_latents.dtype)
                    # add it to the batch
                    batch.sigmas = sigmas
                    # todo is this for sdxl? find out where this came from originally
                    # noisy_latents = noisy_latents / ((sigmas ** 2 + 1) ** 0.5)

            def double_up_tensor(tensor: torch.Tensor):
                if tensor is None:
                    return None
                return torch.cat([tensor, tensor], dim=0)

            if do_double:
                if self.model_config.refiner_name_or_path:
                    # apply refiner double up
                    refiner_timesteps = torch.randint(
                        max_noise_steps,
                        self.train_config.max_denoising_steps,
                        (batch_size,),
                        device=self.device_torch
                    )
                    refiner_timesteps = refiner_timesteps.long()
                    # add our new timesteps on to end
                    timesteps = torch.cat([timesteps, refiner_timesteps], dim=0)

                    refiner_noisy_latents = self.sd.noise_scheduler.add_noise(latents, noise, refiner_timesteps)
                    noisy_latents = torch.cat([noisy_latents, refiner_noisy_latents], dim=0)

                else:
                    # just double it
                    noisy_latents = double_up_tensor(noisy_latents)
                    timesteps = double_up_tensor(timesteps)

                noise = double_up_tensor(noise)
                # prompts are already updated above
                imgs = double_up_tensor(imgs)
                batch.mask_tensor = double_up_tensor(batch.mask_tensor)
                batch.control_tensor = double_up_tensor(batch.control_tensor)

            noisy_latent_multiplier = self.train_config.noisy_latent_multiplier

            if noisy_latent_multiplier != 1.0:
                noisy_latents = noisy_latents * noisy_latent_multiplier

            # remove grads for these
            noisy_latents.requires_grad = False
            noisy_latents = noisy_latents.detach()
            noise.requires_grad = False
            noise = noise.detach()

        return noisy_latents, noise, timesteps, conditioned_prompts, imgs

    def setup_adapter(self):
        # t2i adapter
        is_t2i = self.adapter_config.type == 't2i'
        is_control_net = self.adapter_config.type == 'control_net'
        if self.adapter_config.type == 't2i':
            suffix = 't2i'
        elif self.adapter_config.type == 'control_net':
            suffix = 'cn'
        elif self.adapter_config.type == 'clip':
            suffix = 'clip'
        elif self.adapter_config.type == 'reference':
            suffix = 'ref'
        elif self.adapter_config.type.startswith('ip'):
            suffix = 'ip'
        else:
            suffix = 'adapter'
        adapter_name = self.name
        if self.network_config is not None:
            adapter_name = f"{adapter_name}_{suffix}"
        latest_save_path = self.get_latest_save_path(adapter_name)
        
        if latest_save_path is not None and not self.adapter_config.train:
            # the save path is for something else since we are not training
            latest_save_path = self.adapter_config.name_or_path

        dtype = get_torch_dtype(self.train_config.dtype)
        if is_t2i:
            # if we do not have a last save path and we have a name_or_path,
            # load from that
            if latest_save_path is None and self.adapter_config.name_or_path is not None:
                self.adapter = T2IAdapter.from_pretrained(
                    self.adapter_config.name_or_path,
                    torch_dtype=get_torch_dtype(self.train_config.dtype),
                    varient="fp16",
                    # use_safetensors=True,
                )
            else:
                self.adapter = T2IAdapter(
                    in_channels=self.adapter_config.in_channels,
                    channels=self.adapter_config.channels,
                    num_res_blocks=self.adapter_config.num_res_blocks,
                    downscale_factor=self.adapter_config.downscale_factor,
                    adapter_type=self.adapter_config.adapter_type,
                )
        elif is_control_net:
            if self.adapter_config.name_or_path is None:
                raise ValueError("ControlNet requires a name_or_path to load from currently")
            load_from_path = self.adapter_config.name_or_path
            if latest_save_path is not None:
                load_from_path = latest_save_path
            self.adapter = ControlNetModel.from_pretrained(
                load_from_path,
                torch_dtype=get_torch_dtype(self.train_config.dtype),
            )
        elif self.adapter_config.type == 'clip':
            self.adapter = ClipVisionAdapter(
                sd=self.sd,
                adapter_config=self.adapter_config,
            )
        elif self.adapter_config.type == 'reference':
            self.adapter = ReferenceAdapter(
                sd=self.sd,
                adapter_config=self.adapter_config,
            )
        elif self.adapter_config.type.startswith('ip'):
            self.adapter = IPAdapter(
                sd=self.sd,
                adapter_config=self.adapter_config,
            )
            if self.train_config.gradient_checkpointing:
                self.adapter.enable_gradient_checkpointing()
        else:
            self.adapter = CustomAdapter(
                sd=self.sd,
                adapter_config=self.adapter_config,
                train_config=self.train_config,
            )
        self.adapter.to(self.device_torch, dtype=dtype)
        if latest_save_path is not None and not is_control_net:
            # load adapter from path
            print_acc(f"Loading adapter from {latest_save_path}")
            if is_t2i:
                loaded_state_dict = load_t2i_model(
                    latest_save_path,
                    self.device,
                    dtype=dtype
                )
                self.adapter.load_state_dict(loaded_state_dict)
            elif self.adapter_config.type.startswith('ip'):
                # ip adapter
                loaded_state_dict = load_ip_adapter_model(
                    latest_save_path,
                    self.device,
                    dtype=dtype,
                    direct_load=self.adapter_config.train_only_image_encoder
                )
                self.adapter.load_state_dict(loaded_state_dict)
            else:
                # custom adapter
                loaded_state_dict = load_custom_adapter_model(
                    latest_save_path,
                    self.device,
                    dtype=dtype
                )
                self.adapter.load_state_dict(loaded_state_dict)
        # set trainable params
        self.sd.adapter = self.adapter
    
    def setup_validation(self):
        # caches everything needed for validation (latents, prompt embeds, fixed noise)
        # must be called while the vae and text encoder are still loaded, they may be
        # dumped later to save memory
        val_config = self.train_config.validation_config
        if val_config is None:
            return
        if not self.accelerator.is_main_process:
            return
        validation_items = []
        for item in val_config.validation_items:
            if not item.image_path:
                print_acc("Skipping validation item with no image")
                continue
            if not os.path.exists(item.image_path):
                print_acc(f"Skipping validation item, image not found: {item.image_path}")
                continue
            validation_items.append(item)
        if len(validation_items) == 0:
            print_acc("Validation config has no valid validation_items, skipping validation")
            return
        print_acc(f"Caching validation latents and embeddings for {len(validation_items)} images")
        device = self.device_torch
        dtype = get_torch_dtype(self.train_config.dtype)
        resolution = val_config.resolution

        divisibility = self.sd.get_bucket_divisibility()

        image_list = []
        prompt_list = []
        for item in validation_items:
            img = Image.open(item.image_path)
            img = ImageOps.exif_transpose(img).convert('RGB')
            # deterministic resize that keeps the aspect ratio, matches the pixel budget
            # of the resolution and the bucket divisibility of the model
            bucket = get_bucket_for_image_size(
                img.width, img.height,
                resolution=resolution,
                divisibility=divisibility,
            )
            img = img.resize((bucket['width'], bucket['height']), Image.BICUBIC)
            tensor = transforms.ToTensor()(img) * 2.0 - 1.0
            image_list.append(tensor)
            prompt = item.prompt
            if self.trigger_word is not None:
                prompt = self.sd.inject_trigger_into_prompt(
                    prompt,
                    trigger=self.trigger_word,
                    add_if_not_present=False,
                )
            prompt_list.append(prompt)

        fork_devices = [device] if device.type == 'cuda' else []
        with torch.no_grad(), torch.random.fork_rng(devices=fork_devices):
            # encode the prompts one at a time so they can be reassembled per sigma later
            te = self.sd.text_encoder
            te_list = te if isinstance(te, list) else ([te] if te is not None else [])
            orig_te_devices = [next(t.parameters()).device for t in te_list]
            self.sd.text_encoder_to(device)
            embeds_list = [
                self.sd.encode_prompt([prompt]).to('cpu', dtype=torch.float32).detach()
                for prompt in prompt_list
            ]
            for t, te_device in zip(te_list, orig_te_devices):
                t.to(te_device)

            # seed so the vae latent dist sampling is always identical
            torch.manual_seed(42)
            orig_vae_device = self.sd.vae.device
            # images can have different aspect ratios so they are encoded one at a time
            latent_list = [
                self.sd.encode_images([image], device=device, dtype=dtype).to('cpu', dtype=torch.float32)
                for image in image_list
            ]
            self.sd.vae.to(orig_vae_device)

            # fixed noise per image, seeds start at 42 and increment for each image
            noise_list = []
            for i, latent in enumerate(latent_list):
                generator = torch.Generator(device='cpu').manual_seed(42 + i)
                noise_list.append(
                    torch.randn(latent.shape, generator=generator, dtype=torch.float32)
                )

        self._validation_cache = {
            'latents': latent_list,
            'noise': noise_list,
            'embeds': embeds_list,
        }
        flush()

    def validate(self):
        val_config = self.train_config.validation_config
        if val_config is None or self._validation_cache is None:
            return
        if not self.accelerator.is_main_process:
            return
        device = self.device_torch
        dtype = get_torch_dtype(self.train_config.dtype)
        sigmas = val_config.validation_sigmas
        cache = self._validation_cache

        was_unet_training = self.sd.unet.training
        self.sd.unet.eval()
        # the network is only active inside its context, without this the base model is validated
        network = self.network if self.network is not None else BlankNetwork()
        start_multiplier = network.multiplier
        network.multiplier = 1.0
        with torch.no_grad(), network:
            if self.sd.is_flow_matching:
                timestep_values = [sigma * 1000.0 for sigma in sigmas]
            else:
                num_train_timesteps = self.sd.noise_scheduler.config.num_train_timesteps
                timestep_values = [
                    min(int(round(sigma * num_train_timesteps)), num_train_timesteps - 1)
                    for sigma in sigmas
                ]
            timesteps = torch.tensor(timestep_values, device=device)

            # images can have different aspect ratios, so each image is predicted as its
            # own batch with all sigmas at once
            losses = []
            for latents_cpu, noise_cpu, embeds_cpu in zip(cache['latents'], cache['noise'], cache['embeds']):
                latents = latents_cpu.to(device, dtype=dtype)
                noise = noise_cpu.to(device, dtype=dtype)
                batch_latents = torch.cat([latents] * len(sigmas), dim=0)
                batch_noise = torch.cat([noise] * len(sigmas), dim=0)
                batch_embeds = concat_prompt_embeds([embeds_cpu.clone().to(device, dtype=dtype)] * len(sigmas))

                noisy_latents = self.sd.add_noise(batch_latents, batch_noise, timesteps).detach()

                noise_pred = self.sd.predict_noise(
                    latents=noisy_latents.to(device, dtype=dtype),
                    conditional_embeddings=batch_embeds,
                    timestep=timesteps,
                    guidance_scale=1.0,
                    guidance_embedding_scale=self.train_config.cfg_scale,
                    bypass_guidance_embedding=self.train_config.bypass_guidance_embedding,
                )

                if self.sd.is_flow_matching:
                    target = batch_noise - batch_latents
                elif self.sd.prediction_type == 'v_prediction':
                    target = self.sd.noise_scheduler.get_velocity(batch_latents, batch_noise, timesteps)
                else:
                    target = batch_noise

                losses.append(torch.nn.functional.mse_loss(noise_pred.float(), target.float()))

            val_loss = torch.stack(losses).mean()
            self.additional_logs['val/loss'] = val_loss.item()
        network.multiplier = start_multiplier
        if was_unet_training:
            self.sd.unet.train()

    def run(self):
        # torch.autograd.set_detect_anomaly(True)
        # run base process run
        BaseTrainProcess.run(self)
        params = []

        ### HOOK ###
        self.hook_before_model_load()
        model_config_to_load = copy.deepcopy(self.model_config)

        if self.is_fine_tuning or self.train_config.merge_network_on_save:
            # get the latest checkpoint
            # check to see if we have a latest save
            # exclude pretrained_lora_path here so a pretrained lora is not loaded as full model
            # weights. It is loaded as the initial lora later when building the network.
            latest_save_path = self.get_latest_save_path(include_pretrained_lora=False)

            if latest_save_path is not None:
                print_acc(f"#### IMPORTANT RESUMING FROM {latest_save_path} ####")
                model_config_to_load.name_or_path = latest_save_path

        ModelClass = get_model_class(self.model_config)
        # if the model class has get_train_scheduler static method
        if hasattr(ModelClass, 'get_train_scheduler'):
            sampler = ModelClass.get_train_scheduler()
        else:
            # get the noise scheduler
            arch = 'sd'
            if self.model_config.is_pixart:
                arch = 'pixart'
            if self.model_config.is_flux:
                arch = 'flux'
            if self.model_config.is_lumina2:
                arch = 'lumina2'
            sampler = get_sampler(
                self.train_config.noise_scheduler,
                {
                    "prediction_type": "v_prediction" if self.model_config.is_v_pred else "epsilon",
                },
                arch=arch,
            )

        if self.train_config.train_refiner and self.model_config.refiner_name_or_path is not None and self.network_config is None:
            previous_refiner_save = self.get_latest_save_path(self.job.name + '_refiner')
            if previous_refiner_save is not None:
                model_config_to_load.refiner_name_or_path = previous_refiner_save

        self.sd = ModelClass(
            # todo handle single gpu and multi gpu here
            # device=self.device,
            device=self.accelerator.device,
            model_config=model_config_to_load,
            dtype=self.train_config.dtype,
            custom_pipeline=self.custom_pipeline,
            noise_scheduler=sampler,
        )
        
        # MiniMax-H3 training runs default to the Circlestone training adapter
        # (sharper LoRAs from photo sets); configs name another one or opt out
        # via model_kwargs.training_adapter = "off". Inference jobs never pass
        # through here, so sampling behaviour is unchanged.
        from extensions_built_in.diffusion_models.minimax_h3.minimax_h3 import (
            maybe_default_h3_training_adapter,
        )

        if maybe_default_h3_training_adapter(model_config_to_load):
            print_acc(
                "[h3] training adapter default: circlestone "
                "(model_kwargs.training_adapter: circlestone | ostris | off | <path>)"
            )

        self.hook_after_sd_init_before_load()
        # warm-start skip: when every text embedding can come from disk there is
        # no reason to load the (25 GB) text encoder up front. Models that opt
        # in (currently MiniMax-H3) install a stub and materialize the real
        # weights on the first actual encode; other models ignore the attribute.
        from toolkit.companion import text_encoder_deferred
        if text_encoder_deferred(
            self.train_config.cache_text_embeddings,
            self.train_config.train_text_encoder,
        ):
            self.sd.defer_text_encoder = True
        # run base sd process run
        self.sd.load_model()
        
        self.sd.add_after_sample_image_hook(self.sample_step_hook)

        dtype = get_torch_dtype(self.train_config.dtype)

        # model is loaded from BaseSDProcess
        unet = self.sd.unet
        vae = self.sd.vae
        tokenizer = self.sd.tokenizer
        text_encoder = self.sd.text_encoder
        noise_scheduler = self.sd.noise_scheduler

        if self.train_config.xformers:
            if vae is not None:
                vae.enable_xformers_memory_efficient_attention()
            unet.enable_xformers_memory_efficient_attention()
            if isinstance(text_encoder, list):
                for te in text_encoder:
                    # if it has it
                    if hasattr(te, 'enable_xformers_memory_efficient_attention'):
                        te.enable_xformers_memory_efficient_attention()
        
        if self.train_config.attention_backend != 'native':
            if hasattr(vae, 'set_attention_backend'):
                vae.set_attention_backend(self.train_config.attention_backend)
            if hasattr(unet, 'set_attention_backend'):
                unet.set_attention_backend(self.train_config.attention_backend)
            if isinstance(text_encoder, list):
                for te in text_encoder:
                    if hasattr(te, 'set_attention_backend'):
                        te.set_attention_backend(self.train_config.attention_backend)
            else:
                if hasattr(text_encoder, 'set_attention_backend'):
                    text_encoder.set_attention_backend(self.train_config.attention_backend)
        if self.train_config.sdp:
            torch.backends.cuda.enable_math_sdp(True)
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        
        # # check if we have sage and is flux
        # if self.sd.is_flux:
        #     # try_to_activate_sage_attn()
        #     try:
        #         from sageattention import sageattn
        #         from toolkit.models.flux_sage_attn import FluxSageAttnProcessor2_0
        #         model: FluxTransformer2DModel = self.sd.unet
        #         # enable sage attention on each block
        #         for block in model.transformer_blocks:
        #             processor = FluxSageAttnProcessor2_0()
        #             block.attn.set_processor(processor)
        #         for block in model.single_transformer_blocks:
        #             processor = FluxSageAttnProcessor2_0()
        #             block.attn.set_processor(processor)
                    
        #     except ImportError:
        #         print_acc("sage attention is not installed. Using SDP instead")

        if self.train_config.gradient_checkpointing:
            # if has method enable_gradient_checkpointing
            if hasattr(unet, 'enable_gradient_checkpointing'):
                unet.enable_gradient_checkpointing()
            elif hasattr(unet, 'gradient_checkpointing'):
                unet.gradient_checkpointing = True
            else:
                print("Gradient checkpointing not supported on this model")
            _apply_gradient_checkpointing_skip_blocks(unet, self.train_config)
            if isinstance(text_encoder, list):
                for te in text_encoder:
                    if hasattr(te, 'enable_gradient_checkpointing'):
                        te.enable_gradient_checkpointing()
                    if hasattr(te, "gradient_checkpointing_enable"):
                        te.gradient_checkpointing_enable()
            else:
                if hasattr(text_encoder, 'enable_gradient_checkpointing'):
                    text_encoder.enable_gradient_checkpointing()
                if hasattr(text_encoder, "gradient_checkpointing_enable"):
                    text_encoder.gradient_checkpointing_enable()

        if self.sd.refiner_unet is not None:
            self.sd.refiner_unet.to(self.device_torch, dtype=dtype)
            self.sd.refiner_unet.requires_grad_(False)
            self.sd.refiner_unet.eval()
            if self.train_config.xformers:
                self.sd.refiner_unet.enable_xformers_memory_efficient_attention()
            if self.train_config.gradient_checkpointing:
                self.sd.refiner_unet.enable_gradient_checkpointing()

        if isinstance(text_encoder, list):
            for te in text_encoder:
                te.requires_grad_(False)
                te.eval()
        elif text_encoder is not None:
            text_encoder.requires_grad_(False)
            text_encoder.eval()
        unet.to(self.device_torch, dtype=dtype)
        unet.requires_grad_(False)
        unet.eval()
        if vae is not None:
            vae = vae.to(torch.device('cpu'), dtype=dtype)
            vae.requires_grad_(False)
            vae.eval()
        if self.train_config.learnable_snr_gos:
            self.snr_gos = LearnableSNRGamma(
                self.sd.noise_scheduler, device=self.device_torch
            )
            # check to see if previous settings exist
            path_to_load = os.path.join(self.save_root, 'learnable_snr.json')
            if os.path.exists(path_to_load):
                with open(path_to_load, 'r') as f:
                    json_data = json.load(f)
                    if 'offset' in json_data:
                        # legacy
                        self.snr_gos.offset_2.data = torch.tensor(json_data['offset'], device=self.device_torch)
                    else:
                        self.snr_gos.offset_1.data = torch.tensor(json_data['offset_1'], device=self.device_torch)
                        self.snr_gos.offset_2.data = torch.tensor(json_data['offset_2'], device=self.device_torch)
                    self.snr_gos.scale.data = torch.tensor(json_data['scale'], device=self.device_torch)
                    self.snr_gos.gamma.data = torch.tensor(json_data['gamma'], device=self.device_torch)


        self.hook_after_model_load()
        flush()
        if not self.is_fine_tuning:
            if self.network_config is not None:
                # TODO should we completely switch to LycorisSpecialNetwork?
                # a copy: the dict is the config's own network.network_kwargs, and the keys added
                # below (target_lin_modules, LoRM scope) would otherwise leak into the resume recipe
                network_kwargs = dict(self.network_config.network_kwargs or {})
                is_lycoris = False
                is_lorm = self.network_config.type.lower() == 'lorm'
                # default to LoCON if there are any conv layers or if it is named
                NetworkClass = LoRASpecialNetwork
                if self.network_config.type.lower() == 'locon' or self.network_config.type.lower() == 'lycoris':
                    NetworkClass = LycorisSpecialNetwork
                    is_lycoris = True

                if is_lorm:
                    network_kwargs['ignore_if_contains'] = lorm_ignore_if_contains
                    network_kwargs['parameter_threshold'] = lorm_parameter_threshold
                    network_kwargs['target_lin_modules'] = LORM_TARGET_REPLACE_MODULE

                # if is_lycoris:
                #     preset = PRESET['full']
                # NetworkClass.apply_preset(preset)
                
                if hasattr(self.sd, 'target_lora_modules'):
                    network_kwargs['target_lin_modules'] = self.sd.target_lora_modules

                network_kwargs = prepare_h3_default_guards(
                    self.network_config,
                    self.sd,
                    network_kwargs,
                )

                network_kwargs, train_block_indices = prepare_train_blocks(
                    self.network_config,
                    self.sd,
                    network_kwargs,
                    train_text_encoder=self.train_config.train_text_encoder,
                    train_embedding=self.embed_config is not None,
                )

                network_ctor_kwargs = dict(
                    lora_dim=self.network_config.linear,
                    multiplier=1.0,
                    alpha=self.network_config.linear_alpha,
                    train_unet=self.train_config.train_unet,
                    train_text_encoder=self.train_config.train_text_encoder,
                    conv_lora_dim=self.network_config.conv,
                    conv_alpha=self.network_config.conv_alpha,
                    is_sdxl=self.model_config.is_xl or self.model_config.is_ssd,
                    is_v2=self.model_config.is_v2,
                    is_v3=self.model_config.is_v3,
                    is_pixart=self.model_config.is_pixart,
                    is_auraflow=self.model_config.is_auraflow,
                    is_flux=self.model_config.is_flux,
                    is_lumina2=self.model_config.is_lumina2,
                    is_ssd=self.model_config.is_ssd,
                    is_vega=self.model_config.is_vega,
                    dropout=self.network_config.dropout,
                    use_text_encoder_1=self.model_config.use_text_encoder_1,
                    use_text_encoder_2=self.model_config.use_text_encoder_2,
                    use_bias=is_lorm,
                    is_lorm=is_lorm,
                    network_config=self.network_config,
                    network_type=self.network_config.type,
                    transformer_only=self.network_config.transformer_only,
                    is_transformer=self.sd.is_transformer,
                    base_model=self.sd,
                    **network_kwargs
                )
                self.network = NetworkClass(
                    text_encoder=text_encoder,
                    unet=self.sd.get_model_to_train(),
                    **network_ctor_kwargs
                )
                # the arguments minus the model objects, so a holder can build a
                # structurally identical network on a second model (MOSS-Image
                # preview_checkpoint); keeping text_encoder / unet here would pin
                # them in memory after the trainer releases them
                self.network.aitk_ctor_kwargs = network_ctor_kwargs


                # todo switch everything to proper mixed precision like this
                self.network.force_to(self.device_torch, dtype=torch.float32)
                # give network to sd so it can use it
                self.sd.network = self.network
                self.network._update_torch_multiplier()

                self.network.apply_to(
                    text_encoder,
                    unet,
                    self.train_config.train_text_encoder,
                    self.train_config.train_unet
                )

                # we cannot merge in if quantized or offloading. note: torchao quantized weights can
                # still be force merged at save time for the merge-and-reset method (see save logic),
                # but we keep can_merge_in False here so sampling never merges in/out.
                # models loaded from pre-quantized checkpoints (e.g. comfy convrot/nvfp4
                # imports) never set model_config.quantize, so detect their layers too
                model_is_prequantized = any(
                    getattr(m, 'is_ostris_quantized', False) for m in unet.modules()
                ) if unet is not None else False
                if self.model_config.quantize or self.model_config.layer_offloading or model_is_prequantized:
                    # todo find a way around this
                    self.network.can_merge_in = False

                if is_lorm:
                    self.network.is_lorm = True
                    # make sure it is on the right device
                    self.sd.unet.to(self.sd.device, dtype=dtype)
                    original_unet_param_count = count_parameters(self.sd.unet)
                    self.network.setup_lorm()
                    new_unet_param_count = original_unet_param_count - self.network.calculate_lorem_parameter_reduction()

                    print_lorm_extract_details(
                        start_num_params=original_unet_param_count,
                        end_num_params=new_unet_param_count,
                        num_replaced=len(self.network.get_all_modules()),
                    )

                self.network.prepare_grad_etc(text_encoder, unet)
                verify_train_blocks(
                    self.sd,
                    self.network,
                    train_block_indices,
                    arm_runtime_check=not getattr(self.model_config, 'compile', False),
                )
                flush()

                # LyCORIS doesnt have default_lr
                config = {
                    'text_encoder_lr': self.train_config.lr,
                    'unet_lr': self.train_config.lr,
                }
                sig = inspect.signature(self.network.prepare_optimizer_params)
                if 'default_lr' in sig.parameters:
                    config['default_lr'] = self.train_config.lr
                if 'learning_rate' in sig.parameters:
                    config['learning_rate'] = self.train_config.lr
                params_net = self.network.prepare_optimizer_params(
                    **config
                )

                params += params_net

                if self.train_config.gradient_checkpointing:
                    self.network.enable_gradient_checkpointing()

                lora_name = self.name
                # need to adapt name so they are not mixed up
                if self.named_lora:
                    lora_name = f"{lora_name}_LoRA"

                latest_save_path = self.get_latest_save_path(lora_name)
                extra_weights = None
                if latest_save_path is not None and not self.train_config.merge_network_on_save:
                    print_acc(f"#### IMPORTANT RESUMING FROM {latest_save_path} ####")
                    print_acc(f"Loading from {latest_save_path}")
                    extra_weights = self.load_weights(latest_save_path)
                    self.network.multiplier = 1.0
                elif self.train_config.merge_network_on_save and self.network_config.pretrained_lora_path is not None:
                    # with merge_network_on_save, saved checkpoints are full models that get loaded as the
                    # base model. Only load the pretrained lora as the initial lora when we are not resuming
                    # from a saved checkpoint (otherwise it is already merged into the loaded model).
                    resume_save_path = self.get_latest_save_path(include_pretrained_lora=False)
                    if resume_save_path is None and os.path.exists(self.network_config.pretrained_lora_path):
                        print_acc(f"Loading initial lora from pretrained lora path: {self.network_config.pretrained_lora_path}")
                        extra_weights = self.load_weights(self.network_config.pretrained_lora_path)
                        self.network.multiplier = 1.0
                
                if self.network_config.layer_offloading:
                    MemoryManager.attach(
                        self.network,
                        self.device_torch
                    )

            if self.embed_config is not None:
                # we are doing embedding training as well
                self.embedding = Embedding(
                    sd=self.sd,
                    embed_config=self.embed_config
                )
                latest_save_path = self.get_latest_save_path(self.embed_config.trigger)
                # load last saved weights
                if latest_save_path is not None:
                    self.embedding.load_embedding_from_file(latest_save_path, self.device_torch)
                    self.embedding.step = 0
                params.append({
                    'params': list(self.embedding.get_trainable_params()),
                    'lr': self.train_config.embedding_lr
                })

                flush()
            
            if self.decorator_config is not None:
                self.decorator = Decorator(
                    num_tokens=self.decorator_config.num_tokens,
                    token_size=4096 # t5xxl hidden size for flux
                )
                latest_save_path = self.get_latest_save_path()
                # load last saved weights
                if latest_save_path is not None:
                    state_dict = load_file(latest_save_path)
                    self.decorator.load_state_dict(state_dict)
                    
                params.append({
                    'params': list(self.decorator.parameters()),
                    'lr': self.train_config.lr
                })
                
                # give it to the sd network
                self.sd.decorator = self.decorator
                self.decorator.to(self.device_torch, dtype=torch.float32)
                self.decorator.train()

                flush()

            if self.adapter_config is not None:
                self.setup_adapter()
                if self.adapter_config.train:

                    if isinstance(self.adapter, IPAdapter):
                        # we have custom LR groups for IPAdapter
                        adapter_param_groups = self.adapter.get_parameter_groups(self.train_config.adapter_lr)
                        for group in adapter_param_groups:
                            params.append(group)
                    else:
                        # set trainable params
                        params.append({
                            'params': list(self.adapter.parameters()),
                            'lr': self.train_config.adapter_lr
                        })

                if self.train_config.gradient_checkpointing:
                    self.adapter.enable_gradient_checkpointing()
                flush()

            params = self.load_additional_training_modules(params)

        else:  # no network, embedding or adapter
            # set the device state preset before getting params
            self.sd.set_device_state(self.get_params_device_state_preset)

            # params = self.get_params()
            if len(params) == 0:
                # will only return savable weights and ones with grad
                params = self.sd.prepare_optimizer_params(
                    unet=self.train_config.train_unet,
                    text_encoder=self.train_config.train_text_encoder,
                    text_encoder_lr=self.train_config.lr,
                    unet_lr=self.train_config.lr,
                    default_lr=self.train_config.lr,
                    refiner=self.train_config.train_refiner and self.sd.refiner_unet is not None,
                    refiner_lr=self.train_config.refiner_lr,
                )
            # we may be using it for prompt injections
            if self.adapter_config is not None and self.adapter is None:
                self.setup_adapter()
        flush()

        ### HOOK ###
        params = self.hook_add_extra_train_params(params)
        self.params = params
        # self.params = []

        # for param in params:
        #     if isinstance(param, dict):
        #         self.params += param['params']
        #     else:
        #         self.params.append(param)

        if self.resume_mode != "weights_only" and self._resume_state is None and self.train_config.start_step is not None:
            self.step_num = self.train_config.start_step
            self.start_step = self.step_num

        optimizer_type = self.train_config.optimizer.lower()
        
        # esure params require grad
        self.ensure_params_requires_grad(force=True)
        if optimizer_type == 'automagic3':
            # Tag trainable params with their module path so the optimizer can
            # pool its lr votes per module family (attn / mlp / ...); inert for
            # every other optimizer.
            # V4 stays group-pooled until its vote path also fills family pools.
            from toolkit.optimizers.automagic3 import tag_param_families

            tag_param_families(
                self.network,
                getattr(self.sd, 'unet', None),
                getattr(self.sd, 'refiner_unet', None),
                *list(getattr(self.sd, 'text_encoders', None) or []),
            )
        optimizer = get_optimizer(self.params, optimizer_type, learning_rate=self.train_config.lr,
                                  optimizer_params=self.train_config.optimizer_params)
        self.optimizer = optimizer
        self.optimizer_runtime = OptimizerRuntimeAdapter.inspect(
            optimizer, optimizer_type=optimizer_type
        )
        self.optimizer_runtime.validate_for_train_config(self.train_config)
        validate_isolation_optimizer(
            self.isolation_config, optimizer, self.optimizer_runtime
        )
        if uses_adaptive_lr_step_scale(self.train_config):
            print_acc(
                f"[adaptive-lr] lr mode: {self.optimizer_runtime.optimizer_label} "
                f"strategy={self.optimizer_runtime.step_scale_strategy} "
                f"update_phase={self.optimizer_runtime.update_phase}"
            )
        self.modality_router = bind_modality_router(
            self.train_config,
            self.sd,
            getattr(self, "network", None) or getattr(self.sd, "network", None),
        )
        if self.modality_router is not None:
            print_acc(
                f"[modality-routing] {self.optimizer_runtime.optimizer_label} "
                f"mask={self.optimizer_runtime.mask_strategy} "
                f"update_phase={self.optimizer_runtime.update_phase}"
            )
        bind_tread(
            self.train_config,
            self.sd,
            step_num=self.step_num,
            seed=getattr(self, "_resume_tread_seed", None),
        )
        bind_dopsd(self.sd, self.optimizer_runtime, self.train_config)
        self._low_noise_shift = bind_low_noise_share(self.train_config, self.sd)
        self._low_noise_schedule = bind_low_noise_share_schedule(
            self.train_config, self.sd, self.optimizer_runtime
        )
        validate_timestep_focus(self.train_config)
        self.timestep_focus = TimestepFocus(self.train_config, self.sd)
        self.category_stop = bind_category_stop(
            self.train_config,
            self.optimizer_runtime,
            supports_anchor=self.supports_category_anchor,
            datasets=self.datasets,
        )



        
        # set it to do paramiter swapping
        if self.train_config.do_paramiter_swapping:
            # only works for adafactor, but it should have thrown an error prior to this otherwise
            self.optimizer.enable_paramiter_swapping(self.train_config.paramiter_swapping_factor)

        if self._resume_state is not None:
            self._restore_resume_optimizer_state()
        elif self.resume_mode != "weights_only":
            optimizer_state_file_path = os.path.join(self.save_root, "optimizer.pt")
            if os.path.exists(optimizer_state_file_path):
                raise ValueError(
                    f"Found legacy optimizer state without {self._resume_state_path}. "
                    "This cannot be matched to inference EMA weights; use "
                    "resume_mode: weights_only for an explicit reset or restore a complete raw checkpoint."
                )

        # set up the ema now that the optimizer (and its params) are ready
        self.setup_ema()

        lr_scheduler_params = copy.deepcopy(self.train_config.lr_scheduler_params)

        # make sure it had bare minimum
        if 'max_iterations' not in lr_scheduler_params:
            lr_scheduler_params['total_iters'] = self.train_config.steps

        lr_scheduler = get_lr_scheduler(
            self.train_config.lr_scheduler,
            optimizer,
            **lr_scheduler_params
        )
        self.lr_scheduler = lr_scheduler
        if self._resume_state is not None:
            self._restore_resume_scheduler_state()

        # cache validation latents and embeddings now, the vae and text encoder
        # may be dumped before the train loop starts
        self.setup_validation()

        ### HOOk ###
        self.before_dataset_load()
        if getattr(self.sd, 'require_pixel_tensor_cache', False):
            # model needs pixel tensors at train time even with cached latents;
            # storing them changes the latent cache key (first run re-caches)
            for ds_list in [self.datasets, self.datasets_reg]:
                if ds_list is None:
                    continue
                for ds in ds_list:
                    if not (ds.cache_latents or ds.cache_latents_to_disk):
                        # live-loading datasets already have pixels on the batch
                        continue
                    if not ds.cache_tensors_to_disk:
                        print_acc(
                            f"Model requires cached pixel tensors: forcing "
                            f"cache_tensors_to_disk on dataset {ds.folder_path}"
                        )
                        ds.cache_tensors_to_disk = True
        # load datasets if passed in the root process.  Auto/exact runs use a
        # cursor-owning sampler; weights-only warm starts retain ordinary
        # RandomSampler behavior.
        stateful_sampler = self.resume_mode != "weights_only"
        if self.datasets is not None:
            self.data_loader = get_dataloader_from_datasets(
                self.datasets, self.train_config.batch_size, self.sd,
                stateful_sampler=stateful_sampler,
                pool_datasets=self.train_config.pool_datasets,
            )
        if self.datasets_reg is not None:
            self.data_loader_reg = get_dataloader_from_datasets(
                self.datasets_reg, self.train_config.batch_size, self.sd,
                stateful_sampler=stateful_sampler,
                pool_datasets=self.train_config.pool_datasets,
            )
        if self.isolation_config is not None:
            print_acc("[identity-isolation exposure] " + json.dumps(
                isolation_exposure_report(self.config, self.data_loader), sort_keys=True
            ))
            if self.train_config.diff_output_preservation:
                interval = self.isolation_config.dop_interval if self.isolation_config.dop_enabled else 1
                print_acc(
                    f"[identity-isolation DOP] interval={interval} "
                    f"weight={self.train_config.diff_output_preservation_multiplier:g}; "
                    "counter=completed_update_id (successful optimizer updates), "
                    "first selected window=0, skipped updates retain phase"
                )
        if self._resume_state is not None:
            self._restore_resume_loader_state()

        # a fresh text-embedding cache leaves the text encoder on the gpu (the
        # datasets don't restore placement: that would bounce it per dataset).
        # Park it once here, before accelerator.prepare brings the unet up.
        if (
            self.is_caching_text_embeddings
            and self.model_config.low_vram
            and self.sd.text_encoder is not None
        ):
            self.sd.text_encoder_to('cpu')

        flush()
        self.last_save_step = self.step_num
        ### HOOK ###
        self.hook_before_train_loop()

        # ============================================================
        # COMPILE
        #
        # compile: true
        #     -> whole-model torch.compile
        #
        # compile: true
        # block_compile: true
        #     -> block-level compilation unless gradient checkpointing is enabled
        # ============================================================
        if self.model_config.compile:
            compiled_refs = []  # (block_list, index, original_block) for rollback on failure
            original_unet = self.sd.unet
            self._previews_force_eager = False
            try:
                inner_unet_check = unwrap_model(self.sd.unet)
                is_unet_offloaded = hasattr(inner_unet_check, '_memory_manager')

                is_unet_quantized = getattr(self.model_config, 'quantize', False)

                if not is_unet_offloaded:
                    self.sd.unet.to(self.device_torch)

                cache_size_limit = getattr(self.model_config, 'cache_size_limit', None)
                user_set_cache_limit = cache_size_limit is not None
                if user_set_cache_limit:
                    torch._dynamo.config.cache_size_limit = cache_size_limit
                # torch.compile is lazy; backend failures happen on the first
                # forward, outside this setup block. Compilation is optional, so
                # let Dynamo fall back to eager instead of aborting training.
                torch._dynamo.config.suppress_errors = True
                # torch 2.9 inductor bug: the new memory-coalescing tiling analysis
                # crashes on some dynamic-shape index expressions (sympy PowByNatural
                # "assert p >= 0", seen with Qwen Image). The analysis doesn't apply
                # to dynamic shapes anyway, so turn it off.
                if hasattr(torch._inductor.config.triton, 'coalesce_tiling_analysis'):
                    torch._inductor.config.triton.coalesce_tiling_analysis = False

                compile_mode = getattr(self.model_config, 'compile_mode', 'default')
                from toolkit.util.compile_hints import (
                    SEQ_MODE,
                    attach_seq_dynamic_hook,
                    normalize_compile_dynamic,
                    torch_compile_dynamic_arg,
                )
                compile_dynamic_mode = normalize_compile_dynamic(
                    getattr(self.model_config, 'compile_dynamic', True)
                )
                # "seq" -> dynamic=None (automatic) + a per-block pre-hook that
                # marks the sequence axis dynamic; True/False pass through
                compile_dynamic = torch_compile_dynamic_arg(compile_dynamic_mode)
                seq_dynamic_hint = compile_dynamic_mode == SEQ_MODE
                compile_fullgraph = getattr(self.model_config, 'compile_fullgraph', False)
                requested_block_compile = getattr(self.model_config, 'block_compile', False)
                block_compile = _use_block_compile(
                    requested_block_compile,
                    self.train_config.gradient_checkpointing,
                    getattr(self.model_config, 'block_compile_with_checkpointing', False),
                )
                if requested_block_compile and not block_compile:
                    print_acc(
                        "Gradient checkpointing is enabled without "
                        "block_compile_with_checkpointing: using whole-model "
                        "torch.compile instead of block_compile (measured ~null "
                        "on Krea 2; the block path under checkpointing is opt-in "
                        "and validated only with native ConvRot8)."
                    )
                elif block_compile and self.train_config.gradient_checkpointing:
                    print_acc(
                        "block_compile engaged under gradient checkpointing "
                        "(opt-in; validated with native ConvRot8 only)."
                    )

                # quantized + offloaded unet is incompatible with fullgraph; force it off
                if is_unet_quantized and is_unet_offloaded and compile_fullgraph:
                    print_acc(
                        "Quantized offloaded Transformer detected: fullgraph=True is incompatible, "
                        "switching to fullgraph=False."
                    )
                    compile_fullgraph = False

                cache_info = ""
                # ====================================================
                # BLOCK COMPILE
                # ====================================================
                if block_compile:
                    BLOCK_LIST_ATTRS = self.sd.get_transformer_block_names()

                    if BLOCK_LIST_ATTRS is None or len(BLOCK_LIST_ATTRS) == 0:
                        BLOCK_LIST_ATTRS = [
                            'layers',
                            'transformer_blocks',
                            'single_transformer_blocks',
                            'double_stream_blocks',
                            'single_stream_blocks',
                            'double_blocks',
                            'single_blocks',
                            'blocks',
                        ]
                    inner_unet = unwrap_model(self.sd.unet)

                    compiled_block_count = 0

                    for attr_name in BLOCK_LIST_ATTRS:
                        # attr_name may be a dotted path for models that nest their
                        # blocks (e.g. hidream_o1's "model.language_model.layers").
                        block_list = inner_unet
                        for part in attr_name.split('.'):
                            block_list = getattr(block_list, part, None)
                            if block_list is None:
                                break

                        if block_list is None:
                            continue

                        if not hasattr(block_list, '__len__'):
                            continue

                        for i, block in enumerate(block_list):
                            if not isinstance(block, torch.nn.Module):
                                continue

                            if hasattr(block, '_hf_hook'):
                                continue

                            compiled_refs.append((block_list, i, block))
                            block_list[i] = torch.compile(
                                block,
                                mode=compile_mode,
                                dynamic=compile_dynamic,
                                fullgraph=compile_fullgraph,
                            )
                            if seq_dynamic_hint:
                                attach_seq_dynamic_hook(block_list[i])
                            compiled_block_count += 1

                    if compiled_block_count > 0:
                        if user_set_cache_limit:
                            auto_cache_limit = max(cache_size_limit, compiled_block_count * 2)
                            if auto_cache_limit != cache_size_limit:
                                torch._dynamo.config.cache_size_limit = auto_cache_limit
                                cache_info = f", cache_size_limit={auto_cache_limit} (auto)"
                            else:
                                cache_info = f", cache_size_limit={cache_size_limit}"
                        else:
                            auto_cache_limit = compiled_block_count * 2
                            torch._dynamo.config.cache_size_limit = auto_cache_limit
                            cache_info = f", cache_size_limit={auto_cache_limit} (auto)"
                        print_acc(
                            f"Wrapped {compiled_block_count} transformer block(s) "
                            f"with torch.compile (mode='{compile_mode}', fullgraph={compile_fullgraph}, dynamic={compile_dynamic_mode}{cache_info})."
                        )
                        if seq_dynamic_hint:
                            print_acc(
                                "compile_dynamic=seq: sizes static except the sequence "
                                "axis, which each block marks dynamic before its compiled call."
                            )
                        print_acc("The first forward pass will be slow during compile. This is normal.")
                        print_acc("If you are experiencing issues, disable block_compile.")
                    else:
                        print_acc(
                            f"No individual transformer blocks found; "
                            f"falling back to whole-model torch.compile "
                            f"(mode='{compile_mode}', fullgraph={compile_fullgraph}, dynamic={compile_dynamic}{cache_info})."
                        )
                        print_acc("The first forward pass will hang for a while. This is normal.")

                        if is_unet_quantized and not is_unet_offloaded and compile_fullgraph:
                            print_acc(
                                "Quantized model detected: fullgraph=True is incompatible "
                                "for whole-model compile, switching to fullgraph=False."
                            )
                            compile_fullgraph = False

                        if compile_mode == 'default':
                            self.sd.unet = torch.compile(
                                self.sd.unet,
                                dynamic=compile_dynamic,
                                fullgraph=compile_fullgraph,
                            )
                        else:
                            self.sd.unet = torch.compile(
                                self.sd.unet,
                                mode=compile_mode,
                                dynamic=compile_dynamic,
                                fullgraph=compile_fullgraph,
                            )

                # ====================================================
                # WHOLE MODEL COMPILE
                # ====================================================
                else:
                    print_acc("Compiling model with torch.compile (whole-model compile).")
                    print_acc("The first forward pass will hang for a while. This is normal.")

                    if compile_fullgraph:
                        print_acc(
                            "fullgraph=True is incompatible with whole-model compile, "
                            "switching to fullgraph=False."
                        )
                        compile_fullgraph = False
                    print_acc(
                        f"Using torch.compile settings: "
                        f"mode={compile_mode}, "
                        f"dynamic={compile_dynamic}, "
                        f"fullgraph={compile_fullgraph}{cache_info}"
                    )

                    if compile_mode == 'default':
                        self.sd.unet = torch.compile(
                            self.sd.unet,
                            dynamic=compile_dynamic,
                            fullgraph=compile_fullgraph,
                        )
                    else:
                        self.sd.unet = torch.compile(
                            self.sd.unet,
                            mode=compile_mode,
                            dynamic=compile_dynamic,
                            fullgraph=compile_fullgraph,
                        )

                # previews run uncompiled so the first sample after every start
                # or resume does not pay the Dynamo/inductor build (see
                # _force_eager_stance); training keeps its compiled graphs
                self._previews_force_eager = True
                print_acc(
                    "Previews run uncompiled (torch force_eager stance) to skip "
                    "the first-preview Triton recompile stall."
                )

                if is_unet_quantized and not is_unet_offloaded:
                    # once compiled, dynamo guards hold weakrefs to the params;
                    # .to() on quantized params requires swap_tensors, which fails
                    # on tensors with weakrefs. The model stays on device anyway,
                    # so make .to() a no-op.
                    unet_module = self.sd.unet
                    unet_module.to = lambda *args, **kwargs: unet_module

            except Exception as e:
                # undo any block-level compiles that happened before the failure,
                # so "continuing without compilation" is actually true
                if len(compiled_refs) > 0:
                    for block_list, i, original_block in compiled_refs:
                        block_list[i] = original_block
                self.sd.unet = original_unet

                if 'triton' in str(e).lower():
                    print_acc("WARNING: compile is disabled.")
                    print_acc("Triton is not available or not working on this system.")
                    print_acc("Install a working 'triton' package to use compile.")
                    print_acc("Continuing without compilation.")
                else:
                    print_acc(f"Failed to compile model: {e}")
                    print_acc("Continuing without compilation")

        if self._companion_worker is not None and not self._companion_worker.trains:
            # preview-only companion: no training here, just render the
            # sample rounds the lead queues until it finishes
            self._run_preview_worker()
            return
        # lead: start the second-GPU companion now that setup (and the dataset
        # caches it will read) is complete
        self._start_companion()

        if (self.has_first_sample_requested and self.step_num <= 1 and not self.train_config.disable_sampling
                and self._companion_worker is None):
            print_acc("Generating first sample from first sample config")
            self.sample(0, is_first=True)

        # sample first
        baseline_sample_s = None
        if self.train_config.skip_first_sample or self.train_config.disable_sampling:
            print_acc("Skipping first sample due to config setting")
        elif self.step_num <= 1 or self.train_config.force_first_sample:
            print_acc("Generating baseline samples before training")
            _t0 = time.time()
            self.sample(self.step_num)
            baseline_sample_s = time.time() - _t0

        if self.accelerator.is_local_main_process:
            self.progress_bar = ToolkitProgressBar(
                total=self.train_config.steps,
                desc=self.job.name,
                leave=True,
                initial=self.step_num,
                iterable=range(0, self.train_config.steps),
            )
            # lets the bar show a wall-clock ETA that budgets for the
            # sample/save rounds still ahead (their time is paused out of
            # the step rate). The loop's events skip start_step; after the
            # loop come two saves (numbered + final) and one sample round.
            self.progress_bar.set_event_schedule(
                sample_every=0 if self.train_config.disable_sampling else self.sample_config.sample_every,
                sample_start_step=self.sample_config.sample_start_step,
                save_every=self.save_config.save_every,
                start_step=self.start_step,
                last_loop_step=self.train_config.steps - 1,
                final_samples=0 if self.train_config.disable_sampling else 1,
                final_saves=2,
            )
            if baseline_sample_s is not None:
                self.progress_bar.record_overhead('sample', baseline_sample_s)
            self.progress_bar.pause()
        else:
            self.progress_bar = None

        if self.data_loader is not None:
            dataloader = self.data_loader
            dataloader_iterator = iter(dataloader)
        else:
            dataloader = None
            dataloader_iterator = None

        if self.data_loader_reg is not None:
            dataloader_reg = self.data_loader_reg
            dataloader_iterator_reg = iter(dataloader_reg)
        else:
            dataloader_reg = None
            dataloader_iterator_reg = None

        # Per-image adaptive LR is evaluated on a STEP-count window, not epochs — ai-toolkit
        # has no epoch concept in its config (training is defined purely by `steps`), and with a
        # dataset larger than the step budget a dataloader may never actually exhaust once, so an
        # exhaustion-triggered boundary could simply never fire. Approximate "one pass" in steps
        # from the actual dataset size instead, so the watcher's cadence scales with the run
        # regardless of dataset size, reg-image alternation, or how many datasets are concatenated.
        self._adaptive_lr_window_steps = 1
        if self.loss_watch is not None and dataloader is not None:
            # Count UNIQUE images by path, not raw dataset entries — a resolution list (or
            # num_repeats) makes a dataset's file_list contain multiple entries per physical
            # image, all sharing the same file_item.path. Sizing the window off the raw entry
            # count would make it grow with resolution count even though each unique image is
            # still only observed roughly once per that many entries — a set naturally corrects
            # for this regardless of how many resolutions/repeats are configured.
            unique_paths = {
                file_item.path
                for ds in get_dataloader_datasets(dataloader)
                for file_item in getattr(ds, 'file_list', [])
            }
            total_images = len(unique_paths)
            override = getattr(self.train_config, 'per_image_adaptive_lr_window_steps', None)
            self._adaptive_lr_window_steps = int(override) if override else max(
                1, round(total_images / max(self.train_config.batch_size, 1)))
            print_acc(f"[adaptive-lr] evaluating every {self._adaptive_lr_window_steps} steps "
                      f"(~one pass over {total_images} unique image(s))")
            self._setup_recaption(dataloader)

        # zero any gradients
        optimizer.zero_grad()

        if self.completed_update_id > 0 and not self._resume_state_restored:
            self.lr_scheduler.step(self.completed_update_id)

        self.sd.set_device_state(self.train_device_state_preset)
        flush()
        # self.step_num = 0

        # print_acc(f"Compiling Model")
        # torch.compile(self.sd.unet, dynamic=True)

        # make sure all params require grad
        self.ensure_params_requires_grad(force=True)

        self._share = self._share_setup(dataloader, optimizer)


        ###################################################################
        # TRAIN LOOP
        ###################################################################


        self._run_training_loop(
            optimizer, dataloader, dataloader_reg,
            dataloader_iterator, dataloader_iterator_reg,
        )

        ##  END TRAIN LOOP
        ###################################################################
        if self._companion_worker is not None:
            # helper companion: its weights are not an artifact of the run (the
            # lead saves). In helper_previews mode keep rendering until the
            # lead's last sample rounds are done.
            if self._companion_worker.renders and not getattr(self, '_previews_disabled_by_oom', False):
                self._run_preview_worker()
            print_event("[companion] helper finished")
            return
        self.accelerator.wait_for_everyone()
        if self.progress_bar is not None:
            self.progress_bar.close()
        if self.train_config.free_u:
            self.sd.pipeline.disable_freeu()
        if self.accelerator.is_main_process:
            # Keep a numbered export alongside the final completion marker.
            self.save(step=self.train_config.steps)
            self.save()
        if not self.train_config.disable_sampling:
            self._sampling_final = True
            try:
                self.sample(self.step_num)
            except Exception as e:
                print_acc(f"[sample] preview failed at step {self.step_num}, continuing: {e}")
                traceback.print_exc()
            self.logger.commit(step=self.step_num)
        self._finish_companion()
        print_acc("")
        # compile engagement visibility: dynamo frame outcomes and graph
        # counts, so silent eager fallbacks (suppress_errors) are visible in
        # the log alongside the "Wrapped N blocks" setup banner
        if getattr(self.model_config, 'compile', False) or getattr(self.model_config, 'block_compile', False):
            try:
                from torch._dynamo.utils import counters
                summary = {
                    category: dict(counter)
                    for category, counter in counters.items()
                    if category in ("frames", "stats") or "error" in category
                }
                print_acc(f"[dynamo-counters] {summary}")
            except Exception as e:
                print_acc(f"[dynamo-counters] unavailable: {e}")
        if self.accelerator.is_main_process:
            self.logger.finish()
        self.accelerator.end_training()

        if self.accelerator.is_main_process:
            # push to hub
            if self.save_config.push_to_hub:
                if("HF_TOKEN" not in os.environ):
                    interpreter_login(new_session=False, write_permission=True)
                self.push_to_hub(
                    repo_id=self.save_config.hf_repo_id,
                    private=self.save_config.hf_private
                )
        del (
            self.sd,
            unet,
            noise_scheduler,
            optimizer,
            self.network,
            tokenizer,
            text_encoder,
        )

        flush()
        self.done_hook()

    def _share_setup(self, dataloader, optimizer):
        """Build the training-share state from the process config (None when off).

        Lead: refuse a stale share dir, snapshot the current LoRA, open round 1.
        Helper: block for the lead's round-1 start and adopt it (this also
        replaces the helper's random LoRA init before its first step).
        """
        cfg = getattr(self, 'share_config', None)
        if cfg is None or not cfg.enabled:
            return None
        from toolkit.training_share import (
            ShareState, adaptive_helper_budget, collect_item_paths, validate_share_setup,
        )

        keys = collect_item_paths(dataloader)
        if not keys:
            raise ValueError("training share: no dataset items found to split")
        validate_share_setup(cfg, self.train_config, self.datasets_reg is not None, n_items=len(keys))
        share = ShareState(
            cfg.role, cfg.dir, cfg.frac, cfg.seed,
            launch_id=f"{os.getpid()}_{int(time.time())}",
            timeout_s=cfg.timeout_s, log=print_event,
            # Adaptive helpers skip the fixed-frac budget handshake, but the
            # lead must publish its real budget to size their loop allowance.
            total_steps=0 if cfg.adaptive and cfg.role == 'helper' else self.train_config.steps,
            adaptive=cfg.adaptive,
            catch_up=cfg.catch_up,
            wait_for_join=cfg.wait_for_join and cfg.role == 'lead',
        )
        share.helper_renders = (
            cfg.role == 'lead' and self._companion_cfg is not None and self._companion_cfg.mode == 'helper_previews'
        )
        share.bind(self.network, optimizer)
        share.set_keys(keys)
        if cfg.role == 'lead':
            # A combine must precede every save and sample, and rounds close
            # cleanly at whole-round step counts: snap the lead's cadences to
            # multiples of its per-round step share (constant for fixed N/frac).
            round_len = share.my_target_steps(1)
            for config_obj, attrs in ((self.save_config, ('save_every',)),
                                      (self.sample_config, ('sample_every', 'sample_start_step'))):
                for attr in attrs:
                    v = int(getattr(config_obj, attr, 0) or 0)
                    if not v:
                        continue
                    snapped = max(round_len, (v // round_len) * round_len)
                    if snapped != v:
                        setattr(config_obj, attr, snapped)
                        print_event(
                            f"[share] {attr} {v} snapped to {snapped} (a round boundary; "
                            f"every save/sample must hold both halves)"
                        )
            # the snap only holds for the initial round length; an adaptive
            # split drifts it, so let the lead see forced closes coming
            share.next_forced_step = self._share_next_forced_step
        share.hook_begin()
        if cfg.adaptive and cfg.role == 'helper':
            # The helper's allowance covers a full share for every lead step,
            # including rounds closed early by saves/samples. It exits on
            # final.json, not its planned schedule; LR comes from the lead.
            planned = self.train_config.steps
            self.train_config.steps = max(
                adaptive_helper_budget(len(keys), share.lead_steps, cfg.frac),
                planned,
            )
            self.lr_scheduler = None
            print_event(
                f"[share] adaptive helper: loop budget {planned} -> {self.train_config.steps} steps "
                f"(lead budget {share.lead_steps}; worst round count; stops on final.json)"
            )
        return share

    def _share_next_forced_step(self, first: int):
        """Lead: the first step index >= ``first`` whose save, sample or final
        step closes a share round (mirrors the loop's _share_save/_share_sample
        gates, which skip start_step). Time-based/retried interval saves are
        not predictable and are not covered."""

        def next_multiple(every: int, lo: int) -> int:
            s = -(-lo // every) * every
            if s == self.start_step:
                s += every
            return s

        first = int(first)
        candidates = [int(self.train_config.steps) - 1]
        save_every = int(self.save_config.save_every or 0)
        if save_every > 0:
            candidates.append(next_multiple(save_every, first))
        sample_every = int(self.sample_config.sample_every or 0)
        if sample_every > 0 and not self.train_config.disable_sampling:
            lo = max(first, int(self.sample_config.sample_start_step or 0))
            candidates.append(next_multiple(sample_every, lo))
        candidates = [c for c in candidates if c >= first]
        return min(candidates) if candidates else None

    def _run_training_loop(
        self, optimizer, dataloader, dataloader_reg,
        dataloader_iterator, dataloader_iterator_reg,
    ):
        start_step_num = self.step_num
        did_first_flush = False
        flush_next = False
        pending_interval_save = False
        for step in range(start_step_num, self.train_config.steps):
            if self.train_config.do_paramiter_swapping:
                self.optimizer.optimizer.swap_paramiters()
            self.timer.start('train_loop')
            if flush_next:
                flush()
                flush_next = False
            if self.train_config.do_random_cfg:
                self.train_config.do_cfg = True
                self.train_config.cfg_scale = value_map(random.random(), 0, 1, 1.0, self.train_config.max_cfg_scale)
            self.step_num = step
            set_tread_step(self.sd, self.step_num)
            if self._share is not None:
                # the helper blocks here between rounds until the lead's merged
                # LoRA arrives (or the lead finished)
                self._share.hook_step_top()
                if self._share.stop_loop:
                    break
            if self._companion_worker is not None:
                # helper_previews companion: render a queued sample round
                # between steps (time kept out of the round's timing)
                self._helper_render_pending()
            elif self._preview_queue is not None:
                self._relay_preview_status()
            # default to true so various things can turn it off
            self.is_grad_accumulation_step = True
            if self.train_config.free_u:
                self.sd.pipeline.enable_freeu(s1=0.9, s2=0.2, b1=1.1, b2=1.2)
            if self.progress_bar is not None:
                self.progress_bar.unpause()
            with torch.no_grad():
                # if is even step and we have a reg dataset, use that
                # todo improve this logic to send one of each through if we can buckets and batch size might be an issue
                is_reg_step = False
                is_save_step = self.save_config.save_every and self.step_num % self.save_config.save_every == 0
                is_sample_step = (
                    self.sample_config.sample_every
                    and self.step_num >= self.sample_config.sample_start_step
                    and self.step_num % self.sample_config.sample_every == 0
                )
                if self.train_config.disable_sampling:
                    is_sample_step = False

                batch_list = []

                for b in range(self.train_config.gradient_accumulation):
                    # keep track to alternate on an accumulation step for reg   
                    batch_step = step
                    batch_dataloader = None
                    # don't do a reg step on sample or save steps as we dont want to normalize on those
                    if batch_step % 2 == 0 and dataloader_reg is not None and not is_save_step and not is_sample_step:
                        try:
                            with self.timer('get_batch:reg'):
                                batch = next(dataloader_iterator_reg)
                        except StopIteration:
                            with self.timer('reset_batch:reg'):
                                # hit the end of an epoch, reset
                                dataloader_iterator_reg = iter(dataloader_reg)
                                trigger_dataloader_setup_epoch(dataloader_reg)

                            with self.timer('get_batch:reg'):
                                batch = next(dataloader_iterator_reg)
                        batch_dataloader = dataloader_reg
                        is_reg_step = True
                    elif dataloader is not None:
                        batch_dataloader = dataloader
                        # category_stop mode 'stop': retired categories never reach the
                        # forward pass. Bounded so a dataset with nothing left fails loudly.
                        skipped_here = 0
                        share_skipped_here = 0
                        while True:
                            try:
                                with self.timer('get_batch'):
                                    batch = next(dataloader_iterator)
                            except StopIteration:
                                with self.timer('reset_batch'):
                                    # hit the end of an epoch, reset
                                    dataloader_iterator = iter(dataloader)
                                    trigger_dataloader_setup_epoch(dataloader)
                                    self.epoch_num += 1
                                    if self.train_config.gradient_accumulation_steps == -1:
                                        # if we are accumulating for an entire epoch, trigger a step
                                        self.is_grad_accumulation_step = False
                                        self.grad_accumulation_step = 0
                                with self.timer('get_batch'):
                                    batch = next(dataloader_iterator)
                            if self._share is not None and not self._share.owns(
                                [str(fi.path) for fi in (getattr(batch, 'file_items', None) or [])]
                            ):
                                # the other GPU trains this item this round; skip it.
                                # Bounded like category_stop so a split that owns nothing
                                # of a full pass fails loudly instead of spinning.
                                share_skipped_here += 1
                                try:
                                    share_cap = 2 * len(dataloader) + 2
                                except TypeError:
                                    share_cap = 100000
                                if share_skipped_here > share_cap:
                                    raise RuntimeError(
                                        f"training share: fetched a full epoch at step {step} without one "
                                        f"item owned by this side; the split is degenerate"
                                    )
                                continue
                            if self.category_stop is None or not self.category_stop.should_skip(batch, step):
                                break
                            skipped_here += 1
                            self.category_stop.skipped += 1
                            try:
                                skip_cap = 2 * len(dataloader) + 1
                            except TypeError:
                                skip_cap = 100000
                            if skipped_here > skip_cap:
                                raise RuntimeError(
                                    f"train.category_stop: every category in the dataset is "
                                    f"retired at step {step} (mode 'stop'); nothing left to train"
                                )
                    else:
                        batch = None
                    if batch is not None and batch_dataloader is not None:
                        self._repair_pending_text_embeddings(batch, batch_dataloader)
                    batch_list.append(batch)
                    batch_step += 1

                if self.category_stop is not None:
                    # recorded here, not in a trainer hook, so every trainer's step
                    # window sees it; reset in _reset_routing_window after the step
                    self._category_window_kinds = window_category_kinds(batch_list)

                # setup accumulation
                if self.train_config.gradient_accumulation_steps == -1:
                    # epoch is handling the accumulation, dont touch it
                    pass
                else:
                    # determine if we are accumulating or not
                    # since optimizer step happens in the loop, we trigger it a step early
                    # since we cannot reprocess it before them
                    optimizer_step_at = self.train_config.gradient_accumulation_steps
                    is_optimizer_step = self.grad_accumulation_step >= optimizer_step_at
                    self.is_grad_accumulation_step = not is_optimizer_step
                    if is_optimizer_step:
                        self.grad_accumulation_step = 0

            # flush()
            ### HOOK ###
            if self.torch_profiler is not None:
                self.torch_profiler.start()
            did_oom = False
            nonfinite_error = None
            loss_dict = None
            if self.record_loss_examples:
                self.loss_report_rows = []
            try:
                with self.accelerator.accumulate(self.modules_being_trained):
                    loss_dict = self.hook_train_loop(batch_list)
            except torch.cuda.OutOfMemoryError:
                did_oom = True
            except RuntimeError as e:
                if "CUDA out of memory" in str(e):
                    did_oom = True
                else:
                    raise  # not an OOM; surface real errors
            except FloatingPointError as e:
                # raised before this loss's backward, so it never reaches the weights. Other ranks
                # may not have skipped, and would wait for this one's gradients forever.
                if getattr(self.accelerator, "num_processes", 1) > 1:
                    raise
                nonfinite_error = str(e)
            step_failed = did_oom or nonfinite_error is not None
            if step_failed:
                self.hook_train_loop_oom()
                self._adaptive_lr_members = {}
                if self.optimizer_runtime is not None:
                    self.optimizer_runtime.end_window(self.optimizer)
                self._reset_routing_window()
                # a raise inside a teacher/prior pass can leave the trainable network
                # parked; without this the run continues with a no-op LoRA forever.
                if self.network is not None and not self.network.is_active:
                    print_acc("[oom-recovery] re-enabling trainable network")
                    self.network.is_active = True

                if did_oom:
                    self.num_consecutive_oom += 1
                    if self.num_consecutive_oom > 3:
                        raise RuntimeError("OOM during training step 3 times in a row, aborting training")
                else:
                    self.num_consecutive_nonfinite += 1
                    self.num_nonfinite_steps += 1
                    if self.num_consecutive_nonfinite > MAX_CONSECUTIVE_NONFINITE:
                        raise FloatingPointError(
                            f"{nonfinite_error} ({self.num_consecutive_nonfinite} steps in a row, "
                            f"aborting training; last batch: {_batch_file_names(batch_list)})"
                        )
                    self.additional_logs = _without_nonfinite(self.additional_logs)
                optimizer.zero_grad(set_to_none=True)
                clear_optimizer_gradients(optimizer)
                self._optimizer_window_active = False
                self._window_sample_total = 0
                self._window_has_objective = False
                self._last_optimizer_update_success = False
                self._last_optimizer_update_skipped = False
                # skip this step and keep going
                if did_oom:
                    torch.cuda.ipc_collect()
                    print_acc("")
                    print_acc("################################################")
                    print_acc(f"# OOM during training step, skipping batch {self.num_consecutive_oom}/3 #")
                    print_acc("################################################")
                    print_acc("")
                else:
                    print_acc(
                        f"\n[nonfinite] step {self.step_num} skipped: {nonfinite_error}. "
                        f"Files: {_batch_file_names(batch_list)}. "
                        f"{self.num_consecutive_nonfinite}/{MAX_CONSECUTIVE_NONFINITE} in a row, "
                        f"{self.num_nonfinite_steps} this run. An isolated one is harmless."
                    )
            else:
                self.num_consecutive_oom = 0
                self.num_consecutive_nonfinite = 0
            if self.torch_profiler is not None:
                torch.cuda.synchronize()  # Make sure all CUDA ops are done
                self.torch_profiler.stop()
                
                print("\n==== Profile Results ====")
                print(self.torch_profiler.key_averages().table(sort_by="cpu_time_total", row_limit=1000))
            self.timer.stop('train_loop')
            self._resume_next_step = step + 1
            if is_save_step or pending_interval_save:
                pending_interval_save = not self._last_optimizer_update_success
                is_save_step = not pending_interval_save

            # run validation before any possible sampling/logging for this step
            if not step_failed and self.train_config.validation_config is not None:
                val_config = self.train_config.validation_config
                is_validate_step = (
                    self.step_num == self.start_step
                    or (val_config.validate_every_n_steps and self.step_num % val_config.validate_every_n_steps == 0)
                )
                if is_validate_step:
                    with self.timer('validate'):
                        self.validate()

            if not did_first_flush:
                flush()
                did_first_flush = True
            # flush()
            # setup the networks to gradient checkpointing and everything works
            if self.adapter is not None and isinstance(self.adapter, ReferenceAdapter):
                self.adapter.clear_memory()

            with torch.no_grad():
                # torch.cuda.empty_cache()
                # if optimizer has get_lrs method, then use it
                learning_rate = 0.0
                if not step_failed and loss_dict is not None:
                    if hasattr(optimizer, 'get_avg_learning_rate'):
                        learning_rate = optimizer.get_avg_learning_rate()
                    elif hasattr(optimizer, 'get_learning_rates'):
                        learning_rate = optimizer.get_learning_rates()[0]
                    elif self.train_config.optimizer.lower().startswith('dadaptation') or \
                            self.train_config.optimizer.lower().startswith('prodigy'):
                        learning_rate = (
                                optimizer.param_groups[0]["d"] *
                                optimizer.param_groups[0]["lr"]
                        )
                    else:
                        learning_rate = optimizer.param_groups[0]['lr']

                    if hasattr(optimizer, 'get_additional_logs'):
                        opt_logs = optimizer.get_additional_logs()
                        if opt_logs:
                            if self.additional_logs is None:
                                self.additional_logs = {}
                            self.additional_logs.update(opt_logs)

                    prog_bar_string = f"lr: {learning_rate:.1e}"
                    for key, value in loss_dict.items():
                        prog_bar_string += f" {key}: {value:.3e}"

                    # automagic4: lr above is its working rate (voted rate x
                    # mean brake); show the parts so a braked run reads right
                    _brake_stats = getattr(optimizer, 'brake_stats', None)
                    if callable(_brake_stats):
                        _stats = _brake_stats()
                        if _stats.get("mean_brake") is not None:
                            prog_bar_string += (
                                f" brake:{_stats['mean_brake']:.2f}"
                                f" braked:{100.0 * _stats['braked_fraction']:.0f}%"
                            )

                    if self.progress_bar is not None:
                        self.progress_bar.set_postfix_str(prog_bar_string)

                # if the batch is a DataLoaderBatchDTO, then we need to clean it up
                if isinstance(batch, DataLoaderBatchDTO):
                    with self.timer('batch_cleanup'):
                        batch.cleanup()

                if self._share is not None:
                    # rounds close between steps, before the save/sample blocks
                    # below, so checkpoints and samples always hold both halves.
                    # Step start_step is skipped like the save/sample blocks
                    # below skip it (its step % save_every == 0 is spurious).
                    _share_save = is_save_step and self.step_num != self.start_step
                    _share_sample = is_sample_step and self.step_num != self.start_step
                    _nxt = step + 1
                    _share_hold = (
                        _nxt < self.train_config.steps
                        and _nxt != self.start_step
                        and (
                            (self.save_config.save_every and _nxt % self.save_config.save_every == 0)
                            or (
                                self.sample_config.sample_every
                                and not self.train_config.disable_sampling
                                and _nxt >= self.sample_config.sample_start_step
                                and _nxt % self.sample_config.sample_every == 0
                            )
                        )
                    )
                    self._share.hook_end_of_step(
                        step, _share_save, _share_sample,
                        is_last_step=(step + 1 >= self.train_config.steps),
                        hold=_share_hold,
                    )
                    if self._share.stop_loop:
                        break

                # don't do on first step
                if self.step_num != self.start_step:
                    if is_sample_step or is_save_step:
                        self.accelerator.wait_for_everyone()
                        
                    if is_save_step:
                        self.accelerator
                        # print above the progress bar
                        if self.progress_bar is not None:
                            self.progress_bar.pause('save')
                        print_acc(f"\nSaving at step {self.step_num}")
                        self.save(self.step_num)
                        self.ensure_params_requires_grad()
                        # clear any grads
                        optimizer.zero_grad()
                        flush()
                        flush_next = True
                        if self.progress_bar is not None:
                            self.progress_bar.unpause()
                            
                    if is_sample_step:
                        if self.progress_bar is not None:
                            self.progress_bar.pause('sample')
                        flush()
                        # print above the progress bar
                        if self.train_config.free_u:
                            self.sd.pipeline.disable_freeu()
                        try:
                            self.sample(self.step_num)
                        except Exception as e:
                            print_acc(f"[sample] preview failed at step {self.step_num}, continuing: {e}")
                            traceback.print_exc()
                        if self.train_config.unload_text_encoder:
                            # make sure the text encoder is unloaded
                            self.sd.text_encoder_to('cpu')
                        flush()

                        self.ensure_params_requires_grad()
                        if self.progress_bar is not None:
                            self.progress_bar.unpause()

                    if self.logging_config.log_every and self.step_num % self.logging_config.log_every == 0:
                        with self.timer('log_to_tensorboard'):
                            # log to tensorboard
                            if self.accelerator.is_main_process:
                                if self.writer is not None:
                                    if loss_dict is not None:
                                        for key, value in loss_dict.items():
                                            self.writer.add_scalar(f"{key}", value, self.step_num)
                                        self.writer.add_scalar(f"lr", learning_rate, self.step_num)

                        if self.accelerator.is_main_process:
                            # log to logger
                            self.logger.log({
                                'learning_rate': learning_rate,
                            })
                            if loss_dict is not None:
                                for key, value in loss_dict.items():
                                    self.logger.log({
                                        key if key.startswith('lr_') else f'loss/{key}': value,
                                    })
                            if self.additional_logs is not None:
                                for key, value in self.additional_logs.items():
                                    self.logger.log({
                                        key: value,
                                    })
                                self.additional_logs = {}
                    elif self.logging_config.log_every is None:
                        if self.accelerator.is_main_process:
                            # log every step
                            self.logger.log({
                                'learning_rate': learning_rate,
                            })
                            for key, value in (loss_dict or {}).items():
                                self.logger.log({
                                    key if key.startswith('lr_') else f'loss/{key}': value,
                                })
                            if self.additional_logs is not None:
                                for key, value in self.additional_logs.items():
                                    self.logger.log({
                                        key: value,
                                    })
                                self.additional_logs = {}


                    if self.performance_log_every > 0 and self.step_num % self.performance_log_every == 0:
                        # print the timers and clear them
                        self.timer.print()
                        self.timer.reset()
                
                # commit log
                if self.accelerator.is_main_process:
                    with self.timer('commit_logger'):
                        if self.loss_report_rows is not None:
                            if not step_failed and loss_dict is not None:
                                self.logger.log_training_examples(self.loss_report_rows)
                            self.loss_report_rows = None
                        self.logger.commit(step=self.step_num)

                # sets progress bar to match our step (step is complete, so completed count is step + 1)
                if self.progress_bar is not None:
                    self.progress_bar.update(step + 1 - self.progress_bar.n)

                #############################
                # End of step
                #############################

                # update various steps
                self.step_num = step + 1
                self._resume_next_step = None
                self.grad_accumulation_step += 1
                self.end_step_hook()

                if (self.loss_watch is not None
                        and self.step_num % self._adaptive_lr_window_steps == 0):
                    window_idx = self.step_num // self._adaptive_lr_window_steps
                    self.loss_watch.epoch_boundary(window_idx)
                    # Replaying a peer reset must precede multiplier writes, so
                    # this boundary does not retain the pre-caption throttle.
                    self._recaption_on_window()
                    # stats-only mode: epoch_boundary still ran (printing verdicts), but we do NOT
                    # write any multiplier — training stays identical to the feature being off.
                    if not getattr(self.train_config, 'per_image_adaptive_lr_stats_only', False):
                        for ds in get_dataloader_datasets(dataloader):
                            for file_item in retain_mutable_items(getattr(ds, 'file_list', [])):
                                file_item.loss_multiplier = self.loss_watch.multiplier(file_item.path)
                    self._log_adaptive_lr_window(window_idx, dataloader)
                self._recaption_poll()

        self._recaption_close()

        ###################################################################
        # Flush an incomplete accumulation window at the configured run tail.
        # No input is replayed; SDTrainer consumes the gradients already
        # collected and advances the update clock only if they are eligible.
        if getattr(self, "_optimizer_window_active", False):
            self.is_grad_accumulation_step = False
            self.hook_train_loop([])

    def push_to_hub(
    self,
    repo_id: str,
    private: bool = False,
    ):  
        if not self.accelerator.is_main_process:
            return
        readme_content = self._generate_readme(repo_id)
        readme_path = os.path.join(self.save_root, "README.md")
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write(readme_content)
        
        api = HfApi()

        api.create_repo(
            repo_id,
            private=private,
            exist_ok=True
        )

        api.upload_folder(
            repo_id=repo_id,
            folder_path=self.save_root,
            ignore_patterns=["*.yaml", "*.pt"],
            repo_type="model",
        )


    def _generate_readme(self, repo_id: str) -> str:
        """Generates the content of the README.md file."""

        # Gather model info
        base_model = self.model_config.name_or_path
        instance_prompt = self.trigger_word if hasattr(self, "trigger_word") else None
        if base_model == "black-forest-labs/FLUX.1-schnell":
            license = "apache-2.0"
        elif base_model == "black-forest-labs/FLUX.1-dev":
            license = "other"
            license_name = "flux-1-dev-non-commercial-license"
            license_link = "https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md"
        else:
            license = "creativeml-openrail-m"
        tags = [
            "text-to-image",
        ]
        if self.model_config.is_xl:
            tags.append("stable-diffusion-xl")
        if self.model_config.is_flux:
            tags.append("flux")
        if self.model_config.is_lumina2:
            tags.append("lumina2")
        if self.model_config.is_v3:
            tags.append("sd3")
        if self.network_config:
            tags.extend(
                [
                    "lora",
                    "diffusers",
                    "template:sd-lora",
                    "ai-toolkit",
                ]
            )

        # Generate the widget section
        widgets = []
        sample_image_paths = []
        samples_dir = os.path.join(self.save_root, "samples")
        if os.path.isdir(samples_dir):
            for filename in os.listdir(samples_dir):
                #The filenames are structured as 1724085406830__00000500_0.jpg
                #So here we capture the 2nd part (steps) and 3rd (index the matches the prompt)
                match = re.search(r"__(\d+)_(\d+)\.jpg$", filename)
                if match:
                    steps, index = int(match.group(1)), int(match.group(2))
                    #Here we only care about uploading the latest samples, the match with the # of steps
                    if steps == self.train_config.steps:
                        sample_image_paths.append((index, f"samples/{filename}"))

            # Sort by numeric index
            sample_image_paths.sort(key=lambda x: x[0])

            # Create widgets matching prompt with the index 
            for i, prompt in enumerate(self.sample_config.prompts):
                if i < len(sample_image_paths):
                    # Associate prompts with sample image paths based on the extracted index
                    _, image_path = sample_image_paths[i]
                    widgets.append(
                        {
                            "text": prompt,
                            "output": {
                                "url": image_path
                            },
                        }
                    )
        dtype = "torch.bfloat16" if self.model_config.is_flux else "torch.float16"
        # the final checkpoint carries the _ema tag when EMA is enabled
        ema_tag = '_ema' if self.ema is not None else ''
        final_ckpt_name = f'{self.job.name}{ema_tag}.safetensors'
        # Construct the README content
        readme_content = f"""---
tags:
{yaml.dump(tags, indent=4).strip()}
{"widget:" if os.path.isdir(samples_dir) else ""}
{yaml.dump(widgets, indent=4).strip() if widgets else ""}
base_model: {base_model}
{"instance_prompt: " + instance_prompt if instance_prompt else ""}
license: {license}
{'license_name: ' + license_name if license == "other" else ""}
{'license_link: ' + license_link if license == "other" else ""}
---

# {self.job.name}
Model trained with [AI Toolkit by Ostris](https://github.com/ostris/ai-toolkit)
<Gallery />

## Trigger words

{"You should use `" + instance_prompt + "` to trigger the image generation." if instance_prompt else "No trigger words defined."}

## Download model and use it with ComfyUI, AUTOMATIC1111, SD.Next, Invoke AI, etc.

Weights for this model are available in Safetensors format.

[Download](/{repo_id}/tree/main) them in the Files & versions tab.

## Use it with the [🧨 diffusers library](https://github.com/huggingface/diffusers)

```py
from diffusers import AutoPipelineForText2Image
import torch

pipeline = AutoPipelineForText2Image.from_pretrained('{base_model}', torch_dtype={dtype}).to('cuda')
pipeline.load_lora_weights('{repo_id}', weight_name='{final_ckpt_name}')
image = pipeline('{instance_prompt if not widgets else self.sample_config.prompts[0]}').images[0]
image.save("my_image.png")
```

For more details, including weighting, merging and fusing LoRAs, check the [documentation on loading LoRAs in diffusers](https://huggingface.co/docs/diffusers/main/en/using-diffusers/loading_adapters)

"""
        return readme_content
