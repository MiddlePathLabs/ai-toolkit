import hashlib
import json
import os
import random
from collections import OrderedDict
from typing import Union, Literal, List, Optional, Dict

import numpy as np
from diffusers import T2IAdapter, AutoencoderTiny, ControlNetModel

import torch.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader, ConcatDataset

from toolkit import train_tools
from toolkit.basic import value_map, adain, get_mean_std
from toolkit.clip_vision_adapter import ClipVisionAdapter
from toolkit.config_modules import GenerateImageConfig, DepthConsistencyConfig, NormalIDConfig, BodyProportionConfig, FaceIDConfig, SubjectMaskConfig, BodyShapeConfig, VAEAnchorConfig, ShareConfig
from toolkit.lazy_file_list import retain_mutable_items
from toolkit.data_loader import get_dataloader_datasets
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO, FileItemDTO
from toolkit.dto import DTO
from toolkit.guidance import get_targeted_guidance_loss, get_guidance_loss, GuidanceType
from toolkit.image_utils import show_tensors, show_latents
from toolkit.ip_adapter import IPAdapter
from toolkit.custom_adapter import CustomAdapter
from toolkit.memory_management import sync_grad_transfers
from toolkit.print import print_acc, print_event
from toolkit.optimizer_runtime import (
    uses_adaptive_lr_step_scale,
    materialize_private_gradients,
    clear_optimizer_gradients,
    prepare_optimizer_step,
    optimizer_step_was_skipped,
    window_sample_coefficients,
)
from toolkit.identity_isolation_training import (
    dop_selected,
    isolation_batch_category,
    preservation_mse,
    validate_isolation_training,
)
from toolkit.h3_audio_only import is_audio_only_batch
from toolkit.h3_dopsd import (
    decomposed_teacher_loss,
    dopsd_teacher_wanted,
    teacher_step_conditioned,
    load_chosen_other_photo,
    unweighted_errors,
)
from toolkit.prompt_utils import PromptEmbeds, concat_prompt_embeds
from toolkit.dop_triggers import dop_caption, dop_classes
from extensions_built_in.sd_trainer.metric_buffer import MetricBuffer
from toolkit.reference_adapter import ReferenceAdapter
from toolkit.stable_diffusion_model import StableDiffusion, BlankNetwork
from toolkit.train_tools import get_torch_dtype, apply_snr_weight, add_all_snr_to_noise_scheduler, \
    apply_learnable_snr_gos, LearnableSNRGamma
import gc
import torch
from jobs.process import BaseSDTrainProcess
from torchvision import transforms
from diffusers import EMAModel
import math
from toolkit.train_tools import precondition_model_outputs_flow_match
from toolkit.trigger_tokens import replace_trigger_tokens
from toolkit.models.diffusion_feature_extraction import DiffusionFeatureExtractor, load_dfe
from toolkit.util.losses import wavelet_loss, stepped_loss, band_loss
import torch.nn.functional as F
from toolkit.token_thinning import apply_keep_weight, plan_background_keep, preservation_mse_kept, step_generator
from toolkit.unloader import unload_text_encoder
from PIL import Image
from torchvision.transforms import functional as TF
from toolkit.basic import flush


adapter_transforms = transforms.Compose([
    transforms.ToTensor(),
])


def depth_active_for_dataset(
    depth_consistency_config: Optional[DepthConsistencyConfig],
    dataset_config,
) -> bool:
    """Return whether one dataset needs Phase 2 depth processing.

    A dataset override wins when present; otherwise it inherits the process
    loss weight. ``preview_only`` is process-wide and still needs matched GT
    depth for every dataset even though it contributes no anchor loss.
    """
    if depth_consistency_config is not None and bool(
        getattr(depth_consistency_config, 'preview_only', False)
    ):
        return True
    dataset_weight = getattr(dataset_config, 'depth_loss_weight', None)
    if dataset_weight is None:
        dataset_weight = (
            depth_consistency_config.loss_weight
            if depth_consistency_config is not None
            else 0.0
        )
    return float(dataset_weight or 0.0) > 0.0


def _preflight_qwen_differentiable_decode(
    anchor_label: str,
    dataset_noun: str,
    disable_hint: str,
    arch: Optional[str],
    low_vram: bool,
    dataset_configs: List,
    active_for_dataset,
    decode_pixel_limit: Optional[int],
    max_active_bucket_pixels: Optional[int],
) -> None:
    """Qwen-Image 2.1 fail-closed guards shared by every aux-anchor preflight.

    The Qwen-Image 2.1 VAE decodes tiles above its differentiable pixel limit
    and always under ``low_vram``; tiled decode cannot carry the aux anchors'
    decode gradient (``_decode_rgba`` raises mid-step). Preflight rejects
    those configurations up front -- against the exact bucket geometry when
    the loaders have built buckets, else the dataset resolution fallback.
    ``active_for_dataset`` must be the weight-based, reg-exempt predicate: reg
    rows never reach the differentiable decode (every live anchor loss skips
    them), and a positive weight overridden to zero on every non-reg dataset
    never decodes either -- so when no dataset is effectively active the
    guard is fully inert, including the low_vram rejection.
    """
    if arch != 'qwen_image_2':
        return
    if not any(active_for_dataset(dc) for dc in dataset_configs):
        return
    if low_vram:
        raise ValueError(
            f'{anchor_label} for Qwen-Image 2.1 requires model.low_vram: false '
            '(low_vram forces tiled VAE decode, which cannot carry the '
            "anchor's gradient)."
        )
    if decode_pixel_limit is None:
        return
    if max_active_bucket_pixels is not None:
        if max_active_bucket_pixels > decode_pixel_limit:
            raise ValueError(
                f'{anchor_label} for Qwen-Image 2.1 requires an untiled '
                f'differentiable decode, but a {dataset_noun} dataset has a '
                f'{max_active_bucket_pixels}-pixel bucket, above the '
                f'{decode_pixel_limit}-pixel tile threshold. Lower the '
                'dataset resolution (buckets at 1024x1024 or below stay '
                'untiled) or disable the anchor on that dataset '
                f'({disable_hint}).'
            )
        return
    for dc in dataset_configs:
        if not active_for_dataset(dc):
            continue
        # resolution may be a single int or a bucket-resolution list; the
        # largest entry governs the tile threshold
        raw_resolution = getattr(dc, 'resolution', 0) or 0
        if isinstance(raw_resolution, (list, tuple)):
            entries = [int(v) for v in raw_resolution if int(v) > 0]
            resolution = max(entries) if entries else 0
        else:
            resolution = int(raw_resolution)
        if resolution > 0 and resolution * resolution > decode_pixel_limit:
            raise ValueError(
                f'{anchor_label} for Qwen-Image 2.1 requires an untiled '
                f'differentiable decode, but a {dataset_noun} dataset runs '
                f'at resolution {resolution}, above the '
                f'{decode_pixel_limit}-pixel tile threshold. Lower the '
                'resolution (1024 or below stays untiled) or disable the '
                f'anchor on that dataset ({disable_hint}).'
            )


def preflight_depth_consistency(
    depth_consistency_config: Optional[DepthConsistencyConfig],
    dataset_configs: List,
    arch: Optional[str],
    low_vram: bool,
    decode_pixel_limit: Optional[int] = None,
    max_active_bucket_pixels: Optional[int] = None,
) -> Optional[DepthConsistencyConfig]:
    """Resolve the effective depth-consistency config and run backend preflight.

    Returns the config to use for training (possibly a disabled default built
    from a dataset-only activation), or ``None`` when depth is inactive. A
    dataset-only activation (``depth_loss_weight > 0`` with no process object)
    builds ``DepthConsistencyConfig(loss_weight=0.0, mask_source='none')`` so
    YAML/API jobs follow the same contract as migrated UI jobs.

    Raises ``ValueError`` when depth is active and:
      - ``arch == 'krea2'`` with ``low_vram`` true (tiled decode inside the
        autograd graph is unsupported), or
      - ``mask_source`` is not ``'none'`` (Phase 3 auto-masking is not ported), or
      - any depth-active dataset (``depth_loss_weight > 0``) uses
        ``random_crop`` / ``random_scale`` / a non-empty ``augments`` list (the
        GT depth cache requires the same deterministic bucket transform as the
        training tensor).

    Inert when depth is not configured and no dataset is depth-active.
    """
    _dataset_depth_active = any(
        depth_active_for_dataset(depth_consistency_config, dc)
        for dc in dataset_configs
    )

    config = depth_consistency_config
    if config is None and _dataset_depth_active:
        config = DepthConsistencyConfig(loss_weight=0.0, mask_source='none')

    if config is None:
        return None

    _depth_active = (
        config.loss_weight > 0
        or bool(getattr(config, 'preview_only', False))
        or _dataset_depth_active
    )

    if not _depth_active:
        return config

    if arch == 'krea2' and low_vram:
        raise ValueError('Depth consistency for Krea 2 requires model.low_vram: false.')
    # mask_source subject|body is now allowed (Phase 3 auto-masking). The
    # cross-check that subject_mask is actually enabled runs in
    # hook_before_train_loop where both configs are visible; the depth loss
    # gracefully degrades to full-image when a sample lacks its mask.

    for dc in dataset_configs:
        if not depth_active_for_dataset(config, dc):
            continue
        if getattr(dc, 'random_crop', False) or getattr(dc, 'random_scale', False):
            raise ValueError(
                "Depth-active datasets cannot use random_crop or random_scale in "
                "Phase 2; the GT depth cache requires deterministic bucket "
                "transforms (set random_crop: false and random_scale: false)."
            )
        _augments = getattr(dc, 'augments', None) or []
        if len(_augments) > 0:
                raise ValueError(
                    "Depth-active datasets cannot use a non-empty augments list in "
                    "Phase 2; the GT depth cache requires deterministic bucket "
                    f"transforms (remove augments, got {_augments!r})."
                )

    # Qwen-Image 2.1 tiled-decode guards: only when depth actually decodes
    # under gradient. preview_only forces every sample onto the no-grad
    # preview path (depth_objective is ANDed with `not preview_only`; the
    # preview decode runs under set_grad_enabled(False)), where tiling is a
    # valid path -- so preview-only runs are exempt regardless of weights.
    # Otherwise the helper itself skips configs with no effectively active
    # non-reg dataset (all overrides zero, or reg-only activation).
    if not bool(getattr(config, 'preview_only', False)):
        _preflight_qwen_differentiable_decode(
            'Depth-consistency loss', 'depth', 'depth_loss_weight: 0',
            arch, low_vram, dataset_configs,
            lambda dc: not getattr(dc, 'is_reg', False)
                       and depth_active_for_dataset(config, dc),
            decode_pixel_limit, max_active_bucket_pixels,
        )

    return config


def normal_active_for_dataset(
    normal_config: Optional[NormalIDConfig],
    dataset_config,
) -> bool:
    """Return whether one dataset needs normal-anchor processing.

    A dataset override wins when present; otherwise it inherits the process
    loss weight. ``preview_only`` is process-wide and still needs matched GT
    normals for every dataset even though it contributes no anchor loss.
    """
    if normal_config is not None and bool(getattr(normal_config, 'preview_only', False)):
        return True
    dataset_weight = getattr(dataset_config, 'normal_loss_weight', None)
    if dataset_weight is None:
        dataset_weight = (
            normal_config.loss_weight if normal_config is not None else 0.0
        )
    return float(dataset_weight or 0.0) > 0.0


def preflight_normal_id(
    normal_config: Optional[NormalIDConfig],
    dataset_configs: List,
    arch: Optional[str],
    low_vram: bool,
    decode_pixel_limit: Optional[int] = None,
    max_active_bucket_pixels: Optional[int] = None,
) -> Optional[NormalIDConfig]:
    """Resolve the effective normal-id config. Returns None when normal is off.

    A dataset-only activation (``normal_loss_weight > 0`` with no process
    object) builds ``NormalIDConfig(loss_weight=0.0)`` so YAML/API jobs follow
    the same contract as migrated UI jobs. Normal GT is transform-independent
    (computed from the raw source image), so -- unlike depth -- there is no
    random_crop / random_scale / augments preflight and no VAE round-trip.

    Like depth, the live normal loss decodes x0 through the VAE with grad
    enabled, so Krea 2 with ``low_vram`` true (tiled decode inside the autograd
    graph) is rejected.
    """
    _dataset_normal_active = any(
        normal_active_for_dataset(normal_config, dc) for dc in dataset_configs
    )

    config = normal_config
    if config is None and _dataset_normal_active:
        config = NormalIDConfig(loss_weight=0.0)

    if config is None:
        return None

    _normal_active = (
        config.loss_weight > 0
        or bool(getattr(config, 'preview_only', False))
        or _dataset_normal_active
    )
    if not _normal_active:
        return config

    if arch == 'krea2' and low_vram:
        raise ValueError('Normal-anchor loss for Krea 2 requires model.low_vram: false.')

    # Qwen-Image 2.1 tiled-decode guards: preview-only runs decode without
    # grad (set_grad_enabled(False)), where tiling is valid -- exempt. The
    # helper skips configs with no effectively active non-reg dataset.
    if not bool(getattr(config, 'preview_only', False)):
        _preflight_qwen_differentiable_decode(
            'Normal-anchor loss', 'normal', 'normal_loss_weight: 0',
            arch, low_vram, dataset_configs,
            lambda dc: not getattr(dc, 'is_reg', False)
                       and normal_active_for_dataset(config, dc),
            decode_pixel_limit, max_active_bucket_pixels,
        )

    return config


def body_proportion_active_for_dataset(
    body_proportion_config: Optional[BodyProportionConfig],
    dataset_config,
) -> bool:
    """Return whether one dataset needs body-proportion processing."""
    dataset_weight = getattr(dataset_config, 'body_proportion_loss_weight', None)
    if dataset_weight is None:
        dataset_weight = (
            body_proportion_config.loss_weight
            if body_proportion_config is not None
            else 0.0
        )
    return float(dataset_weight or 0.0) > 0.0


def preflight_body_proportion(
    body_proportion_config: Optional[BodyProportionConfig],
    dataset_configs: List,
    arch: Optional[str],
    low_vram: bool,
    decode_pixel_limit: Optional[int] = None,
    max_active_bucket_pixels: Optional[int] = None,
) -> Optional[BodyProportionConfig]:
    """Resolve the effective body-proportion config. Returns None when inactive.

    A dataset-only activation builds ``BodyProportionConfig(loss_weight=0.0)``.
    Like depth/normal, the live body-proportion loss decodes x0 through the VAE
    under gradient, so Krea 2 with ``low_vram`` true is rejected.
    """
    _dataset_bp_active = any(
        body_proportion_active_for_dataset(body_proportion_config, dc)
        for dc in dataset_configs
    )
    config = body_proportion_config
    if config is None and _dataset_bp_active:
        config = BodyProportionConfig(loss_weight=0.0)
    if config is None:
        return None
    _bp_active = config.loss_weight > 0 or _dataset_bp_active
    if not _bp_active:
        return config
    if arch == 'krea2' and low_vram:
        raise ValueError(
            'Body-proportion loss for Krea 2 requires model.low_vram: false.'
        )
    _preflight_qwen_differentiable_decode(
        'Body-proportion loss', 'body-proportion', 'body_proportion_loss_weight: 0',
        arch, low_vram, dataset_configs,
        lambda dc: not getattr(dc, 'is_reg', False)
                   and body_proportion_active_for_dataset(config, dc),
        decode_pixel_limit, max_active_bucket_pixels,
    )
    return config


def face_identity_active_for_dataset(
    face_id_config: Optional[FaceIDConfig],
    dataset_config,
) -> bool:
    """Return whether one dataset needs face-identity processing."""
    dataset_weight = getattr(dataset_config, 'identity_loss_weight', None)
    if dataset_weight is None:
        dataset_weight = (
            face_id_config.identity_loss_weight if face_id_config is not None else 0.0
        )
    return float(dataset_weight or 0.0) > 0.0


def preflight_face_id(
    face_id_config: Optional[FaceIDConfig],
    dataset_configs: List,
    arch: Optional[str],
    low_vram: bool,
    decode_pixel_limit: Optional[int] = None,
    max_active_bucket_pixels: Optional[int] = None,
) -> Optional[FaceIDConfig]:
    """Resolve the effective face-id config. Returns None when inactive.

    Like the other anchors, the live identity loss decodes x0 through the VAE
    under gradient, so Krea 2 with ``low_vram`` true is rejected. Dep availability
    (insightface/onnx2torch/onnxruntime-gpu) is checked at perceptor load via a
    lazy import, not here, so a missing-dep environment still imports cleanly.
    """
    _dataset_id_active = any(
        face_identity_active_for_dataset(face_id_config, dc) for dc in dataset_configs
    )
    config = face_id_config
    if config is None and _dataset_id_active:
        config = FaceIDConfig(identity_loss_weight=0.0)
    if config is None:
        return None
    _id_active = config.identity_loss_weight > 0 or _dataset_id_active
    if not _id_active:
        return config
    if arch == 'krea2' and low_vram:
        raise ValueError('Face-identity loss for Krea 2 requires model.low_vram: false.')
    _preflight_qwen_differentiable_decode(
        'Face-identity loss', 'face-identity', 'identity_loss_weight: 0',
        arch, low_vram, dataset_configs,
        lambda dc: not getattr(dc, 'is_reg', False)
                   and face_identity_active_for_dataset(config, dc),
        decode_pixel_limit, max_active_bucket_pixels,
    )
    return config


def body_shape_active_for_dataset(
    body_shape_config: Optional[BodyShapeConfig],
    dataset_config,
) -> bool:
    dataset_weight = getattr(dataset_config, 'body_shape_loss_weight', None)
    if dataset_weight is None:
        dataset_weight = (
            body_shape_config.loss_weight if body_shape_config is not None else 0.0
        )
    return float(dataset_weight or 0.0) > 0.0


def preflight_body_shape(
    body_shape_config: Optional[BodyShapeConfig],
    dataset_configs: List,
    arch: Optional[str],
    low_vram: bool,
    decode_pixel_limit: Optional[int] = None,
    max_active_bucket_pixels: Optional[int] = None,
) -> Optional[BodyShapeConfig]:
    _dataset_bs_active = any(
        body_shape_active_for_dataset(body_shape_config, dc) for dc in dataset_configs
    )
    config = body_shape_config
    if config is None and _dataset_bs_active:
        config = BodyShapeConfig(loss_weight=0.0)
    if config is None:
        return None
    _bs_active = config.loss_weight > 0 or _dataset_bs_active
    if not _bs_active:
        return config
    if arch == 'krea2' and low_vram:
        raise ValueError('Body-shape loss for Krea 2 requires model.low_vram: false.')
    _preflight_qwen_differentiable_decode(
        'Body-shape loss', 'body-shape', 'body_shape_loss_weight: 0',
        arch, low_vram, dataset_configs,
        lambda dc: not getattr(dc, 'is_reg', False)
                   and body_shape_active_for_dataset(config, dc),
        decode_pixel_limit, max_active_bucket_pixels,
    )
    return config


def _sm_identity_weights_present(subject_mask_config, datasets) -> bool:
    """True when a subject/others identity loss weight is configured.

    Checks the global SubjectMaskConfig fields AND the per-dataset overrides
    resolved on each file item's dataset_config (pooled datasets resolve
    their per-folder members there, so nested weights are seen too). Either
    source requires subject_identity_dataset to produce identity masks.
    """
    if any(getattr(subject_mask_config, k, None) is not None
           for k in ('subject_person_loss_weight', 'others_person_loss_weight')):
        return True
    return any(
        getattr(getattr(fi, 'dataset_config', None), k, None) is not None
        for dataset in datasets
        for fi in getattr(dataset, 'file_list', [])
        for k in ('subject_person_loss_weight', 'others_person_loss_weight')
    )


def vae_anchor_active_for_dataset(
    vae_anchor_config: Optional[VAEAnchorConfig],
    dataset_config,
) -> bool:
    # reg rows never reach the differentiable decode (the live loss skips
    # them), so a reg dataset can never activate -- or be counted against
    # limits by -- the anchor.
    if getattr(dataset_config, 'is_reg', False):
        return False
    dataset_weight = getattr(dataset_config, 'vae_anchor_loss_weight', None)
    if dataset_weight is None:
        dataset_weight = (
            vae_anchor_config.loss_weight if vae_anchor_config is not None else 0.0
        )
    return float(dataset_weight or 0.0) > 0.0


def enabled_image_only_perceptual_features(trainer) -> List[str]:
    """Names of the enabled perceptual features that only support images.

    Their GT caches ``Image.open`` every file item and their losses assume 4D
    latents; a video item anywhere in the loaders makes them crash or silently
    deactivate. Config/dataset-level predicates only -- safe to call before
    preflight, unlike batch-level gates.
    """
    features: List[str] = []
    smc = getattr(trainer, 'subject_mask_config', None)
    if smc is not None and smc.enabled:
        features.append('subject_mask')
    if trainer._depth_loss_active():
        features.append('depth_consistency')
    if trainer._normal_loss_active():
        features.append('normal')
    if trainer._body_proportion_loss_active():
        features.append('body_proportion')
    if trainer._face_identity_loss_active():
        features.append('face_identity')
    if trainer._body_shape_loss_active():
        features.append('body_shape')
    if trainer._vae_anchor_loss_active():
        features.append('vae_anchor')
    return features


def dataloader_has_video_items(loaders) -> bool:
    from toolkit.data_transfer_object.data_loader import video_extensions
    return any(
        os.path.splitext(str(item.path))[1].lower() in video_extensions
        for loader in loaders
        if loader is not None
        for dataset in get_dataloader_datasets(loader)
        for item in dataset.file_list
    )


def preflight_vae_anchor(
    vae_anchor_config: Optional[VAEAnchorConfig],
    dataset_configs: List,
    arch: Optional[str],
    low_vram: bool,
    decode_pixel_limit: Optional[int] = None,
    max_active_bucket_pixels: Optional[int] = None,
) -> Optional[VAEAnchorConfig]:
    _dataset_va_active = any(
        vae_anchor_active_for_dataset(vae_anchor_config, dc) for dc in dataset_configs
    )
    config = vae_anchor_config
    if config is None and _dataset_va_active:
        config = VAEAnchorConfig(loss_weight=0.0)
    if config is None:
        return None
    _va_active = config.loss_weight > 0 or _dataset_va_active
    if not _va_active:
        return config
    if arch == 'krea2' and low_vram:
        raise ValueError('VAE-anchor loss for Krea 2 requires model.low_vram: false.')
    # Qwen-Image 2.1: the VAE decode tiles above the pixel limit and always
    # under low_vram, and tiled decode cannot carry the anchor's decode
    # gradient -- the live loss needs an untiled one-shot decode.
    # (vae_anchor_active_for_dataset already exempts reg datasets.)
    _preflight_qwen_differentiable_decode(
        'VAE-anchor loss', 'vae-anchor', 'vae_anchor_loss_weight: 0',
        arch, low_vram, dataset_configs,
        lambda dc: vae_anchor_active_for_dataset(config, dc),
        decode_pixel_limit, max_active_bucket_pixels,
    )
    return config


class SDTrainer(BaseSDTrainProcess):
    # hook_train_loop opens the optimizer runtime window, which is where the
    # category_stop anchor scale is applied
    supports_category_anchor = True
    def _completed_update_clock(self) -> int:
        """Clock teacher phases from successful optimizer updates only."""
        return int(getattr(self, "completed_update_id", 0))


    @staticmethod
    def _disable_donated_buffers_if_grad_cosine(config) -> bool:
        """Turn off inductor donated buffers when the grad-cosine runs.

        The diagnostic needs ``autograd.grad(..., retain_graph=True)``, which
        is incompatible with donated buffers: a compiled backward frees its
        inputs, and torch requires ``retain_graph=False`` for those graphs.
        The flag is only read when inductor compiles the backward, so this is
        inert on eager runs. Must run BEFORE model build (first compiled
        forward). Returns True when the flag was flipped.
        """
        try:
            gc_every = int(
                ((config.get('train') or {}).get('gradient_cosine_log_every', 0)) or 0
            )
        except (TypeError, ValueError, AttributeError):
            return False
        if gc_every <= 0:
            return False
        try:
            import torch._functorch.config as functorch_config
            if getattr(functorch_config, 'donated_buffer', False):
                functorch_config.donated_buffer = False
                return True
        except Exception:  # noqa: BLE001 - best-effort, torch-version dependent
            pass
        return False

    def __init__(self, process_id: int, job, config: OrderedDict, **kwargs):
        # Before super().__init__ (model build + any compile wrapping): make
        # compiled backwards retain_graph-compatible when the gradient-cosine
        # diagnostic is enabled. First live DOP-style run fired the
        # "non-empty donated buffers requires retain_graph=False" error on
        # every firing step instead.
        if self._disable_donated_buffers_if_grad_cosine(config):
            print_acc(
                "gradient cosine: inductor donated_buffer disabled "
                "(retain_graph autograd.grad requires it)"
            )
        super().__init__(process_id, job, config, **kwargs)
        self.assistant_adapter: Union['T2IAdapter', 'ControlNetModel', None]
        self.do_prior_prediction = False
        self.do_long_prompts = False
        self.do_guided_loss = False
        self.taesd: Optional[AutoencoderTiny] = None

        self._clip_image_embeds_unconditional: Union[List[str], None] = None
        self.negative_prompt_pool: Union[List[str], None] = None
        self.batch_negative_prompt: Union[List[str], None] = None

        self.is_bfloat = self.train_config.dtype == "bfloat16" or self.train_config.dtype == "bf16"

        self.do_grad_scale = True
        if self.is_fine_tuning and self.is_bfloat:
            self.do_grad_scale = False
        if self.adapter_config is not None:
            if self.adapter_config.train:
                self.do_grad_scale = False

        # if self.train_config.dtype in ["fp16", "float16"]:
        #     # patch the scaler to allow fp16 training
        #     org_unscale_grads = self.scaler._unscale_grads_
        #     def _unscale_grads_replacer(optimizer, inv_scale, found_inf, allow_fp16):
        #         return org_unscale_grads(optimizer, inv_scale, found_inf, True)
        #     self.scaler._unscale_grads_ = _unscale_grads_replacer

        self.cached_blank_embeds: Optional[PromptEmbeds] = None
        self.cached_trigger_embeds: Optional[PromptEmbeds] = None
        self.diff_output_preservation_embeds: Optional[PromptEmbeds] = None
        # fallback class-only embeds for when the text encoder is unloaded and
        # per item DOP embeds were not cached to disk. Keyed by class: a
        # dop_trigger_map can ask for one class per subject
        self.cached_dop_class_embeds: Optional[Dict[str, PromptEmbeds]] = None
        
        self.dfe: Optional[DiffusionFeatureExtractor] = None
        self.unconditional_embeds = None
        
        validate_isolation_training(self)
        if self.train_config.diff_output_preservation:
            # datasets can have their own trigger words, the global one is copied to them if not set
            has_dataset_trigger = any(
                dataset.trigger_word is not None for dataset in self.dataset_configs
            )
            # a trigger -> class map names the triggers itself, so it stands in
            # for trigger_word (multi trigger / Multi Concept jobs)
            has_trigger_map = bool(self.train_config.dop_trigger_map) or any(
                getattr(dataset, 'dop_trigger_map', None) for dataset in self.dataset_configs
            )
            if self.trigger_word is None and not has_dataset_trigger and not has_trigger_map:
                raise ValueError(
                    "diff_output_preservation requires a trigger_word to be set, "
                    "or a dop_trigger_map naming the triggers"
                )
            if self.network_config is None:
                raise ValueError("diff_output_preservation requires a network to be set")
            if self.train_config.train_text_encoder:
                raise ValueError("diff_output_preservation is not supported with train_text_encoder")
        
        if self.train_config.blank_prompt_preservation:
            if self.network_config is None:
                raise ValueError("blank_prompt_preservation requires a network to be set")
        
        self._prior_without_preservation = self.do_prior_prediction or self.train_config.do_prior_divergence
        if self.train_config.blank_prompt_preservation or self.train_config.diff_output_preservation:
            # always do a prior prediction when doing output preservation
            self.do_prior_prediction = True
        
        # store the loss target for a batch so we can use it in a loss
        self._guidance_loss_target_batch: float = 0.0
        if isinstance(self.train_config.guidance_loss_target, (int, float)):
            self._guidance_loss_target_batch = float(self.train_config.guidance_loss_target)
        elif isinstance(self.train_config.guidance_loss_target, list):
            self._guidance_loss_target_batch = float(self.train_config.guidance_loss_target[0])
        else:
            raise ValueError(f"Unknown guidance loss target type {type(self.train_config.guidance_loss_target)}")

        _depth_consistency_raw = self.get_conf('depth_consistency', None)
        if _depth_consistency_raw is not None:
            self.depth_consistency_config: Optional[DepthConsistencyConfig] = DepthConsistencyConfig(
                **_depth_consistency_raw
            )
        else:
            self.depth_consistency_config = None
        # Depth-step counter for preview cadence. Decoupled from raw step
        # parity so previews render on DEPTH steps regardless of preview_every
        # being even/odd (see _depth_preview_due). Reset in hook_before_train_loop.
        self._depth_step_count = 0
        # Gradient-cosine diagnostic (perceptual-fork parity): norms of the
        # depth-only and everything-else-only gradients at the trainable
        # params, plus their cosine. Populated by the dual-grad block in
        # `train_single_accumulation` only when
        # `train_config.gradient_cosine_log_every > 0` and the step matches.
        # Both sides come from autograd.grad (pre-backward), so both are
        # UNSCALED (autograd.grad bypasses the AMP grad scaler); the cosine is
        # exact and the norm ratio is preserved.
        self._last_grad_norm_diffusion: Optional[float] = None
        self._last_grad_norm_depth: Optional[float] = None
        self._last_grad_cos_diff_depth: Optional[float] = None
        # Cross-microbatch aggregate for one optimizer step (mean of the
        # firing microbatches' values; see _log_grad_cosine).
        self._grad_cos_acc: Optional[dict] = None
        # Cadence counter for _grad_cosine_should_fire: number of
        # depth-contributing microbatches seen since trainer start.
        self._grad_cos_depth_count = 0
        # Persistent capture failures (e.g. an unfixable compiled-graph
        # constraint) auto-disable the diagnostic after this many in a row
        # so it logs ONE loud line instead of spamming every firing step.
        self._grad_cos_fail_streak = 0
        self._grad_cos_disabled_by_failures = False
        # One-time notices: "nothing to compare" and "counterfactual side".
        self._grad_cos_degenerate_noted = False
        self._grad_cos_cf_noted = False
        # Set by `calculate_loss` to the depth-applied loss tensor (pre-detach)
        # whenever the depth loss contributes a graph this microbatch; reset to
        # None every microbatch. Read by the dual-grad block.
        self._dc_applied_for_grad = None
        # Set by `calculate_loss` on a pure depth step (every sample's
        # diffusion term masked by loss_split alternation) to the UNMASKED
        # diffusion mean, display-only: the gradient-cosine block
        # differentiates it as the counterfactual diffusion side.
        self._diff_counterfactual_for_grad = None
        # True on a microbatch whose returned loss saturated max_loss (the
        # scalar clamp zeroes the optimizer gradient, so the gradient-cosine
        # diagnostic must not fire — see calculate_loss).
        self._last_loss_clamped = False

        _normal_raw = self.get_conf('normal_id', None)
        if _normal_raw is not None:
            self.normal_config: Optional[NormalIDConfig] = NormalIDConfig(**_normal_raw)
        else:
            self.normal_config = None
        # Normal-step counter for preview cadence (mirrors _depth_step_count).
        self._normal_step_count = 0
        # Normal-anchor diagnostics (flushed into loss_dict when present).
        self._last_normal_loss: Optional[float] = None
        self._last_normal_loss_applied: Optional[float] = None
        self._last_normal_cos: Optional[float] = None

        _body_proportion_raw = self.get_conf('body_proportion', None)
        if _body_proportion_raw is not None:
            self.body_proportion_config: Optional[BodyProportionConfig] = BodyProportionConfig(
                **_body_proportion_raw
            )
        else:
            self.body_proportion_config = None
        # Body-proportion diagnostics (flushed into loss_dict when present).
        self._last_body_proportion_loss: Optional[float] = None
        self._last_body_proportion_loss_applied: Optional[float] = None

        _face_id_raw = self.get_conf('face_id', None)
        if _face_id_raw is not None:
            self.face_id_config: Optional[FaceIDConfig] = FaceIDConfig(**_face_id_raw)
        else:
            self.face_id_config = None
        # Face-identity diagnostics (flushed into loss_dict when present).
        self._last_identity_loss: Optional[float] = None
        self._last_identity_loss_applied: Optional[float] = None
        self._last_id_sim: Optional[float] = None
        self._last_id_clean_target: Optional[float] = None
        self._last_id_clean_delta: Optional[float] = None
        # id_sim t-bins accumulate across microbatches; flushed per optimizer
        # step in hook_train_loop (see _canonical_telemetry_payload).
        self._id_sim_bins: dict = {}
        self._depth_loss_bins: dict = {}
        self._bsh_sim_bins: dict = {}
        self._diffusion_loss_bins: dict = {}
        # GA-safe scalar means for the canonical payload (display-only).
        self._metric_buffer = MetricBuffer()

        _subject_mask_raw = self.get_conf('subject_mask', None)
        if _subject_mask_raw is not None:
            self.subject_mask_config: Optional[SubjectMaskConfig] = SubjectMaskConfig(**_subject_mask_raw)
        else:
            self.subject_mask_config = None

        # second-GPU companion (toolkit/companion.py): on the lead a
        # `companion` block; on the companion process a `companion_worker`
        # block written by the lead
        from toolkit.companion import CompanionConfig, CompanionWorkerConfig, lead_share_block, start_lead_watchdog

        _companion_raw = self.get_conf('companion', None)
        if _companion_raw:
            _companion_cfg = CompanionConfig(**_companion_raw)
            self._companion_cfg = _companion_cfg if _companion_cfg.enabled else None
            _visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
            if (self._companion_cfg is not None and _visible
                    and self._companion_cfg.gpu in [v.strip() for v in _visible.split(',')]):
                # fail before the model loads, not after
                raise ValueError(
                    f"companion.gpu {self._companion_cfg.gpu} is the GPU this job trains on; "
                    f"pick a different Second GPU"
                )
            # also before the model loads: a companion that would have to hold
            # the text encoder on a card too small for it
            from toolkit.companion import check_companion_text_encoder_fit
            check_companion_text_encoder_fit(
                self._companion_cfg,
                self.model_config.arch,
                bool(self.train_config.cache_text_embeddings),
                bool(self.train_config.train_text_encoder),
            )
        _worker_raw = self.get_conf('companion_worker', None)
        if _worker_raw:
            self._companion_worker = CompanionWorkerConfig(**_worker_raw)
            start_lead_watchdog(self._companion_worker.lead_pid, log=print_event)
        if self._companion_cfg is not None and self._companion_cfg.trains:
            _manual_share = self.get_conf('share', None) or {}
            if _manual_share.get('enabled'):
                raise ValueError(
                    "companion helper mode starts its own training share; remove the manual "
                    "`share` block (or set companion.mode to 'off' or 'previews')"
                )
            self.config['share'] = lead_share_block(self._companion_cfg, self.save_root)

        _share_raw = self.get_conf('share', None)
        if _share_raw is not None:
            self.share_config: Optional[ShareConfig] = ShareConfig(**_share_raw)
        else:
            self.share_config = None
        if self.share_config is not None and self.share_config.enabled:
            from toolkit.training_share import validate_share_setup

            validate_share_setup(self.share_config, self.train_config, self.datasets_reg is not None)
            _renders_for_lead = self._companion_worker is not None and self._companion_worker.renders
            if self.share_config.role == 'helper' and not _renders_for_lead:
                # the helper's samples would come from a half-trained trajectory;
                # only the lead's checkpoints and samples are the run's artifacts
                # (a helper_previews companion renders the LEAD's weights, from
                # the preview queue, so it keeps its sample prompt cache)
                if not self.train_config.disable_sampling:
                    self.train_config.disable_sampling = True
                    print_event("[share] helper role: sampling disabled")

        _body_shape_raw = self.get_conf('body_shape', None)
        if _body_shape_raw is not None:
            self.body_shape_config: Optional[BodyShapeConfig] = BodyShapeConfig(**_body_shape_raw)
        else:
            self.body_shape_config = None
        self._last_body_shape_loss: Optional[float] = None
        self._last_body_shape_loss_applied: Optional[float] = None
        self._last_body_shape_cos: Optional[float] = None

        _vae_anchor_raw = self.get_conf('vae_anchor', None)
        if _vae_anchor_raw is not None:
            self.vae_anchor_config: Optional[VAEAnchorConfig] = VAEAnchorConfig(**_vae_anchor_raw)
        else:
            self.vae_anchor_config = None
        self._last_vae_anchor_loss: Optional[float] = None
        self._last_vae_anchor_loss_applied: Optional[float] = None

    def before_model_load(self):
        pass

    def get_batch_target_size(self, batch: 'DataLoaderBatchDTO'):
        # (width, height) of the bucket the batch was cropped to; what the noisy
        # latents will be, so reference sizing can match it
        item = batch.file_items[0]
        width = getattr(item, 'crop_width', None)
        height = getattr(item, 'crop_height', None)
        if width is None or height is None:
            return None
        return (width, height)

    def get_blank_control_image(self):
        # noise instead of a black image so the fallback does not read as a
        # meaningful (solid black) reference
        control_image = torch.rand((1, 3, 224, 224), device=self.sd.device_torch, dtype=self.sd.torch_dtype)
        if self.sd.has_multiple_control_images:
            control_image = [control_image]
        return control_image

    def encode_static_prompt(self, prompt, **kwargs):
        # static embeds (blank/trigger/uncond/DOP class) are always plain text.
        # Some models (edit models) cannot encode a prompt without control images
        # and raise, only then fall back to a blank control image. Real errors
        # surface on the fallback call.
        try:
            return self.sd.encode_prompt(prompt, **kwargs)
        except Exception:
            return self.sd.encode_prompt(prompt, control_images=self.get_blank_control_image(), **kwargs)

    # ------------------------------------------------------------------
    # Static prompt-embed disk cache (warm-start text-encoder skip)
    # ------------------------------------------------------------------
    def _te_cache_identity(self) -> Optional[str]:
        # models that can pin their TE weights expose te_cache_identity(); without
        # it we don't cache at all rather than key on a weak identity (a TE swap
        # would silently serve stale embeddings)
        fn = getattr(self.sd, 'te_cache_identity', None)
        if not callable(fn):
            return None
        try:
            return str(fn())
        except Exception as e:
            print_acc(f"static-embed cache disabled: te_cache_identity failed: {e}")
            return None

    def _static_embed_cache_path(self, kind: str, prompt: str, extra: str = "") -> Optional[str]:
        identity = self._te_cache_identity()
        if identity is None:
            return None
        key_src = json.dumps(
            {
                "te": identity,
                "model": self.model_config.name_or_path,
                "kind": kind,
                "prompt": prompt,
                "extra": extra,
                "long_prompts": bool(self.do_long_prompts),
            },
            sort_keys=True,
        )
        digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:32]
        try:
            cache_dir = os.path.join(self.save_root, 'static_embeds')
            os.makedirs(cache_dir, exist_ok=True)
            return os.path.join(cache_dir, f"{digest}.pt")
        except Exception:
            return None

    def _load_static_embed(self, path: Optional[str]):
        if path is None or not os.path.exists(path):
            return None
        try:
            # PromptEmbeds.load dispatches on the file's class_name metadata, so
            # this returns the right container (AdvancedPromptEmbeds, Anima, ...)
            return PromptEmbeds.load(path)
        except Exception as e:
            print_acc(f"static-embed cache miss for {path}: {e}")
            return None

    def _save_static_embed(self, path: Optional[str], embeds) -> None:
        if path is None:
            return
        try:
            # clone + cpu so saving never moves the live tensors: PromptEmbeds.to
            # mutates in place, and a CUDA-resident embed would otherwise drag
            # the training copy off the device (AdvancedPromptEmbeds.to copies,
            # but this must be safe for both). safetensors format, same as the
            # dataset caption caches.
            embeds.clone().to('cpu').save(path)
        except Exception as e:
            # a failed cache write only costs a re-encode on the next run
            print_acc(f"static-embed cache write failed for {path}: {e}")
    
    def cache_sample_prompts(self):
        if self.train_config.disable_sampling:
            return
        sample_configs = [self.sample_config]
        if getattr(self, "isolation_config", None) is not None:
            first = getattr(self, "first_sample_config", None)
            if first is not None and first is not self.sample_config:
                sample_configs.append(first)
        sample_items = [
            (config, index)
            for config in sample_configs if config is not None
            for index in range(len(config.samples or []))
        ]
        if sample_items:
            # cache all the samples
            self.sd.sample_prompts_cache = []
            sample_folder = os.path.join(self.save_root, 'samples')
            output_path = os.path.join(sample_folder, 'test.jpg')
            for sample_config, i in sample_items:
                sample_item = sample_config.samples[i]
                prompt = sample_config.prompts[i]
                if self.trigger_word is not None:
                    prompt = self.sd.inject_trigger_into_prompt(
                        prompt, self.trigger_word, add_if_not_present=False
                    )
                if getattr(self, "isolation_config", None) is not None:
                    prompt = self.isolation_config.training_caption(prompt)

                # needed so we can autoparse the prompt to handle flags
                gen_img_config = GenerateImageConfig(
                    prompt=prompt, # it will autoparse the prompt
                    width=sample_item.width,
                    height=sample_item.height,
                    negative_prompt=sample_item.neg,
                    output_path=output_path,
                    num_frames=sample_item.num_frames,
                    ctrl_img=sample_item.ctrl_img,
                    ctrl_img_1=sample_item.ctrl_img_1,
                    ctrl_img_2=sample_item.ctrl_img_2,
                    ctrl_img_3=sample_item.ctrl_img_3,
                )
                
                has_control_images = False
                if gen_img_config.ctrl_img is not None or gen_img_config.ctrl_img_1 is not None or gen_img_config.ctrl_img_2 is not None or gen_img_config.ctrl_img_3 is not None:
                    has_control_images = True
                # see if we need to encode the control images
                if self.sd.encode_control_in_text_embeddings and has_control_images:
                    self.sd.prepare_sample_prompt_context(gen_img_config)
                    
                    video_exts = ['.mp4', '.avi', '.mov', '.webm', '.mkv', '.wmv', '.m4v', '.flv']

                    def _is_ctrl_video(pth):
                        return os.path.splitext(str(pth))[1].lower() in video_exts

                    ctrl_img_list = []
                    
                    if gen_img_config.ctrl_img is not None and _is_ctrl_video(gen_img_config.ctrl_img):
                        # control VIDEO: pass the path through; models with
                        # supports_video_control_images handle it in get_prompt_embeds
                        ctrl_img_list.append(str(gen_img_config.ctrl_img))
                    elif gen_img_config.ctrl_img is not None:
                        ctrl_img = Image.open(gen_img_config.ctrl_img).convert("RGB")
                        # convert to 0 to 1 tensor
                        ctrl_img = (
                            TF.to_tensor(ctrl_img)
                            .unsqueeze(0)
                            .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        )
                        ctrl_img_list.append(ctrl_img)
                    
                    if gen_img_config.ctrl_img_1 is not None and _is_ctrl_video(gen_img_config.ctrl_img_1):
                        # control VIDEO: pass the path through; models with
                        # supports_video_control_images handle it in get_prompt_embeds
                        ctrl_img_list.append(str(gen_img_config.ctrl_img_1))
                    elif gen_img_config.ctrl_img_1 is not None:
                        ctrl_img_1 = Image.open(gen_img_config.ctrl_img_1).convert("RGB")
                        # convert to 0 to 1 tensor
                        ctrl_img_1 = (
                            TF.to_tensor(ctrl_img_1)
                            .unsqueeze(0)
                            .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        )
                        ctrl_img_list.append(ctrl_img_1)
                    if gen_img_config.ctrl_img_2 is not None and _is_ctrl_video(gen_img_config.ctrl_img_2):
                        # control VIDEO: pass the path through; models with
                        # supports_video_control_images handle it in get_prompt_embeds
                        ctrl_img_list.append(str(gen_img_config.ctrl_img_2))
                    elif gen_img_config.ctrl_img_2 is not None:
                        ctrl_img_2 = Image.open(gen_img_config.ctrl_img_2).convert("RGB")
                        # convert to 0 to 1 tensor
                        ctrl_img_2 = (
                            TF.to_tensor(ctrl_img_2)
                            .unsqueeze(0)
                            .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        )
                        ctrl_img_list.append(ctrl_img_2)
                    if gen_img_config.ctrl_img_3 is not None and _is_ctrl_video(gen_img_config.ctrl_img_3):
                        # control VIDEO: pass the path through; models with
                        # supports_video_control_images handle it in get_prompt_embeds
                        ctrl_img_list.append(str(gen_img_config.ctrl_img_3))
                    elif gen_img_config.ctrl_img_3 is not None:
                        ctrl_img_3 = Image.open(gen_img_config.ctrl_img_3).convert("RGB")
                        # convert to 0 to 1 tensor
                        ctrl_img_3 = (
                            TF.to_tensor(ctrl_img_3)
                            .unsqueeze(0)
                            .to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        )
                        ctrl_img_list.append(ctrl_img_3)
                    
                    if self.sd.has_multiple_control_images:
                        ctrl_img = ctrl_img_list
                    else:
                        ctrl_img = ctrl_img_list[0] if len(ctrl_img_list) > 0 else None
                    
                    
                    target_size = (gen_img_config.width, gen_img_config.height)
                    positive = self.sd.encode_prompt(
                        gen_img_config.prompt,
                        control_images=ctrl_img,
                        target_size=target_size,
                    ).to('cpu')
                    negative = self.sd.encode_prompt(
                        gen_img_config.negative_prompt,
                        control_images=ctrl_img if self.sd.encode_control_in_negative_prompt else None,
                        target_size=target_size,
                    ).to('cpu')
                else:
                    # plain text prompts: serve from the static-embed cache when
                    # possible so a warm start never needs the text encoder.
                    # pos and neg are independent encodes, keyed separately.
                    pos_path = self._static_embed_cache_path(
                        'sample_pos', gen_img_config.prompt,
                    )
                    neg_path = self._static_embed_cache_path(
                        'sample_neg', str(gen_img_config.negative_prompt),
                    )
                    positive = self._load_static_embed(pos_path)
                    if positive is None:
                        positive = self.sd.encode_prompt(gen_img_config.prompt).to('cpu')
                        self._save_static_embed(pos_path, positive)
                    negative = self._load_static_embed(neg_path)
                    if negative is None:
                        negative = self.sd.encode_prompt(gen_img_config.negative_prompt).to('cpu')
                        self._save_static_embed(neg_path, negative)
                
                self.sd.sample_prompts_cache.append({
                    'conditional': positive,
                    'unconditional': negative
                })
        
        if getattr(self, "isolation_config", None) is not None and len(sample_configs) > 1:
            count = len(self.sample_config.samples or [])
            self._isolation_first_sample_cache = self.sd.sample_prompts_cache[count:]
            self.sd.sample_prompts_cache = self.sd.sample_prompts_cache[:count]

    def before_dataset_load(self):
        self.assistant_adapter = None
        # get adapter assistant if one is set
        if self.train_config.adapter_assist_name_or_path is not None:
            adapter_path = self.train_config.adapter_assist_name_or_path

            if self.train_config.adapter_assist_type == "t2i":
                # dont name this adapter since we are not training it
                self.assistant_adapter = T2IAdapter.from_pretrained(
                    adapter_path, torch_dtype=get_torch_dtype(self.train_config.dtype)
                ).to(self.device_torch)
            elif self.train_config.adapter_assist_type == "control_net":
                self.assistant_adapter = ControlNetModel.from_pretrained(
                    adapter_path, torch_dtype=get_torch_dtype(self.train_config.dtype)
                ).to(self.device_torch, dtype=get_torch_dtype(self.train_config.dtype))
            else:
                raise ValueError(f"Unknown adapter assist type {self.train_config.adapter_assist_type}")

            self.assistant_adapter.eval()
            self.assistant_adapter.requires_grad_(False)
            flush()
        if self.train_config.train_turbo and self.train_config.show_turbo_outputs:
            if self.model_config.is_xl:
                self.taesd = AutoencoderTiny.from_pretrained("madebyollin/taesdxl",
                                                             torch_dtype=get_torch_dtype(self.train_config.dtype))
            else:
                self.taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd",
                                                             torch_dtype=get_torch_dtype(self.train_config.dtype))
            self.taesd.to(dtype=get_torch_dtype(self.train_config.dtype), device=self.device_torch)
            self.taesd.eval()
            self.taesd.requires_grad_(False)

    # ------------------------------------------------------------------
    # Depth-consistency GT caching (Task 5a)
    # ------------------------------------------------------------------

    def _depth_should_cache(self) -> bool:
        """True when depth is active and the GT caching pass should run.

        Mirrors the activity test in ``preflight_depth_consistency`` so the
        pass stays fully inert (no DA2 import, no perceptor load, no
        file-item stamping) whenever depth is off.
        """
        cfg = self.depth_consistency_config
        if cfg is None:
            return False
        ds_depth = any(
            depth_active_for_dataset(cfg, dc)
            for dc in self.dataset_configs
        )
        return (
            cfg.loss_weight > 0
            or bool(getattr(cfg, 'preview_only', False))
            or ds_depth
        )

    def _depth_vae_id(self) -> str:
        """Stable VAE identity for the cache fingerprint.

        VAE class fully-qualified name + ``vae.config._name_or_path``, falling
        back to ``model.model_kwargs.vae_path``. Changing the VAE forces a
        cache miss because the round-trip pixels change.
        """
        vae = self.sd.vae
        class_fqn = f"{type(vae).__module__}.{type(vae).__name__}"
        vae_cfg = getattr(vae, 'config', None)
        name_or_path = getattr(vae_cfg, '_name_or_path', None)
        if name_or_path:
            return f"{class_fqn}:{name_or_path}"
        model_kwargs = getattr(self.model_config, 'model_kwargs', None)
        vae_path = getattr(model_kwargs, 'vae_path', None) if model_kwargs else None
        if vae_path:
            return f"{class_fqn}:{vae_path}"
        return class_fqn

    def _depth_vae_roundtrip(self, arr: torch.Tensor) -> torch.Tensor:
        """[0,1] pixels ``(1,3,H,W)`` -> VAE encode -> decode -> [0,1] pixels.

        Arch-agnostic: every target diffusion model implements
        ``encode_images`` / ``decode_latents``, each handling its own
        scaling/shift (or ``latents_mean``/``latents_std``) and 5D-frame
        logic internally. The cached GT depth is taken from these round-trip
        pixels so the live depth loss has a VAE-matched target. A direct
        ``vae.encode`` with a scalar ``scaling_factor`` is intentionally
        avoided -- it mis-normalizes AutoencoderKL / Qwen VAEs.
        """
        vae_dtype = self.sd.vae_torch_dtype
        pixels_m1 = (arr * 2.0 - 1.0).to(vae_dtype)
        # VAE residency guard: no-op when resident, protects the cached-latents
        # VAE-offload case (sec. 2.1).
        if next(self.sd.vae.parameters()).device != self.device_torch:
            self.sd.vae.to(self.device_torch)
        latents = self.sd.encode_images(
            [image for image in pixels_m1],
            device=self.device_torch,
            dtype=vae_dtype,
        )
        decoded = self.sd.decode_latents(
            latents,
            device=self.device_torch,
            dtype=vae_dtype,
        )
        return ((decoded.float() + 1.0) * 0.5).clamp(0, 1)

    def _load_depth_perceptor(self):
        """Lazily load the frozen DA2 perceptor; cached on the trainer.

        ``DepthAnythingForDepthEstimation`` imports inside the load so simply
        selecting Krea never downloads DA2 -- only enabling depth does.
        """
        if getattr(self, '_depth_perceptor', None) is not None:
            return self._depth_perceptor
        from toolkit.depth_perceptor import DifferentiableDepthEncoder
        cfg = self.depth_consistency_config
        self._depth_perceptor = DifferentiableDepthEncoder(
            model_id=cfg.model_id,
            input_size=int(cfg.input_size),
            device=self.device_torch,
            grad_checkpoint=bool(getattr(cfg, 'grad_checkpoint', True)),
        )
        return self._depth_perceptor

    def _cache_depth_gt_pass(self):
        """Iterate depth-active datasets and stamp + persist GT depth.

        Loads the perceptor once, computes a stable ``vae_id``, and stamps every
        depth-active file item with the cache path/key Task 3's mixin reads.
        """
        from toolkit.depth_perceptor import cache_depth_gt
        cfg = self.depth_consistency_config
        arch = self.sd.model_config.arch
        vae_id = self._depth_vae_id()
        encoder = self._load_depth_perceptor()
        def _ds_depth_active(dc):
            return depth_active_for_dataset(cfg, dc)

        def _cache_loader(loader):
            if loader is None:
                return
            for dataset in get_dataloader_datasets(loader):
                if not _ds_depth_active(dataset.dataset_config):
                    continue
                cache_depth_gt(
                    retain_mutable_items(dataset.file_list), cfg,
                    encoder=encoder, arch=arch, vae_id=vae_id,
                    device=self.device_torch,
                    roundtrip_fn=self._depth_vae_roundtrip,
                )

        _cache_loader(self.data_loader)
        _cache_loader(self.data_loader_reg)

    # ------------------------------------------------------------------
    # Depth-anchor calculate_loss block (Task 5b)
    # ------------------------------------------------------------------

    def _depth_loss_active(self) -> bool:
        """True when the depth loss block should engage for this process.

        Mirrors ``_depth_should_cache``: depth is on when the process object
        has a positive ``loss_weight``, when ``preview_only`` is set, or when
        any dataset sets ``depth_loss_weight > 0``. When this is False the
        entire ``calculate_loss`` depth block (gating, decode, perceptor,
        diffusion-side masking) is unreachable, so a depth-inactive job runs
        the exact same path as before.
        """
        cfg = self.depth_consistency_config
        if cfg is None:
            return False
        if cfg.loss_weight > 0 or bool(getattr(cfg, 'preview_only', False)):
            return True
        return any(
            depth_active_for_dataset(cfg, dc)
            for dc in self.dataset_configs
        )

    def _resolve_depth_sample_gates(self, batch, timesteps, is_reg_per_sample):
        """Resolve per-sample depth-anchor gates for one optimizer microbatch.

        Returns a dict of ``(B,)`` tensors (and two python bools):

          * ``t``              -- flow-matching ratio ``timesteps / num_train_timesteps``.
          * ``eff_weight``     -- per-sample effective depth weight (dataset
            override else global), zeroed for alternating samples on diffusion
            steps so they skip the depth perceptor entirely.
          * ``in_band``        -- ``loss_min_t <= t <= loss_max_t`` and not a
            prior-preservation (reg) sample.
          * ``depth_objective``-- ``in_band & (eff_weight > 0)``: the samples
            that contribute a depth gradient this step.
          * ``preview_objective`` -- in-band samples processed without grad on
            preview cadence when ``preview_only`` is enabled.
          * ``diffusion_zero`` -- alternating samples on a depth step (these
            drop out of the diffusion loss so the two objectives alternate).
          * ``step_is_diffusion`` -- python bool (preview cadence is handled by
            ``_depth_preview_due``, which counts DEPTH steps).

        Per-sample split resolution uses ``resolve_loss_split`` (Task 2): a
        dataset ``'sum'`` forces the sample off (it sums every step); a dataset
        ``'diffusion_depth'`` forces it on; absent -> Auto (autodetect from the
        effective depth weight); an explicit global wins otherwise. Step parity
        (``self.step_num % 2``) selects the active objective for alternating
        samples -- batch size never affects it.
        """
        from toolkit.loss_split import resolve_loss_split

        cfg = self.depth_consistency_config
        nt = float(self.sd.noise_scheduler.config.num_train_timesteps)
        t = (timesteps.float() / nt).to(self.device_torch)
        if t.dim() == 0:
            t = t.view(1)
        b = t.shape[0]

        split_raw = getattr(batch, 'loss_split_list', None) or [None] * b
        global_split = getattr(self.train_config, 'loss_split', None)
        global_explicit = bool(getattr(self.train_config, '_loss_split_explicit', False))
        global_dc_w = float(cfg.loss_weight) if cfg is not None else 0.0
        per_sample_dc_w = getattr(batch, 'depth_loss_weight_list', None)

        def _eff_dc_weight(idx: int) -> float:
            if per_sample_dc_w is not None and idx < len(per_sample_dc_w):
                v = per_sample_dc_w[idx]
                if v is not None:
                    return float(v)
            return global_dc_w

        split_list = [
            resolve_loss_split(
                ds_value=v,
                global_value=global_split,
                global_explicit=global_explicit,
                effective_depth_weight=_eff_dc_weight(i),
            )
            for i, v in enumerate(split_raw)
        ]
        loss_split_diff_depth = torch.tensor(
            [s == 'diffusion_depth' for s in split_list],
            device=self.device_torch, dtype=torch.bool,
        )
        step_is_diffusion = (self.step_num % 2 == 0)

        min_list = getattr(batch, 'depth_loss_min_t_list', None) or [None] * b
        max_list = getattr(batch, 'depth_loss_max_t_list', None) or [None] * b
        t_min = torch.tensor(
            [float(v) if v is not None else float(cfg.loss_min_t) for v in min_list],
            device=self.device_torch, dtype=t.dtype,
        )
        t_max = torch.tensor(
            [float(v) if v is not None else float(cfg.loss_max_t) for v in max_list],
            device=self.device_torch, dtype=t.dtype,
        )
        # inclusive on both ends so loss_min_t=0, loss_max_t=1 spans the full
        # range, including t=1.0 (pure noise) when sampling is biased that way.
        in_band = (t >= t_min) & (t <= t_max)
        in_band = in_band & (~is_reg_per_sample.to(self.device_torch))

        w_list = getattr(batch, 'depth_loss_weight_list', None) or [None] * b
        eff_w = torch.tensor(
            [float(w) if w is not None else global_dc_w for w in w_list],
            device=self.device_torch, dtype=t.dtype,
        )
        # Loss-split gate: alternating samples skip depth on diffusion steps.
        if loss_split_diff_depth.any() and step_is_diffusion:
            split_mask = loss_split_diff_depth.to(self.device_torch, dtype=eff_w.dtype)
            eff_w = eff_w * (1.0 - split_mask)

        preview_only = bool(getattr(cfg, 'preview_only', False))
        preview_enabled = preview_only and int(getattr(cfg, 'preview_every', 0) or 0) > 0
        preview_objective = (
            in_band.clone() if preview_enabled else torch.zeros_like(in_band)
        )
        depth_objective = in_band & (eff_w > 0) & (not preview_only)
        # Mirrors the depth gate from the other side: alternating samples skip
        # diffusion on depth steps so the two objectives trade places. Gated on
        # depth_objective so a sample never drops diffusion without gaining
        # depth (e.g. preview_only with loss_weight=0, or out-of-band steps).
        diffusion_zero = loss_split_diff_depth & (not step_is_diffusion) & depth_objective

        return {
            't': t,
            'eff_weight': eff_w,
            'in_band': in_band,
            'depth_objective': depth_objective,
            'preview_objective': preview_objective,
            'diffusion_zero': diffusion_zero,
            'step_is_diffusion': step_is_diffusion,
        }

    def _depth_preview_due(self, cfg) -> bool:
        """Whether a depth preview tile should render on this DEPTH step.

        Cadence counts DEPTH steps (``self._depth_step_count``), not raw
        ``step_num``. Gating on raw step parity made every preview land on a
        diffusion step when ``preview_every`` was even, so the per-sample
        preview loop never executed. Returns False when previews are off
        (``preview_every <= 0``).
        """
        every = int(getattr(cfg, 'preview_every', 0) or 0)
        return every > 0 and (self._depth_step_count % every == 0)

    def _apply_diffusion_split_mask(self, loss_per_sample, diffusion_zero):
        """Mean of the per-sample diffusion loss, dropping depth-step samples.

        ``diffusion_zero`` is a ``(B,)`` bool tensor: True for alternating
        samples on a depth step (they contribute depth instead of diffusion).
        With nothing dropped this is the plain ``.mean()`` -- so a depth-off or
        non-alternating step reduces identically to the original path. With all
        samples dropped (pure depth step) returns ``0.0``.
        """
        if not torch.is_tensor(diffusion_zero):
            return loss_per_sample.mean()
        keep = (~diffusion_zero).to(device=loss_per_sample.device, dtype=loss_per_sample.dtype)
        n_keep = int(keep.sum().item())
        if n_keep == 0:
            return loss_per_sample.sum() * 0.0
        if n_keep == loss_per_sample.shape[0]:
            return loss_per_sample.mean()
        return (loss_per_sample * keep).sum() / n_keep

    def _prune_preview_dir(self, directory, max_keep):
        """Keep the newest ``max_keep`` files in ``directory``; delete the rest."""
        try:
            files = [
                os.path.join(directory, f)
                for f in os.listdir(directory)
                if os.path.isfile(os.path.join(directory, f))
            ]
            if len(files) <= max_keep:
                return
            files.sort(key=lambda p: os.path.getmtime(p))
            for p in files[: len(files) - max_keep]:
                try:
                    os.remove(p)
                except OSError:
                    pass
        except OSError:
            pass

    def _compute_depth_anchor_loss(self, noise_pred, noisy_latents, timesteps,
                                   batch, gates):
        """Run the unified live decode + DA2 forward + SSI/grad loss.

        Adds depth-consistency loss only on ``gates['depth_objective']`` samples
        (in timestep band, positive weight, not reg, and not an alternating
        sample on a diffusion step). Returns the weighted-mean contribution to
        add to the total loss (a python ``0.0`` when no sample qualifies), and
        records ``self._last_depth_processed_indices`` for diagnostics.

        Krea2 Turbo note: Turbo merges the training adapter at +1.0 for training
        and inverts it at sample time (``krea2.py:301``). Depth previews are
        decoded from the training-merged base, so they may differ from final
        sampled images -- a training-time diagnostic, not a sample preview.
        """
        from toolkit.depth_loss import compute_depth_consistency_loss, render_depth_preview
        from toolkit.depth_perceptor import gaussian_blur_2d

        cfg = self.depth_consistency_config
        # Reuse the perceptor the caching pass (Task 5a) loaded and cached; only
        # fall back to the loader if it was never created.
        encoder = getattr(self, '_depth_perceptor', None)
        if encoder is None:
            encoder = self._load_depth_perceptor()
        depth_objective = gates['depth_objective']
        preview_objective = gates.get(
            'preview_objective', torch.zeros_like(depth_objective)
        )
        process_objective = depth_objective | preview_objective
        preview_only = bool(getattr(cfg, 'preview_only', False))
        t = gates['t']
        eff_w = gates['eff_weight']

        processed = []
        if not process_objective.any():
            self._last_depth_processed_indices = processed
            self._last_depth_consistency_loss = 0.0
            self._last_depth_consistency_loss_applied = 0.0
            return 0.0

        # Advance the processing-step counter after the objective gate. Normal
        # training counts depth steps; preview-only counts eligible preview
        # evaluation steps. Both avoid raw parity collisions.
        self._depth_step_count += 1
        preview_due = self._depth_preview_due(cfg)
        if preview_only and not preview_due:
            self._last_depth_processed_indices = processed
            self._last_depth_consistency_loss = 0.0
            self._last_depth_consistency_loss_applied = 0.0
            return 0.0

        # Preview-only evaluates the decode and perceptor without constructing
        # an autograd graph. Normal depth anchoring keeps the full graph.
        with torch.set_grad_enabled(not preview_only):
            # x0 recovery. Flow-matching (Krea): x0 = noisy - t * noise_pred.
            t_b = t.view(-1, 1, 1, 1)
            if getattr(self.sd, 'is_flow_matching', True):
                x0 = noisy_latents - t_b * noise_pred
            else:
                _ac = self.sd.noise_scheduler.alphas_cumprod.to(
                    device=timesteps.device, dtype=noisy_latents.dtype
                )[timesteps.long()].view(-1, 1, 1, 1)
                _sa = _ac.sqrt()
                _s1ma = (1.0 - _ac).sqrt()
                if getattr(self.sd, 'prediction_type', None) == 'v_prediction':
                    x0 = _sa * noisy_latents - _s1ma * noise_pred
                else:
                    x0 = (noisy_latents - _s1ma * noise_pred) / _sa.clamp(min=1e-8)

            # Unified live decode. The model owns scaling, shifting, and frame
            # dimensions; the residency guard covers cached-latent offload.
            if next(self.sd.vae.parameters()).device != self.device_torch:
                self.sd.vae.to(self.device_torch)
            decoded = self.sd.decode_latents(
                x0, device=self.device_torch, dtype=self.sd.vae_torch_dtype,
            )
            pixels = ((decoded.float() + 1.0) * 0.5).clamp(0, 1)

        # Pre-DA2 blur: the SAME gaussian_blur_2d the GT caching pass (Task 5a)
        # applied before DA2, so pred-depth and GT-depth stay apples-to-apples.
        # pixels itself is left untouched so preview tiles show the real decode.
        blur_sigma = float(getattr(cfg, 'pixel_blur_sigma', 0.0) or 0.0)
        pixels_for_da2 = gaussian_blur_2d(pixels, blur_sigma) if blur_sigma > 0 else pixels

        # mask_source: select the cached subject/body mask per sample (Phase 3
        # auto-masking). 'none' -> full-image (None). Graceful degrade: a sample
        # whose mask is missing falls back to full-image loss.
        _dc_mask_source = getattr(cfg, 'mask_source', 'none')
        _dc_subject_masks = getattr(batch, 'subject_masks', None)
        _dc_body_masks = getattr(batch, 'body_masks', None)
        total = pixels.new_zeros(())
        weighted_total = pixels.new_zeros(())
        ssi_sum = 0.0
        grad_sum = 0.0
        n = 0
        depth_gt_list = getattr(batch, 'depth_gt_list', None) or []
        for i in range(pixels.shape[0]):
            if not process_objective[i]:
                continue
            if i >= len(depth_gt_list) or depth_gt_list[i] is None:
                continue
            gt_t = depth_gt_list[i].to(pixels.device, dtype=torch.float32)
            # Resolve this sample's spatial mask from mask_source.
            _dc_mask_t = None
            if _dc_mask_source == 'subject' and _dc_subject_masks is not None and i < _dc_subject_masks.shape[0]:
                _dc_mask_t = _dc_subject_masks[i].float().to(pixels.device)
            elif _dc_mask_source == 'body' and _dc_body_masks is not None and i < _dc_body_masks.shape[0]:
                _dc_mask_t = _dc_body_masks[i].float().to(pixels.device)
            if _dc_mask_t is not None and _dc_mask_t.dim() == 3:
                _dc_mask_t = _dc_mask_t.squeeze(0)
            if preview_only:
                with torch.no_grad():
                    loss_i, ssi_i, grad_i, dpred_i, dgt_i = compute_depth_consistency_loss(
                        encoder, pixels_for_da2[i:i + 1].detach(), gt_t, _dc_mask_t,
                        ssi_weight=cfg.ssi_weight,
                        grad_weight=cfg.grad_weight,
                        grad_scales=cfg.grad_scales,
                    )
            else:
                loss_i, ssi_i, grad_i, dpred_i, dgt_i = compute_depth_consistency_loss(
                    encoder, pixels_for_da2[i:i + 1], gt_t, _dc_mask_t,
                    ssi_weight=cfg.ssi_weight,
                    grad_weight=cfg.grad_weight,
                    grad_scales=cfg.grad_scales,
                )
                total = total + loss_i
                weighted_total = weighted_total + loss_i * eff_w[i]
                ssi_sum += float(ssi_i)
                grad_sum += float(grad_i)
                n += 1
            processed.append(i)
            # t-binned depth loss (canonical depth/loss/tNN); flushed per
            # optimizer step in hook_train_loop.
            _d_bins = getattr(self, '_depth_loss_bins', None)
            if _d_bins is not None:
                _tv = float(t[i].item())
                _bs = int(_tv * 10) / 10.0
                self._bin_update(_d_bins, f'depth_loss_t{int(_bs * 100):02d}', float(loss_i.detach()))

            # Preview: four-panel Krea tile every preview_every DEPTH steps.
            # Cadence keys off _depth_step_count (advanced above), not raw step
            # parity, so an even preview_every no longer collides exclusively
            # with diffusion steps. Best-effort -- a failed render never aborts
            # the training step.
            if (preview_due and self.save_root is not None
                    and i < len(batch.file_items)):
                try:
                    from PIL import Image as _PILImage
                    from PIL.ImageOps import exif_transpose as _exif
                    from torchvision.transforms import functional as _TF
                    pred_rgb = pixels[i].detach().clamp(0, 1).cpu()
                    pred_pil = _TF.to_pil_image(pred_rgb)
                    ref_path = batch.file_items[i].path
                    ref_pil = _exif(_PILImage.open(ref_path)).convert('RGB')
                    combo = render_depth_preview(
                        pred_pil, ref_pil,
                        dpred_i.squeeze(0) if dpred_i.dim() == 3 else dpred_i,
                        dgt_i.squeeze(0) if dgt_i.dim() == 3 else dgt_i,
                        mask=_dc_mask_t,
                    )
                    dc_preview_dir = os.path.join(self.save_root, 'depth_previews')
                    os.makedirs(dc_preview_dir, exist_ok=True)
                    _t_val = float(t[i].item())
                    _dc_val = float(loss_i.detach())
                    src_name = os.path.splitext(os.path.basename(ref_path))[0]
                    _h_px, _w_px = int(pred_rgb.shape[-2]), int(pred_rgb.shape[-1])
                    combo.save(os.path.join(
                        dc_preview_dir,
                        f'{src_name}_step{self.step_num:06d}_'
                        f't{_t_val:.2f}_dc{_dc_val:.4f}_s{_w_px}x{_h_px}.jpg'
                    ))
                    self._prune_preview_dir(
                        dc_preview_dir, int(getattr(cfg, 'preview_max_keep', 500))
                    )
                except Exception as e:  # noqa: BLE001
                    print_acc(f"  depth preview failed: {e}")

        self._last_depth_processed_indices = processed
        if n == 0:
            self._last_depth_consistency_loss = 0.0
            self._last_depth_consistency_loss_applied = 0.0
            return 0.0
        applied = weighted_total / n
        self._last_depth_consistency_loss = (total / n).detach().item()
        self._last_depth_consistency_loss_applied = applied.detach().item()
        self._last_depth_consistency_ssi = ssi_sum / n
        self._last_depth_consistency_grad = grad_sum / n
        # Canonical perceptual-fork telemetry names, logged directly so each
        # value is committed at the step that computed it. Going through
        # additional_logs would stamp gated (diffusion) log ticks with the
        # previous depth step's values, and log_every parity can align every
        # drain with gated steps entirely. Preview-only steps log too: the
        # values are real (no-grad) diagnostics and often the only signal.
        logger = getattr(self, 'logger', None)
        if logger is not None:
            logger.log({
                'depth/loss_raw': self._last_depth_consistency_loss,
                'depth/loss_applied': self._last_depth_consistency_loss_applied,
                'depth/ssi': self._last_depth_consistency_ssi,
                'depth/grad': self._last_depth_consistency_grad,
            })
        return applied

    # ------------------------------------------------------------------
    # Normal-anchor (Sapiens surface normals) -- Phase 3
    # ------------------------------------------------------------------

    def _normal_should_cache(self) -> bool:
        """True when normal is active and the GT caching pass should run."""
        cfg = self.normal_config
        if cfg is None:
            return False
        ds_normal = any(
            normal_active_for_dataset(cfg, dc) for dc in self.dataset_configs
        )
        return (
            cfg.loss_weight > 0
            or bool(getattr(cfg, 'preview_only', False))
            or ds_normal
        )

    def _normal_loss_active(self) -> bool:
        """True when the normal loss block should engage. Mirrors _normal_should_cache."""
        return self._normal_should_cache()

    def _load_normal_perceptor(self):
        """Lazily load the frozen Sapiens normal perceptor; cached on the trainer.

        ``SapiensNormal._load_pretrained`` imports ``huggingface_hub`` and
        downloads the weights inside the load, so selecting Krea never downloads
        Sapiens -- only enabling normal loss does.
        """
        if getattr(self, '_normal_perceptor', None) is not None:
            return self._normal_perceptor
        from toolkit.normal_id import DifferentiableNormalEncoder
        cfg = self.normal_config
        self._normal_perceptor = DifferentiableNormalEncoder(
            device=self.device_torch,
            grad_checkpoint=bool(getattr(cfg, 'grad_checkpoint', True)),
        )
        return self._normal_perceptor

    def _cache_normal_gt_pass(self):
        """Iterate normal-active datasets and stamp + persist GT normals.

        GT normals are computed from the RAW source image (transform-
        independent), so there is no VAE round-trip and no bucket-transform
        fingerprint (unlike depth). The resident tensor is never held on the
        file-list item; the worker re-reads lazily via get_normal_gt().
        """
        from toolkit.normal_id import cache_normal_gt
        cfg = self.normal_config
        encoder = self._load_normal_perceptor()

        def _ds_normal_active(dc):
            return normal_active_for_dataset(cfg, dc)

        def _cache_loader(loader):
            if loader is None:
                return
            for dataset in get_dataloader_datasets(loader):
                if not _ds_normal_active(dataset.dataset_config):
                    continue
                cache_normal_gt(retain_mutable_items(dataset.file_list), cfg, encoder=encoder)

        _cache_loader(self.data_loader)
        _cache_loader(self.data_loader_reg)

    def _compute_normal_anchor_loss(self, noise_pred, noisy_latents, timesteps, batch):
        """Run the unified live decode + Sapiens forward + cosine/L1 normal loss.

        Normal loss does NOT participate in the diffusion/depth ``loss_split``
        alternation: it fires every step on samples inside the timestep window
        with a positive weight, a cached GT normal, and not a reg sample.
        Returns the weighted-mean contribution to add to the total loss (a
        python ``0.0`` when no sample qualifies).

        Note: when depth is also active this performs a SECOND grad-enabled VAE
        decode of x0 (one per perceptor). On the 96 GB target that is acceptable
        headroom; the shared-decode optimization is deferred.
        """
        from toolkit.normal_id_loss import compute_normal_loss, render_normal_preview

        cfg = self.normal_config
        normal_gt_list = getattr(batch, 'normal_gt_list', None) or []
        if len(normal_gt_list) == 0:
            return 0.0

        encoder = getattr(self, '_normal_perceptor', None)
        if encoder is None:
            encoder = self._load_normal_perceptor()

        num_t = self.sd.noise_scheduler.config.num_train_timesteps
        t_ratio = (timesteps.float() / num_t)
        is_reg = batch.get_is_reg_list()

        per_ds_w = getattr(batch, 'normal_loss_weight_list', None)
        has_per_ds = per_ds_w is not None and any(w is not None for w in per_ds_w)
        global_w = cfg.loss_weight
        min_t_list = getattr(batch, 'normal_loss_min_t_list', None)
        max_t_list = getattr(batch, 'normal_loss_max_t_list', None)

        B = noise_pred.shape[0]
        weights = []
        valid = torch.zeros(B, dtype=torch.bool, device=self.device_torch)
        for i in range(B):
            w = per_ds_w[i] if (has_per_ds and per_ds_w[i] is not None) else global_w
            weights.append(float(w or 0.0))
            if is_reg[i] or weights[i] <= 0.0:
                continue
            if i >= len(normal_gt_list) or normal_gt_list[i] is None:
                continue
            lo = float(min_t_list[i]) if (min_t_list and min_t_list[i] is not None) else cfg.loss_min_t
            hi = float(max_t_list[i]) if (max_t_list and max_t_list[i] is not None) else cfg.loss_max_t
            tr = float(t_ratio[i].item())
            if not (lo <= tr <= hi):
                continue
            valid[i] = True

        if not valid.any():
            self._last_normal_loss = 0.0
            return 0.0

        self._normal_step_count += 1
        preview_only = bool(getattr(cfg, 'preview_only', False))
        preview_due = (
            int(getattr(cfg, 'preview_every', 0)) > 0
            and self._normal_step_count % int(cfg.preview_every) == 0
        )
        if preview_only and not preview_due:
            self._last_normal_loss = 0.0
            return 0.0

        with torch.set_grad_enabled(not preview_only):
            t_b = t_ratio.view(-1, 1, 1, 1)
            if getattr(self.sd, 'is_flow_matching', True):
                x0 = noisy_latents - t_b * noise_pred
            else:
                _ac = self.sd.noise_scheduler.alphas_cumprod.to(
                    device=timesteps.device, dtype=noisy_latents.dtype
                )[timesteps.long()].view(-1, 1, 1, 1)
                _sa = _ac.sqrt()
                _s1ma = (1.0 - _ac).sqrt()
                if getattr(self.sd, 'prediction_type', None) == 'v_prediction':
                    x0 = _sa * noisy_latents - _s1ma * noise_pred
                else:
                    x0 = (noisy_latents - _s1ma * noise_pred) / _sa.clamp(min=1e-8)

            if next(self.sd.vae.parameters()).device != self.device_torch:
                self.sd.vae.to(self.device_torch)
            decoded = self.sd.decode_latents(
                x0, device=self.device_torch, dtype=self.sd.vae_torch_dtype,
            )
            pixels = ((decoded.float() + 1.0) * 0.5).clamp(0, 1)

        idx_map = [i for i in range(B) if valid[i]]
        gt_tensor = torch.stack(
            [normal_gt_list[i].to(pixels.device, dtype=torch.float32) for i in idx_map],
            dim=0,
        )
        # Optional body-region restriction (Phase 3 auto-masking). Built on the
        # full batch then sliced to the valid subset; None when no item opts in.
        from toolkit.normal_id import NORMAL_SIZE
        _body_restrict = self._build_body_restrict_mask(batch, (B, NORMAL_SIZE, NORMAL_SIZE))
        if _body_restrict is not None:
            _body_restrict = _body_restrict.to(pixels.device, dtype=torch.float32)[idx_map]
        if preview_only:
            with torch.no_grad():
                cos_loss, l1_loss, gen_det, ref_det = compute_normal_loss(
                    encoder, pixels[idx_map].detach(), gt_tensor, mask=_body_restrict,
                )
            self._last_normal_loss = 0.0
            self._last_normal_loss_applied = 0.0
        else:
            cos_loss, l1_loss, gen_det, ref_det = compute_normal_loss(
                encoder, pixels[idx_map], gt_tensor, mask=_body_restrict,
            )
            per_sample = cos_loss + l1_loss
            w_tensor = torch.tensor(
                [weights[i] for i in idx_map],
                device=pixels.device, dtype=torch.float32,
            )
            applied = (per_sample * w_tensor).mean()
            self._last_normal_loss_applied = float(applied.detach().item())
            with torch.no_grad():
                self._last_normal_loss = float(l1_loss.mean().item())
                self._last_normal_cos = float((1.0 - cos_loss).mean().item())

        if (preview_due and self.save_root is not None
                and getattr(batch, 'file_items', None) is not None):
            try:
                from PIL import Image as _PILImage
                from PIL.ImageOps import exif_transpose as _exif_t
                nrm_preview_dir = os.path.join(self.save_root, 'normal_previews')
                os.makedirs(nrm_preview_dir, exist_ok=True)
                for j, i in enumerate(idx_map):
                    if i >= len(batch.file_items):
                        break
                    pred_pil = _PILImage.fromarray(
                        (pixels[i].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255)
                        .astype("uint8")
                    )
                    try:
                        ref_pil = _exif_t(_PILImage.open(batch.file_items[i].path)).convert("RGB")
                    except Exception:  # noqa: BLE001
                        ref_pil = pred_pil
                    combo = render_normal_preview(
                        pred_pil, ref_pil,
                        gen_det[j].unsqueeze(0) if gen_det[j].dim() == 3 else gen_det[j:j + 1],
                        ref_det[j].unsqueeze(0) if ref_det[j].dim() == 3 else ref_det[j:j + 1],
                    )
                    src_name = os.path.splitext(os.path.basename(batch.file_items[i].path))[0]
                    combo.save(os.path.join(
                        nrm_preview_dir,
                        f'{src_name}_step{self.step_num:06d}_t{float(t_ratio[i]):.2f}.jpg',
                    ))
                self._prune_preview_dir(
                    nrm_preview_dir, int(getattr(cfg, 'preview_max_keep', 500))
                )
            except Exception as e:  # noqa: BLE001
                print_acc(f"  normal preview failed: {e}")

        return applied if not preview_only else 0.0

    # ------------------------------------------------------------------
    # Body-proportion anchor (ViTPose) -- Phase 3
    # ------------------------------------------------------------------

    def _body_proportion_should_cache(self) -> bool:
        cfg = self.body_proportion_config
        if cfg is None:
            return False
        return cfg.loss_weight > 0 or any(
            body_proportion_active_for_dataset(cfg, dc) for dc in self.dataset_configs
        )

    def _body_proportion_loss_active(self) -> bool:
        return self._body_proportion_should_cache()

    def _load_body_proportion_perceptor(self):
        """Lazily load the frozen ViTPose perceptor; cached on the trainer.

        The transformers ViTPose import + HF download live inside __init__, so
        selecting Krea never downloads ViTPose -- only enabling body-proportion
        loss does.
        """
        if getattr(self, '_body_proportion_perceptor', None) is not None:
            return self._body_proportion_perceptor
        from toolkit.body_proportion import DifferentiableBodyProportionEncoder
        self._body_proportion_perceptor = DifferentiableBodyProportionEncoder(
            device=self.device_torch,
        )
        return self._body_proportion_perceptor

    def _cache_body_proportion_gt_pass(self):
        """Iterate body-proportion-active datasets and stamp + persist GT ratios."""
        from toolkit.body_proportion import cache_body_proportion
        cfg = self.body_proportion_config
        encoder = self._load_body_proportion_perceptor()

        def _ds_bp_active(dc):
            return body_proportion_active_for_dataset(cfg, dc)

        def _cache_loader(loader):
            if loader is None:
                return
            for dataset in get_dataloader_datasets(loader):
                if not _ds_bp_active(dataset.dataset_config):
                    continue
                cache_body_proportion(retain_mutable_items(dataset.file_list), cfg, encoder=encoder)

        _cache_loader(self.data_loader)
        _cache_loader(self.data_loader_reg)

    def _compute_body_proportion_anchor_loss(self, noise_pred, noisy_latents, timesteps, batch):
        """Run the unified live decode + ViTPose forward + ratio L1 loss.

        Body-proportion does NOT participate in diffusion/depth loss_split; it
        fires every step on samples in its timestep window with a positive
        weight, a cached GT ratio vector, and not a reg sample. Returns the
        weighted-mean contribution (a python 0.0 when no sample qualifies).

        Like normal, this performs its own grad-enabled x0 decode (a second one
        when depth/normal are also active) -- acceptable headroom on 96 GB.
        """
        from toolkit.body_proportion_loss import compute_body_proportion_loss

        cfg = self.body_proportion_config
        ref_bp = getattr(batch, 'body_proportion_gt', None)
        if ref_bp is None:
            return 0.0

        encoder = getattr(self, '_body_proportion_perceptor', None)
        if encoder is None:
            encoder = self._load_body_proportion_perceptor()

        num_t = self.sd.noise_scheduler.config.num_train_timesteps
        t_ratio = (timesteps.float() / num_t)
        is_reg = batch.get_is_reg_list()

        per_ds_w = getattr(batch, 'body_proportion_loss_weight_list', None)
        has_per_ds = per_ds_w is not None and any(w is not None for w in per_ds_w)
        global_w = cfg.loss_weight
        min_t_list = getattr(batch, 'body_proportion_loss_min_t_list', None)
        max_t_list = getattr(batch, 'body_proportion_loss_max_t_list', None)
        include_head = bool(getattr(cfg, 'include_head', False))

        B = noise_pred.shape[0]
        weights = []
        valid = torch.zeros(B, dtype=torch.bool, device=self.device_torch)
        for i in range(B):
            w = per_ds_w[i] if (has_per_ds and per_ds_w[i] is not None) else global_w
            weights.append(float(w or 0.0))
            if is_reg[i] or weights[i] <= 0.0:
                continue
            # ref_bp is (B, 2N); a zero row means no body detected for that item
            if ref_bp[i].abs().sum().item() == 0.0:
                continue
            lo = float(min_t_list[i]) if (min_t_list and min_t_list[i] is not None) else cfg.loss_min_t
            hi = float(max_t_list[i]) if (max_t_list and max_t_list[i] is not None) else cfg.loss_max_t
            tr = float(t_ratio[i].item())
            if not (lo <= tr <= hi):
                continue
            valid[i] = True

        if not valid.any():
            self._last_body_proportion_loss = 0.0
            return 0.0

        # x0 recovery + decode (grad-enabled)
        t_b = t_ratio.view(-1, 1, 1, 1)
        if getattr(self.sd, 'is_flow_matching', True):
            x0 = noisy_latents - t_b * noise_pred
        else:
            _ac = self.sd.noise_scheduler.alphas_cumprod.to(
                device=timesteps.device, dtype=noisy_latents.dtype
            )[timesteps.long()].view(-1, 1, 1, 1)
            _sa = _ac.sqrt()
            _s1ma = (1.0 - _ac).sqrt()
            if getattr(self.sd, 'prediction_type', None) == 'v_prediction':
                x0 = _sa * noisy_latents - _s1ma * noise_pred
            else:
                x0 = (noisy_latents - _s1ma * noise_pred) / _sa.clamp(min=1e-8)

        if next(self.sd.vae.parameters()).device != self.device_torch:
            self.sd.vae.to(self.device_torch)
        decoded = self.sd.decode_latents(
            x0, device=self.device_torch, dtype=self.sd.vae_torch_dtype,
        )
        pixels = ((decoded.float() + 1.0) * 0.5).clamp(0, 1)

        idx_map = [i for i in range(B) if valid[i]]
        ref_subset = ref_bp[idx_map].to(pixels.device, dtype=torch.float32)
        n = ref_subset.shape[-1] // 2
        ref_ratios = ref_subset[:, :n]
        ref_vis = ref_subset[:, n:]

        # Linear timestep weight (higher noise -> more weight, per source).
        bp_weight = t_ratio[idx_map]
        gen_ratios, gen_vis = encoder(pixels[idx_map], ref_ratios=ref_ratios, include_head=include_head)
        loss_per_sample, _missing = compute_body_proportion_loss(
            gen_ratios, gen_vis, ref_ratios, ref_vis,
        )
        loss_per_sample = loss_per_sample * bp_weight
        w_tensor = torch.tensor(
            [weights[i] for i in idx_map], device=pixels.device, dtype=torch.float32,
        )
        applied = (loss_per_sample * w_tensor).mean()
        self._last_body_proportion_loss_applied = float(applied.detach().item())
        with torch.no_grad():
            self._last_body_proportion_loss = float(loss_per_sample.mean().item())
        return applied

    # ------------------------------------------------------------------
    # Face-identity anchor (ArcFace) -- Phase 3
    # ------------------------------------------------------------------

    def _face_identity_should_cache(self) -> bool:
        cfg = self.face_id_config
        if cfg is None:
            return False
        return cfg.identity_loss_weight > 0 or any(
            face_identity_active_for_dataset(cfg, dc) for dc in self.dataset_configs
        )

    def _face_identity_loss_active(self) -> bool:
        return self._face_identity_should_cache()

    def _load_face_identity_perceptor(self):
        """Lazily load ArcFace + the SCRFD quality-gate detector; cached on trainer.

        Also computes the ArcFace bias direction: the mean embedding of 200 noise
        images. Subtracting + renormalizing collapses ArcFace's ~0.5 cluster bias
        for non-faces so the loss only rewards genuine identity similarity. The
        lazy imports surface a clean ImportError if insightface/onnx2torch/
        onnxruntime-gpu are missing.
        """
        if getattr(self, '_id_loss_model', None) is not None:
            return self._id_loss_model
        from toolkit.face_id import DifferentiableFaceEncoder
        cfg = self.face_id_config
        self._id_loss_model = DifferentiableFaceEncoder(
            model_name=getattr(cfg, 'face_model', 'buffalo_l'),
            device=self.device_torch,
        )
        # ArcFace bias correction direction.
        print_acc("  Computing ArcFace bias direction from noise...")
        with torch.no_grad():
            noise_embeds = []
            for _ in range(200):
                noise_img = (torch.randn(1, 3, 112, 112, device=self.device_torch) * 0.3 + 0.5).clamp(0, 1)
                noise_embeds.append(self._id_loss_model(noise_img))
            self._identity_mean_embed = torch.cat(noise_embeds, dim=0).mean(dim=0).cpu()
        # SCRFD detector for the x0 quality gate (skip generated non-face blobs).
        try:
            from insightface.app import FaceAnalysis
            self._id_face_detector = FaceAnalysis(
                name=getattr(cfg, 'face_model', 'buffalo_l'),
                allowed_modules=['detection'],
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider'],
            )
            self._id_face_detector.prepare(ctx_id=0, det_size=(160, 160))
        except Exception as e:  # noqa: BLE001 -- gate is best-effort
            print_acc(f"  [face_id] SCRFD quality-gate detector unavailable ({e}); skipping gate")
            self._id_face_detector = None
        return self._id_loss_model

    def _cache_face_identity_gt_pass(self):
        from toolkit.face_id import cache_face_identity
        cfg = self.face_id_config
        encoder = self._load_face_identity_perceptor()

        def _ds_id_active(dc):
            return face_identity_active_for_dataset(cfg, dc)

        def _cache_loader(loader):
            if loader is None:
                return
            for dataset in get_dataloader_datasets(loader):
                if not _ds_id_active(dataset.dataset_config):
                    continue
                cache_face_identity(retain_mutable_items(dataset.file_list), cfg, encoder=encoder)

        _cache_loader(self.data_loader)
        _cache_loader(self.data_loader_reg)
        self._build_identity_reference_tables()

    def _build_identity_reference_tables(self):
        """Per-dataset average / pool embeddings for the identity reference modes.

        The perceptual fork rewrote each file item's embedding in place; here
        embeddings load lazily in dataloader workers, so the tables live on the
        trainer and the reference is chosen at loss time instead.
        """
        from toolkit.face_id_loss import (
            build_identity_reference_tables, identity_dataset_key, identity_reference_modes_active,
        )
        cfg = self.face_id_config
        self._identity_avg_embeds, self._identity_embed_pools = {}, {}
        if cfg is None or not identity_reference_modes_active(cfg):
            return
        embeds_by_key = {}
        for loader in (self.data_loader, self.data_loader_reg):
            if loader is None:
                continue
            for dataset in get_dataloader_datasets(loader):
                if not face_identity_active_for_dataset(cfg, dataset.dataset_config):
                    continue
                key = identity_dataset_key(dataset.dataset_config)
                bucket = embeds_by_key.setdefault(key, [])
                for fi in dataset.file_list:
                    emb = fi.identity_embedding
                    if emb is None and getattr(fi, 'is_face_identity_cached', False):
                        emb = fi._read_face_key(fi._face_cache_path, fi._face_cache_key)
                    if emb is not None:
                        bucket.append(emb)
        self._identity_avg_embeds, self._identity_embed_pools = build_identity_reference_tables(
            embeds_by_key, use_average=bool(cfg.identity_loss_use_average),
        )
        mode = (
            'dataset average' if cfg.identity_loss_use_average
            else f'average blend {cfg.identity_loss_average_blend}' if cfg.identity_loss_average_blend > 0
            else 'per-image'
        )
        extras = []
        if cfg.identity_loss_use_random:
            extras.append('random ref')
        if cfg.identity_loss_num_refs > 0:
            extras.append(f'best of {cfg.identity_loss_num_refs} refs')
        for key, pool in self._identity_embed_pools.items():
            print_acc(
                f"  [identity] {key}: {mode}{' + ' + ', '.join(extras) if extras else ''} "
                f"({pool.shape[0]} pool embeddings)"
            )

    @staticmethod
    def _bin_update(bins: dict, bin_key: str, value: float) -> None:
        slot = bins.get(bin_key)
        if slot is None:
            bins[bin_key] = {'sum': float(value), 'count': 1}
        else:
            slot['sum'] += float(value)
            slot['count'] += 1

    @staticmethod
    def _bin_finalize(bins: Optional[dict]) -> dict:
        if not bins:
            return {}
        out = {}
        for k, slot in bins.items():
            cnt = slot.get('count', 0) if isinstance(slot, dict) else 0
            if cnt > 0:
                out[k] = slot['sum'] / cnt
        return out

    @staticmethod
    def _canonical_telemetry_payload(loss_dict: dict, buf_means: Optional[dict], bins_map: Optional[dict]) -> dict:
        """Canonical perceptual-fork telemetry for one optimizer step.

        Scalars prefer the GA-safe buffer mean (gradient accumulation
        reports a real mean, not the last microbatch), falling back to the
        drained loss_dict value. Bins map a legacy prefix to a canonical
        subsystem path, e.g. id_sim_t40 -> identity/sim/t40. Emitted through
        the direct logger so keys land unprefixed, like depth/*.
        """
        scalar_renames = {
            'id_sim': 'identity/sim',
            'identity_loss': 'identity/loss_raw',
            'identity_loss_applied': 'identity/loss_applied',
            'id_clean_target': 'identity/clean_target',
            'id_clean_delta': 'identity/clean_delta',
            'body_shape_gated_pct': 'body_shape/gated_pct',
            'weight_norm': 'core/weight_norm',
            'fisher_trace': 'grad/fisher',
        }
        payload = {}
        for leg, canon in scalar_renames.items():
            if leg in (buf_means or {}):
                payload[canon] = buf_means[leg]
            elif leg in loss_dict:
                payload[canon] = loss_dict[leg]
        bin_prefixes = {
            'id_sim': 'identity/sim',
            'depth_loss': 'depth/loss',
            'bsh_sim': 'body_shape/sim',
            'diffusion_loss': 'diffusion/loss',
        }
        for prefix, canon_prefix in bin_prefixes.items():
            bins = (bins_map or {}).get(prefix)
            for k, v in SDTrainer._bin_finalize(bins).items():
                payload[f'{canon_prefix}/t{k[len(prefix) + 2:]}'] = v
        return payload

    def _compute_face_identity_anchor_loss(self, noise_pred, noisy_latents, timesteps, batch):
        """Run the unified live decode + ArcFace forward + bias-corrected cosine loss.

        Face-identity does NOT participate in diffusion/depth loss_split; it fires
        every step on samples in its timestep window with a cached GT embedding and
        a detected face. The SCRFD quality gate skips generated blobs that ArcFace
        would otherwise score spuriously. Returns the weighted-mean contribution.
        """
        from toolkit.face_id_loss import (
            face_latent_window, identity_dataset_key, identity_reference_cosine,
            map_face_bbox_to_training_frame, UNKNOWN_FRAME,
        )

        cfg = self.face_id_config
        ref_emb = getattr(batch, 'identity_embedding', None)
        if ref_emb is None:
            return 0.0

        encoder = getattr(self, '_id_loss_model', None)
        if encoder is None:
            encoder = self._load_face_identity_perceptor()
        mean_emb = getattr(self, '_identity_mean_embed', None)
        face_detector = getattr(self, '_id_face_detector', None)

        num_t = self.sd.noise_scheduler.config.num_train_timesteps
        t_ratio = (timesteps.float() / num_t)
        is_reg = batch.get_is_reg_list()

        per_ds_w = getattr(batch, 'identity_loss_weight_list', None)
        has_per_ds = per_ds_w is not None and any(w is not None for w in per_ds_w)
        global_w = cfg.identity_loss_weight
        min_t_list = getattr(batch, 'identity_loss_min_t_list', None)
        max_t_list = getattr(batch, 'identity_loss_max_t_list', None)
        min_cos_list = getattr(batch, 'identity_loss_min_cos_list', None)
        face_bboxes = getattr(batch, 'face_bboxes', None)

        B = noise_pred.shape[0]
        weights = []
        valid = torch.zeros(B, dtype=torch.bool, device=self.device_torch)
        # Face bbox as fractions of the training frame (after flip/scale/crop);
        # None -> full decoded frame.
        frame_bboxes = [None] * B
        for i in range(B):
            w = per_ds_w[i] if (has_per_ds and per_ds_w[i] is not None) else global_w
            weights.append(float(w or 0.0))
            if is_reg[i] or weights[i] <= 0.0:
                continue
            if ref_emb[i].abs().sum().item() == 0.0:  # no face cached for this item
                continue
            lo = float(min_t_list[i]) if (min_t_list and min_t_list[i] is not None) else cfg.identity_loss_min_t
            hi = float(max_t_list[i]) if (max_t_list and max_t_list[i] is not None) else cfg.identity_loss_max_t
            tr = float(t_ratio[i].item())
            if not (lo <= tr <= hi):
                continue
            nb = face_bboxes[i] if (face_bboxes is not None and i < len(face_bboxes)) else None
            if nb is not None and nb.abs().sum().item() > 0:
                mapped = map_face_bbox_to_training_frame(nb, batch.file_items[i])
                if mapped is None:
                    # The bucket crop removed the face: nothing to anchor.
                    continue
                if mapped == UNKNOWN_FRAME:
                    if not getattr(self, '_warned_identity_random_crop', False):
                        print_acc(
                            "  [identity] non-bucket random_crop: face position unknown, "
                            "using the full frame for ArcFace. Use buckets for identity loss."
                        )
                        self._warned_identity_random_crop = True
                else:
                    frame_bboxes[i] = mapped
            valid[i] = True

        if not valid.any():
            self._last_identity_loss = 0.0
            return 0.0

        # x0 recovery + decode (grad-enabled)
        t_b = t_ratio.view(-1, 1, 1, 1)
        if getattr(self.sd, 'is_flow_matching', True):
            x0 = noisy_latents - t_b * noise_pred
        else:
            _ac = self.sd.noise_scheduler.alphas_cumprod.to(
                device=timesteps.device, dtype=noisy_latents.dtype
            )[timesteps.long()].view(-1, 1, 1, 1)
            _sa = _ac.sqrt()
            _s1ma = (1.0 - _ac).sqrt()
            if getattr(self.sd, 'prediction_type', None) == 'v_prediction':
                x0 = _sa * noisy_latents - _s1ma * noise_pred
            else:
                x0 = (noisy_latents - _s1ma * noise_pred) / _sa.clamp(min=1e-8)

        if next(self.sd.vae.parameters()).device != self.device_torch:
            self.sd.vae.to(self.device_torch)

        def decode_pixels(latents, bboxes):
            decoded = self.sd.decode_latents(
                latents, device=self.device_torch, dtype=self.sd.vae_torch_dtype,
            )
            pixels = ((decoded.float() + 1.0) * 0.5).clamp(0, 1)
            # Fractions of the decoded frame -> pixels; None -> full frame.
            _, _, px_h, px_w = pixels.shape
            scaled = [
                None if fb is None else [fb[0] * px_w, fb[1] * px_h, fb[2] * px_w, fb[3] * px_h]
                for fb in bboxes
            ]
            return pixels, scaled

        idx_map = [i for i in range(B) if valid[i]]
        if getattr(cfg, 'identity_loss_crop_decode', False):
            embs, crops = [], []
            for i in idx_map:
                (top, bottom, left, right), bbox = face_latent_window(frame_bboxes[i], *x0.shape[-2:])
                pixels, scaled = decode_pixels(x0[i:i + 1, :, top:bottom, left:right], [bbox])
                emb, crop = encoder(pixels, bboxes=scaled, return_crops=True)
                embs.append(emb)
                crops.append(crop)
            gen_emb = torch.cat(embs)
            arcface_crops = None if crops[0] is None else torch.cat(crops)
        else:
            pixels, scaled = decode_pixels(x0, frame_bboxes)
            gen_emb, arcface_crops = encoder(pixels[idx_map], bboxes=[scaled[i] for i in idx_map], return_crops=True)
        ref_subset = ref_emb[idx_map].to(pixels.device, dtype=torch.float32)

        # SCRFD quality gate: skip generated crops where no face is detected.
        face_detected = torch.ones(len(idx_map), dtype=torch.bool, device=pixels.device)
        if face_detector is not None and arcface_crops is not None:
            import cv2 as _cv2
            with torch.no_grad():
                for ci in range(arcface_crops.shape[0]):
                    crop_np = (arcface_crops[ci].clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
                    crop_bgr = _cv2.cvtColor(crop_np, _cv2.COLOR_RGB2BGR)
                    faces = face_detector.get(crop_bgr)
                    if len(faces) == 0:
                        face_detected[ci] = False

        # Reference mode (per-image / average / blend / random / multi-ref).
        ref_keys = [identity_dataset_key(batch.file_items[i].dataset_config) for i in idx_map]
        cos_sim, clean_cos = identity_reference_cosine(
            gen_emb, ref_subset, ref_keys, cfg,
            getattr(self, '_identity_avg_embeds', None) or {},
            getattr(self, '_identity_embed_pools', None) or {},
            mean_emb,
        )

        # Build the per-index mask in idx_map order.
        ref_valid = ref_subset.abs().sum(dim=-1) > 0
        cos_threshold = torch.tensor(
            [float(min_cos_list[i]) if (min_cos_list and min_cos_list[i] is not None) else cfg.identity_loss_min_cos
             for i in idx_map],
            device=pixels.device, dtype=torch.float32,
        )
        loss_mask = ref_valid & (cos_sim.detach() > cos_threshold) & face_detected
        id_weight = t_ratio[idx_map]

        if clean_cos is not None:
            # Average mode: normalized shortfall vs this image's own clean
            # similarity to the dataset average (0 at target, 1 at cos = 0).
            shortfall = torch.clamp(1.0 - cos_sim / clean_cos.to(cos_sim.device), min=0.0)
        else:
            shortfall = 1.0 - cos_sim
        per_sample_loss = shortfall * id_weight * loss_mask.float()
        w_tensor = torch.tensor(
            [weights[i] for i in idx_map], device=pixels.device, dtype=torch.float32,
        )
        if loss_mask.any():
            denom = max(int(loss_mask.sum().item()), 1)
            applied = (per_sample_loss * w_tensor).sum() / denom
            self._last_identity_loss_applied = float(applied.detach().item())
            with torch.no_grad():
                lm = loss_mask.float()
                self._last_id_sim = float((cos_sim * lm).sum().item() / denom)
                self._last_identity_loss = float(((1.0 - cos_sim) * lm).sum().item() / denom)
                # Clean-target diagnostics (average mode only): what the
                # dataset-mean embedding scores against each ref, and how far
                # the live pull sits past that bias-corrected baseline.
                if clean_cos is not None:
                    cc = clean_cos.to(cos_sim.device)
                    self._last_id_clean_target = float((cc * lm).sum().item() / denom)
                    self._last_id_clean_delta = float(((cos_sim - cc) * lm).sum().item() / denom)
                for j in range(cos_sim.shape[0]):
                    if loss_mask[j]:
                        t_val = float(t_ratio[idx_map[j]].item())
                        bin_start = int(t_val * 10) / 10.0
                        # getattr: tests drive this method on bare instances
                        # built via __new__ (no __init__ attribute state).
                        _bins = getattr(self, '_id_sim_bins', None)
                        if _bins is not None:
                            self._bin_update(
                                _bins,
                                f'id_sim_t{int(bin_start * 100):02d}',
                                float(cos_sim[j].item()),
                            )
                # GA-safe means for the canonical flush (display-only).
                _mb = getattr(self, '_metric_buffer', None)
                if _mb is not None:
                    _mb.add_scalar('id_sim', self._last_id_sim, weight=denom)
                    _mb.add_scalar('identity_loss', self._last_identity_loss, weight=denom)
                    _mb.add_scalar('identity_loss_applied', self._last_identity_loss_applied, weight=denom)
                    _ct = getattr(self, '_last_id_clean_target', None)
                    _cd = getattr(self, '_last_id_clean_delta', None)
                    if _ct is not None:
                        _mb.add_scalar('id_clean_target', _ct, weight=denom)
                    if _cd is not None:
                        _mb.add_scalar('id_clean_delta', _cd, weight=denom)
            return applied
        self._last_identity_loss = 0.0
        return 0.0

    # ------------------------------------------------------------------
    # Subject-mask region weighting (auto-masking) -- Phase 3
    # ------------------------------------------------------------------

    def _bind_background_keep(self):
        """Fail closed: train.background_kept runs only where every consumer of the primary prediction is known to
        handle a thinned one (an allowlist; see toolkit/token_thinning.py)."""
        frac = getattr(self.train_config, 'background_kept', None)
        if frac is None:
            return
        tc = self.train_config
        problems = []
        arch = getattr(self.model_config, 'arch', None)
        if arch != 'krea2':
            problems.append(f"model arch {arch!r} (Krea 2 only)")
        if int(tc.batch_size) != 1:
            problems.append(f"batch_size {tc.batch_size} (1 only)")
        if getattr(self.sd, 'is_edit', False):
            problems.append("edit / reference training")
        for flag in ('do_cfg', 'match_noise_norm', 'correct_pred_norm', 'train_turbo', 'inverted_mask_prior'):
            if getattr(tc, flag, False):
                problems.append(f"train.{flag}")
        if getattr(tc, 'loss_type', None) == 'mean_flow':
            problems.append("loss_type mean_flow")
        if getattr(tc, 'timestep_type', None) == 'next_sample':
            problems.append("timestep_type next_sample")
        if getattr(tc, 'diffusion_feature_extractor_path', None) or self.dfe is not None:
            problems.append("diffusion feature extractor")
        if self.do_guided_loss:
            problems.append("guided loss")
        if getattr(self, 'isolation_config', None) is not None:
            problems.append("identity_isolation")
        # bind_dopsd stamps settings on the model even when D-OPSD is off
        if getattr(getattr(self.sd, 'dopsd_settings', None), 'enabled', False):
            problems.append("D-OPSD")
        anchors = [f for f in enabled_image_only_perceptual_features(self) if f != 'subject_mask']
        if anchors:
            problems.append("perceptual anchors decode the full prediction: " + ", ".join(anchors))
        smc = getattr(self, 'subject_mask_config', None)
        has_dataset_masks = any(
            getattr(d, 'mask_path', None) is not None or getattr(d, 'alpha_mask', False)
            for d in (self.datasets or [])
        )
        if not (smc is not None and smc.enabled) and not has_dataset_masks:
            problems.append("no masks: enable subject_mask or give the datasets a mask_path")
        if problems:
            raise ValueError("train.background_kept can't run with: " + "; ".join(problems))
        self._background_keep_stats = {"steps": 0, "thinned": 0, "kept": 0, "tokens": 0}
        print_acc(
            f"[background_kept] {frac:g} of the background per step (reweight="
            f"{bool(tc.background_kept_reweight)}), subject from "
            f"{'subject_mask' if smc is not None and smc.enabled else 'dataset masks'}"
        )

    def _plan_background_keep(self, batch, noisy_latents):
        """This step's BackgroundKeep for the primary prediction, or None (the step runs whole)."""
        frac = getattr(self.train_config, 'background_kept', None)
        if frac is None or noisy_latents.dim() != 4 or noisy_latents.shape[0] != 1:
            return None
        if getattr(batch, 'unconditional_latents', None) is not None:
            return None  # guided-loss path: its passes aren't keep-aware
        person = None
        smc = getattr(self, 'subject_mask_config', None)
        sm = getattr(batch, 'subject_masks', None)
        if smc is not None and smc.enabled and sm is not None and bool(sm[0].any()):
            person = sm[0]
        elif getattr(batch, 'mask_tensor', None) is not None:
            person = batch.mask_tensor[0]
        if person is None:
            return None
        net = self.sd.unet
        cfg = getattr(net, 'config', None) or getattr(getattr(net, '_orig_mod', None), 'config', None)
        patch = int(getattr(cfg, 'patch', 0) or 0)
        if patch < 1:
            raise ValueError("background_kept: can't read the transformer's patch size")
        seed = getattr(self.train_config, 'seed', None)
        gen = step_generator(0 if seed is None else int(seed), int(self.step_num))
        return plan_background_keep(person, tuple(noisy_latents.shape[-2:]), patch, frac, gen)

    def _log_background_keep(self, plan):
        st = getattr(self, '_background_keep_stats', None)
        if st is None:
            return
        st["steps"] += 1
        if plan is not None and plan.keep is not None:
            st["thinned"] += 1
            st["kept"] += int(plan.keep.numel())
            st["tokens"] += plan.n_tokens
        s = st["steps"]
        if s in (1, 10) or s % 100 == 0:
            now = (f"{int(plan.keep.numel())}/{plan.n_tokens} image tokens (core {plan.n_core})"
                   if plan is not None and plan.keep is not None else "whole picture")
            mean = (f"{st['kept'] / st['thinned']:.0f}/{st['tokens'] / st['thinned']:.0f}"
                    if st["thinned"] else "-")
            print_acc(f"[background_kept] step {s}: {now}; thinned {st['thinned']}/{s} steps, mean kept {mean}")

    def _build_subject_mask_weight(self, batch, latent_shape, dtype=None):
        """Build a per-latent region weight map from cached subject masks.

        Returns ``None`` (no-op) when auto-masking is disabled, no masks are
        present, or all of background/clothing/body/subject_person/others_person
        loss weights resolve to None. Otherwise a ``(B, C_lat, lat_h, lat_w)``
        float tensor composed multiplicatively: weight_map = ones; *=
        where(person, 1, bg_w); *= where(clothing, clothing_w, 1); *=
        where(body, body_w, 1); *= where(subject_person, subj_w, 1); *=
        where(others_person, others_w, 1). The identity-matched regions require
        subject_mask.subject_identity_dataset (masks stay None otherwise).
        Per-item weight resolution: non-None per-dataset override > non-None
        global > None.
        """
        import torch.nn.functional as _F
        smc = self.subject_mask_config
        if smc is None or not smc.enabled:
            return None
        person = getattr(batch, 'subject_masks', None)
        body = getattr(batch, 'body_masks', None)
        clothing = getattr(batch, 'clothing_masks', None)
        subject_person = getattr(batch, 'subject_person_masks', None)
        others_person = getattr(batch, 'others_person_masks', None)
        if person is None and body is None and clothing is None \
                and subject_person is None and others_person is None:
            return None

        B = len(batch.file_items)
        if len(latent_shape) != 4:
            raise ValueError(
                f"subject_mask auto-masking supports 4D image latents only; got a "
                f"{len(latent_shape)}-D latent shape. Disable subject_mask for video jobs."
            )
        _, C, lat_h, lat_w = latent_shape
        device = self.device_torch

        def _per_item(global_val, attr_name):
            lst = getattr(batch, attr_name + '_list', None)
            if lst is None:
                return [global_val] * B
            return [(v if v is not None else global_val) for v in lst]

        bg = _per_item(smc.background_loss_weight, 'background_loss_weight')
        cl = _per_item(smc.clothing_loss_weight, 'clothing_loss_weight')
        bd = _per_item(smc.body_loss_weight, 'body_loss_weight')
        sp = _per_item(getattr(smc, 'subject_person_loss_weight', None), 'subject_person_loss_weight')
        op = _per_item(getattr(smc, 'others_person_loss_weight', None), 'others_person_loss_weight')
        # Identity weights are strictly mask-gated: without cached identity
        # masks (subject_identity_dataset unset, or a fully unmatched batch)
        # they no-op instead of producing an all-ones weight map.
        if subject_person is None:
            sp = [None] * B
        if others_person is None:
            op = [None] * B
        if all(w is None for w in bg) and all(w is None for w in cl) and all(w is None for w in bd) \
                and all(w is None for w in sp) and all(w is None for w in op):
            return None

        def _resize_mask(stacked):
            if stacked is None:
                return None
            m = stacked.to(device=device, dtype=torch.float32)
            return _F.interpolate(m, size=(lat_h, lat_w), mode='nearest')

        person_lat = _resize_mask(person)
        body_lat = _resize_mask(body)
        clothing_lat = _resize_mask(clothing)
        subject_lat = _resize_mask(subject_person)
        others_lat = _resize_mask(others_person)
        weight_map = torch.ones((B, 1, lat_h, lat_w), device=device, dtype=torch.float32)

        for i in range(B):
            if bg[i] is not None and person_lat is not None:
                weight_map[i] = weight_map[i] * torch.where(
                    person_lat[i] > 0.5, torch.ones_like(person_lat[i]), torch.full_like(person_lat[i], float(bg[i]))
                )
            if cl[i] is not None and clothing_lat is not None:
                weight_map[i] = weight_map[i] * torch.where(
                    clothing_lat[i] > 0.5, torch.full_like(clothing_lat[i], float(cl[i])), torch.ones_like(clothing_lat[i])
                )
            if bd[i] is not None and body_lat is not None:
                weight_map[i] = weight_map[i] * torch.where(
                    body_lat[i] > 0.5, torch.full_like(body_lat[i], float(bd[i])), torch.ones_like(body_lat[i])
                )
            if sp[i] is not None and subject_lat is not None:
                weight_map[i] = weight_map[i] * torch.where(
                    subject_lat[i] > 0.5, torch.full_like(subject_lat[i], float(sp[i])), torch.ones_like(subject_lat[i])
                )
            if op[i] is not None and others_lat is not None:
                weight_map[i] = weight_map[i] * torch.where(
                    others_lat[i] > 0.5, torch.full_like(others_lat[i], float(op[i])), torch.ones_like(others_lat[i])
                )

        if dtype is not None:
            weight_map = weight_map.to(dtype)
        return weight_map.expand(B, C, lat_h, lat_w).contiguous()

    def _build_body_restrict_mask(self, batch, spatial_shape):
        """Per-sample body-restriction mask for perceptual anchors.

        Returns ``None`` when disabled or no item opts into
        ``perceptual_restrict_to_body``. Otherwise ``(B, H, W)`` float: 1.0
        inside the body, 0.0 outside; items that didn't opt in are all-ones.
        """
        import torch.nn.functional as _F
        smc = self.subject_mask_config
        if smc is None or not smc.enabled:
            return None
        body = getattr(batch, 'body_masks', None)
        if body is None:
            return None
        g_restrict = bool(getattr(smc, 'perceptual_restrict_to_body', False))
        per_item = [
            (v if v is not None else g_restrict)
            for v in getattr(batch, 'perceptual_restrict_to_body_list', [])
        ]
        if not any(per_item):
            return None
        _, H, W = spatial_shape
        B = len(per_item)
        body_f = body.to(torch.float32)
        body_f = _F.interpolate(body_f, size=(H, W), mode='nearest').squeeze(1)  # (B, H, W)
        restrict_vec = torch.tensor(
            [1.0 if v else 0.0 for v in per_item], dtype=torch.float32, device=body_f.device
        ).view(B, 1, 1)
        return restrict_vec * body_f + (1.0 - restrict_vec) * torch.ones_like(body_f)

    # ------------------------------------------------------------------
    # Body-shape anchor (HybrIK SMPL betas) -- Phase 3
    # ------------------------------------------------------------------

    def _body_shape_should_cache(self) -> bool:
        cfg = self.body_shape_config
        if cfg is None:
            return False
        return cfg.loss_weight > 0 or any(
            body_shape_active_for_dataset(cfg, dc) for dc in self.dataset_configs
        )

    def _body_shape_loss_active(self) -> bool:
        return self._body_shape_should_cache()

    def _load_body_shape_perceptor(self):
        if getattr(self, '_body_shape_perceptor', None) is not None:
            return self._body_shape_perceptor
        from toolkit.body_shape import DifferentiableBodyShapeEncoder
        self._body_shape_perceptor = DifferentiableBodyShapeEncoder(device=self.device_torch)
        return self._body_shape_perceptor

    def _cache_body_shape_gt_pass(self):
        from toolkit.body_shape import cache_body_shape
        cfg = self.body_shape_config
        encoder = self._load_body_shape_perceptor()

        def _ds_bs_active(dc):
            return body_shape_active_for_dataset(cfg, dc)

        for loader in (self.data_loader, self.data_loader_reg):
            if loader is None:
                continue
            for dataset in get_dataloader_datasets(loader):
                if not _ds_bs_active(dataset.dataset_config):
                    continue
                cache_body_shape(retain_mutable_items(dataset.file_list), cfg, encoder=encoder)

    def _compute_body_shape_anchor_loss(self, noise_pred, noisy_latents, timesteps, batch):
        """Live decode + HybrIK forward + L1 on 10 SMPL betas (cosine-gated)."""
        from toolkit.body_shape_loss import compute_body_shape_loss

        cfg = self.body_shape_config
        ref_bs = getattr(batch, 'body_shape_gt', None)
        if ref_bs is None:
            return 0.0
        encoder = getattr(self, '_body_shape_perceptor', None)
        if encoder is None:
            encoder = self._load_body_shape_perceptor()

        num_t = self.sd.noise_scheduler.config.num_train_timesteps
        t_ratio = (timesteps.float() / num_t)
        is_reg = batch.get_is_reg_list()
        per_ds_w = getattr(batch, 'body_shape_loss_weight_list', None)
        has_per_ds = per_ds_w is not None and any(w is not None for w in per_ds_w)
        global_w = cfg.loss_weight
        min_t_list = getattr(batch, 'body_shape_loss_min_t_list', None)
        max_t_list = getattr(batch, 'body_shape_loss_max_t_list', None)
        min_cos_list = getattr(batch, 'body_shape_loss_min_cos_list', None)

        B = noise_pred.shape[0]
        weights, valid = [], torch.zeros(B, dtype=torch.bool, device=self.device_torch)
        for i in range(B):
            w = per_ds_w[i] if (has_per_ds and per_ds_w[i] is not None) else global_w
            weights.append(float(w or 0.0))
            if is_reg[i] or weights[i] <= 0.0:
                continue
            if ref_bs[i].abs().sum().item() == 0.0:
                continue
            lo = float(min_t_list[i]) if (min_t_list and min_t_list[i] is not None) else cfg.loss_min_t
            hi = float(max_t_list[i]) if (max_t_list and max_t_list[i] is not None) else cfg.loss_max_t
            tr = float(t_ratio[i].item())
            if not (lo <= tr <= hi):
                continue
            valid[i] = True

        if not valid.any():
            self._last_body_shape_loss = 0.0
            return 0.0

        t_b = t_ratio.view(-1, 1, 1, 1)
        if getattr(self.sd, 'is_flow_matching', True):
            x0 = noisy_latents - t_b * noise_pred
        else:
            _ac = self.sd.noise_scheduler.alphas_cumprod.to(
                device=timesteps.device, dtype=noisy_latents.dtype
            )[timesteps.long()].view(-1, 1, 1, 1)
            _sa = _ac.sqrt()
            _s1ma = (1.0 - _ac).sqrt()
            if getattr(self.sd, 'prediction_type', None) == 'v_prediction':
                x0 = _sa * noisy_latents - _s1ma * noise_pred
            else:
                x0 = (noisy_latents - _s1ma * noise_pred) / _sa.clamp(min=1e-8)

        if next(self.sd.vae.parameters()).device != self.device_torch:
            self.sd.vae.to(self.device_torch)
        decoded = self.sd.decode_latents(x0, device=self.device_torch, dtype=self.sd.vae_torch_dtype)
        pixels = ((decoded.float() + 1.0) * 0.5).clamp(0, 1)

        idx_map = [i for i in range(B) if valid[i]]
        ref_subset = ref_bs[idx_map].to(pixels.device, dtype=torch.float32)
        # Full-frame bbox so the live crop matches the cached GT, which is
        # encoded from the whole image (encode(None) -> full frame, squared
        # by resize). forward(None) would center-square crop instead and cut
        # a portrait's head/feet that the GT betas were measured with.
        _, _, px_h, px_w = pixels.shape
        full_frame = [[0.0, 0.0, float(px_w), float(px_h)]] * len(idx_map)
        gen_betas = encoder(pixels[idx_map], person_bboxes=full_frame)  # (V, 10)
        l1, cos = compute_body_shape_loss(gen_betas, ref_subset)

        cos_threshold = torch.tensor(
            [float(min_cos_list[i]) if (min_cos_list and min_cos_list[i] is not None) else cfg.loss_min_cos
             for i in idx_map],
            device=pixels.device, dtype=torch.float32,
        )
        gate = (cos > cos_threshold)
        bs_weight = t_ratio[idx_map]
        per_sample = l1 * bs_weight * gate.float()
        w_tensor = torch.tensor(
            [weights[i] for i in idx_map], device=pixels.device, dtype=torch.float32,
        )
        n_valid = max(int(gate.sum().item()), 1)
        applied = (per_sample * w_tensor).sum() / n_valid
        self._last_body_shape_loss_applied = float(applied.detach().item())
        with torch.no_grad():
            self._last_body_shape_cos = float((cos * gate.float()).sum().item() / n_valid)
            self._last_body_shape_loss = float((l1 * gate.float()).sum().item() / n_valid)
            self._last_body_shape_gated_pct = float(gate.float().mean().item())
            # t-binned body-shape cosine (canonical body_shape/sim/tNN).
            _bsh_bins = getattr(self, '_bsh_sim_bins', None)
            if _bsh_bins is not None:
                for j in range(cos.shape[0]):
                    if gate[j]:
                        _tv = float(t_ratio[idx_map[j]].item())
                        _bs = int(_tv * 10) / 10.0
                        self._bin_update(_bsh_bins, f'bsh_sim_t{int(_bs * 100):02d}', float(cos[j].item()))
        return applied

    # ------------------------------------------------------------------
    # VAE-anchor (Flux 2 VAE perceptual) -- Phase 3
    # ------------------------------------------------------------------

    def _vae_anchor_should_cache(self) -> bool:
        cfg = self.vae_anchor_config
        if cfg is None:
            return False
        return cfg.loss_weight > 0 or any(
            vae_anchor_active_for_dataset(cfg, dc) for dc in self.dataset_configs
        )

    def _vae_anchor_loss_active(self) -> bool:
        return self._vae_anchor_should_cache()

    def _load_vae_anchor_perceptor(self):
        if getattr(self, '_vae_anchor_encoder', None) is not None:
            return self._vae_anchor_encoder
        from toolkit.vae_anchor import VAEAnchorEncoder
        cfg = self.vae_anchor_config
        enc = VAEAnchorEncoder(vae_path=getattr(cfg, 'vae_model_path', ''))
        enc.load(device=self.device_torch, dtype=torch.float32)
        self._vae_anchor_encoder = enc
        return enc

    def _cache_vae_anchor_gt_pass(self):
        from toolkit.vae_anchor import cache_vae_anchor
        cfg = self.vae_anchor_config
        encoder = self._load_vae_anchor_perceptor()
        for loader in (self.data_loader, self.data_loader_reg):
            if loader is None:
                continue
            for dataset in get_dataloader_datasets(loader):
                if not vae_anchor_active_for_dataset(cfg, dataset.dataset_config):
                    continue
                cache_vae_anchor(retain_mutable_items(dataset.file_list), cfg, encoder=encoder)

    def _compute_vae_anchor_anchor_loss(self, noise_pred, noisy_latents, timesteps, batch):
        """Live decode (training VAE) + Flux 2 encode + multi-scale cosine feature loss."""
        from toolkit.vae_anchor import VAEAnchorEncoder, FEATURE_LEVELS

        cfg = self.vae_anchor_config
        ref_features = getattr(batch, 'vae_anchor_features', None)
        if not ref_features:
            return 0.0
        encoder = getattr(self, '_vae_anchor_encoder', None)
        if encoder is None:
            encoder = self._load_vae_anchor_perceptor()

        num_t = self.sd.noise_scheduler.config.num_train_timesteps
        t_ratio = (timesteps.float() / num_t)
        is_reg = batch.get_is_reg_list()
        per_ds_w = getattr(batch, 'vae_anchor_loss_weight_list', None)
        has_per_ds = per_ds_w is not None and any(w is not None for w in per_ds_w)
        global_w = cfg.loss_weight
        min_t_list = getattr(batch, 'vae_anchor_loss_min_t_list', None)
        max_t_list = getattr(batch, 'vae_anchor_loss_max_t_list', None)

        B = noise_pred.shape[0]
        weights, valid = [], torch.zeros(B, dtype=torch.bool, device=self.device_torch)
        for i in range(B):
            w = per_ds_w[i] if (has_per_ds and per_ds_w[i] is not None) else global_w
            weights.append(float(w or 0.0))
            if is_reg[i] or weights[i] <= 0.0:
                continue
            # ref valid if all levels present and non-zero
            ref_ok = all(
                ref_features[lv][i].abs().sum().item() > 0
                for lv in FEATURE_LEVELS if lv in ref_features
            ) if ref_features else False
            if not ref_ok:
                continue
            lo = float(min_t_list[i]) if (min_t_list and min_t_list[i] is not None) else cfg.loss_min_t
            hi = float(max_t_list[i]) if (max_t_list and max_t_list[i] is not None) else cfg.loss_max_t
            tr = float(t_ratio[i].item())
            if not (lo <= tr <= hi):
                continue
            valid[i] = True

        if not valid.any():
            self._last_vae_anchor_loss = 0.0
            return 0.0

        t_b = t_ratio.view(-1, 1, 1, 1)
        if getattr(self.sd, 'is_flow_matching', True):
            x0 = noisy_latents - t_b * noise_pred
        else:
            _ac = self.sd.noise_scheduler.alphas_cumprod.to(
                device=timesteps.device, dtype=noisy_latents.dtype
            )[timesteps.long()].view(-1, 1, 1, 1)
            _sa = _ac.sqrt()
            _s1ma = (1.0 - _ac).sqrt()
            if getattr(self.sd, 'prediction_type', None) == 'v_prediction':
                x0 = _sa * noisy_latents - _s1ma * noise_pred
            else:
                x0 = (noisy_latents - _s1ma * noise_pred) / _sa.clamp(min=1e-8)

        if next(self.sd.vae.parameters()).device != self.device_torch:
            self.sd.vae.to(self.device_torch)
        decoded = self.sd.decode_latents(x0, device=self.device_torch, dtype=self.sd.vae_torch_dtype)
        if decoded.shape[1] != 3:
            raise ValueError(
                f"VAE-anchor loss decoded {decoded.shape[1]} channels through the "
                "training VAE; the frozen Flux 2 anchor encoder requires 3-channel "
                "RGB. Disable model.model_kwargs.rgba (Qwen-Image 2.1 decodes 4 "
                "channels when on) or set the VAE-anchor weight to 0."
            )
        pixels = ((decoded.float() + 1.0) * 0.5).clamp(0, 1)

        idx_map = [i for i in range(B) if valid[i]]
        pixel_input = (pixels[idx_map] * 2.0 - 1.0)  # [0,1] -> [-1,1] for the Flux encoder
        with torch.amp.autocast('cuda', enabled=False):
            _, pred_features = encoder.encode_with_features(pixel_input.float())
        ref_subset = {lv: ref_features[lv][idx_map].to(pixels.device, dtype=torch.float32)
                      for lv in FEATURE_LEVELS if lv in ref_features}
        loss_per_sample, _per_level = VAEAnchorEncoder.compute_loss(pred_features, ref_subset)

        w_tensor = torch.tensor(
            [weights[i] for i in idx_map], device=pixels.device, dtype=torch.float32,
        )
        n_valid = len(idx_map)
        applied = (loss_per_sample * w_tensor).sum() / max(n_valid, 1)
        self._last_vae_anchor_loss_applied = float(applied.detach().item())
        with torch.no_grad():
            self._last_vae_anchor_loss = float(loss_per_sample.mean().item())
            # Per-level decomposition (canonical vae_anchor/level/*), logged
            # directly like depth/* so each value commits at its own step.
            if _per_level:
                _va_logger = getattr(self, 'logger', None)
                if _va_logger is not None:
                    _va_logger.log({f'vae_anchor/level/{lv}': float(v) for lv, v in _per_level.items()})
        return applied

    def hook_before_train_loop(self):
        super().hook_before_train_loop()
        self._token_keep = None
        self._background_keep_stats = None
        self._bind_background_keep()
        # Video items are incompatible with every image-only perceptual
        # feature (their GT caches Image.open each item and would crash first,
        # after loading DA2/Sapiens/etc.). Reject before any preflight or
        # cache pass can touch the file.
        _video_features = enabled_image_only_perceptual_features(self)
        if _video_features and dataloader_has_video_items(
            (self.data_loader, self.data_loader_reg)
        ):
            raise ValueError(
                f"{', '.join(_video_features)} support image datasets only, but "
                "video items are present in the training or reg datasets. "
                "Remove the video datasets or disable these features."
            )
        # Shared Qwen-Image 2.1 differentiable-decode preflight inputs: the
        # arch's pixel limit (qwen_image_2 tiles above it) and the exact bucket
        # geometry the loaders already built, per aux anchor's active datasets.
        _aux_decode_pixel_limit = getattr(
            self.sd, 'get_differentiable_decode_pixel_limit', lambda: None
        )()

        def _aux_max_active_bucket_pixels(active_for_dataset_fn):
            if _aux_decode_pixel_limit is None:
                return None
            best = None
            for loader in (self.data_loader, self.data_loader_reg):
                if loader is None:
                    continue
                for dataset in get_dataloader_datasets(loader):
                    if not active_for_dataset_fn(dataset.dataset_config):
                        continue
                    for bucket in getattr(dataset, 'buckets', {}).values():
                        pixels = bucket.width * bucket.height
                        if best is None or pixels > best:
                            best = pixels
            return best

        def _aux_active(not_reg_active_fn):
            # reg rows never reach the differentiable decode, so reg datasets
            # are exempt from the per-anchor bucket scan (matches the
            # preflight-internal resolution fallback).
            return lambda dc: not getattr(dc, 'is_reg', False) and not_reg_active_fn(dc)

        self.depth_consistency_config = preflight_depth_consistency(
            self.depth_consistency_config,
            self.dataset_configs,
            getattr(self.sd.model_config, 'arch', None),
            self.model_config.low_vram,
            _aux_decode_pixel_limit,
            _aux_max_active_bucket_pixels(_aux_active(
                lambda dc: depth_active_for_dataset(self.depth_consistency_config, dc)
            )),
        )
        # Fresh start for a re-run / reattempt: preview cadence counts DEPTH
        # steps, so a stale counter would desync the tile cadence.
        self._depth_step_count = 0
        # Depth-GT caching pass: runs AFTER preflight and AFTER dataloaders
        # exist. Fully inert when depth is inactive (no DA2 import, no perceptor
        # load, no file-item stamping). The VAE round-trip pulls the VAE back
        # onto the device when latents were cached.
        if self._depth_should_cache():
            self._cache_depth_gt_pass()
        # Normal-anchor preflight + GT caching pass. Fully inert when normal is
        # inactive (no Sapiens import, no perceptor load, no stamping). Normal
        # GT is computed from the raw source image -- no VAE round-trip.
        self.normal_config = preflight_normal_id(
            self.normal_config, self.dataset_configs,
            getattr(self.sd.model_config, 'arch', None),
            self.model_config.low_vram,
            _aux_decode_pixel_limit,
            _aux_max_active_bucket_pixels(_aux_active(
                lambda dc: normal_active_for_dataset(self.normal_config, dc)
            )),
        )
        self._normal_step_count = 0
        if self._normal_should_cache():
            self._cache_normal_gt_pass()
        # Body-proportion preflight + GT caching pass. Fully inert when inactive.
        self.body_proportion_config = preflight_body_proportion(
            self.body_proportion_config, self.dataset_configs,
            getattr(self.sd.model_config, 'arch', None),
            self.model_config.low_vram,
            _aux_decode_pixel_limit,
            _aux_max_active_bucket_pixels(_aux_active(
                lambda dc: body_proportion_active_for_dataset(self.body_proportion_config, dc)
            )),
        )
        if self._body_proportion_should_cache():
            self._cache_body_proportion_gt_pass()
        # Face-identity preflight + GT caching pass. Fully inert when inactive;
        # the lazy import raises a clean ImportError if deps are missing.
        self.face_id_config = preflight_face_id(
            self.face_id_config, self.dataset_configs,
            getattr(self.sd.model_config, 'arch', None),
            self.model_config.low_vram,
            _aux_decode_pixel_limit,
            _aux_max_active_bucket_pixels(_aux_active(
                lambda dc: face_identity_active_for_dataset(self.face_id_config, dc)
            )),
        )
        if self._face_identity_should_cache():
            self._cache_face_identity_gt_pass()
        # Body-shape preflight + GT caching pass.
        self.body_shape_config = preflight_body_shape(
            self.body_shape_config, self.dataset_configs,
            getattr(self.sd.model_config, 'arch', None),
            self.model_config.low_vram,
            _aux_decode_pixel_limit,
            _aux_max_active_bucket_pixels(_aux_active(
                lambda dc: body_shape_active_for_dataset(self.body_shape_config, dc)
            )),
        )
        if self._body_shape_should_cache():
            self._cache_body_shape_gt_pass()
        # VAE-anchor preflight + GT caching pass. Same shared Qwen-Image 2.1
        # differentiable-decode inputs as the other anchors (the bucket scan
        # reuses vae_anchor_active_for_dataset, which already exempts reg).
        self.vae_anchor_config = preflight_vae_anchor(
            self.vae_anchor_config, self.dataset_configs,
            getattr(self.sd.model_config, 'arch', None),
            self.model_config.low_vram,
            _aux_decode_pixel_limit,
            _aux_max_active_bucket_pixels(
                lambda dc: vae_anchor_active_for_dataset(self.vae_anchor_config, dc)
            ),
        )
        if self._vae_anchor_should_cache():
            self._cache_vae_anchor_gt_pass()
        # Auto-masking (YOLO + SAM 2 + SegFormer): cache person/body/clothing
        # masks when subject_mask is enabled. Fully inert (no model downloads,
        # no extraction) when disabled.
        if self.subject_mask_config is not None and self.subject_mask_config.enabled:
            from toolkit.subject_mask import (build_subject_reference, cache_subject_masks,
                                              release_face_detector)
            _sm_cfg = self.subject_mask_config
            _sm_identity_ds = getattr(_sm_cfg, 'subject_identity_dataset', None)
            _sm_all_datasets = []
            for loader in (self.data_loader, self.data_loader_reg):
                if loader is not None:
                    _sm_all_datasets.extend(get_dataloader_datasets(loader))
            # Identity weights ride on the global config OR on individual
            # datasets; either way the reference identity is required, or the
            # loss helper silently disables them for the whole run.
            if not _sm_identity_ds and _sm_identity_weights_present(_sm_cfg, _sm_all_datasets):
                raise ValueError(
                    "subject_mask.subject_person_loss_weight / others_person_loss_weight "
                    "(set globally or on a dataset) require subject_mask."
                    "subject_identity_dataset (the solo-subject dataset folder "
                    "whose faces define the reference identity)."
                )
            _subject_ref = None
            if _sm_identity_ds:
                # Resolve the identity dataset by folder across ALL datasets,
                # matching each file item's own source config so pooled
                # datasets resolve their per-folder members correctly.
                def _norm_p(p):
                    return os.path.normcase(os.path.normpath(os.path.abspath(p))) if p else None

                _wanted = _norm_p(_sm_identity_ds)
                _ref_items = []
                _seen_paths = set()
                _candidate_paths = set()
                for dataset in _sm_all_datasets:
                    for fi in dataset.file_list:
                        dc = getattr(fi, 'dataset_config', None)
                        if dc is None:
                            continue
                        for p in (getattr(dc, 'dataset_path', None), getattr(dc, 'folder_path', None)):
                            if p:
                                _candidate_paths.add(p)
                                if _norm_p(p) == _wanted:
                                    _ref_items.append(fi)
                                    _seen_paths.add(p)
                                    break
                if not _ref_items:
                    raise ValueError(
                        f"subject_mask.subject_identity_dataset does not match any dataset "
                        f"folder: {_sm_identity_ds!r}. Available: "
                        f"{sorted(_candidate_paths)}"
                    )
                print_acc(f"Auto-masking: building subject identity reference from "
                          f"{len(_ref_items)} images of {_sm_identity_ds}")
                _subject_ref = build_subject_reference(_ref_items)
            print_acc("Auto-masking: Extracting and caching subject masks...")
            _sm_preview_dir = os.path.join(self.save_root, 'subject_mask_previews')
            try:
                for dataset in _sm_all_datasets:
                    cache_subject_masks(retain_mutable_items(dataset.file_list), self.subject_mask_config,
                                        preview_dir=_sm_preview_dir,
                                        subject_reference=_subject_ref)
            finally:
                if _subject_ref is not None:
                    release_face_detector()
        # Cross-check: depth mask_source subject|body requires subject_mask enabled.
        if (self.depth_consistency_config is not None
                and self.depth_consistency_config.loss_weight > 0
                and self.depth_consistency_config.mask_source != 'none'
                and not (self.subject_mask_config is not None and self.subject_mask_config.enabled)):
            raise ValueError(
                f"depth_consistency.mask_source={self.depth_consistency_config.mask_source!r} "
                "requires subject_mask.enabled: true (enable the auto-masking section)."
            )
        if self.is_caching_text_embeddings:
            # make sure model is on cpu for this part so we don't oom.
            self.sd.unet.to('cpu')
        
        # cache unconditional embeds (blank prompt); text-generating models have no text encoder
        if not getattr(self.sd, 'is_llm', False):
            uncond_path = self._static_embed_cache_path(
                'uncond', self.train_config.unconditional_prompt or ''
            )
            cached_uncond = self._load_static_embed(uncond_path)
            if cached_uncond is not None:
                self.unconditional_embeds = cached_uncond.to(
                    self.device_torch,
                    dtype=self.sd.torch_dtype
                ).detach()
            else:
                with torch.no_grad():
                    self.unconditional_embeds = self.encode_static_prompt(
                        [self.train_config.unconditional_prompt],
                        long_prompts=self.do_long_prompts,
                    ).to(
                        self.device_torch,
                        dtype=self.sd.torch_dtype
                    ).detach()
                    self._save_static_embed(uncond_path, self.unconditional_embeds)
        
        if self.train_config.do_prior_divergence:
            self.do_prior_prediction = True
        settings = getattr(self.sd, "dopsd_settings", None)
        if (
            getattr(self.sd, "dopsd_enabled", False)
            and settings is not None
            and settings.self_ref
            and not settings.identity_first
        ):
            # D-OPSD: the teacher (prior) prediction is the training target
            self.do_prior_prediction = True
        # move vae to device if we did not cache latents
        if self.sd.vae is not None:
            if not self.is_latents_cached:
                self.sd.vae.eval()
                self.sd.vae.to(self.device_torch)
            else:
                # offload it. Already cached
                self.sd.vae.to('cpu')
                flush()
        if self.sd.noise_scheduler is not None:
            add_all_snr_to_noise_scheduler(self.sd.noise_scheduler, self.device_torch)
        if self.adapter is not None:
            self.adapter.to(self.device_torch)

            # check if we have regs and using adapter and caching clip embeddings
            has_reg = self.datasets_reg is not None and len(self.datasets_reg) > 0
            is_caching_clip_embeddings = self.datasets is not None and any([self.datasets[i].cache_clip_vision_to_disk for i in range(len(self.datasets))])

            if has_reg and is_caching_clip_embeddings:
                # we need a list of unconditional clip image embeds from other datasets to handle regs
                unconditional_clip_image_embeds = []
                datasets = get_dataloader_datasets(self.data_loader)
                for i in range(len(datasets)):
                    unconditional_clip_image_embeds += datasets[i].clip_vision_unconditional_cache

                if len(unconditional_clip_image_embeds) == 0:
                    raise ValueError("No unconditional clip image embeds found. This should not happen")

                self._clip_image_embeds_unconditional = unconditional_clip_image_embeds

        if self.train_config.negative_prompt is not None:
            if os.path.exists(self.train_config.negative_prompt):
                with open(self.train_config.negative_prompt, 'r') as f:
                    self.negative_prompt_pool = f.readlines()
                    # remove empty
                    self.negative_prompt_pool = [x.strip() for x in self.negative_prompt_pool if x.strip() != ""]
            else:
                # single prompt
                self.negative_prompt_pool = [self.train_config.negative_prompt]

        # handle unload text encoder
        if self.train_config.unload_text_encoder or self.is_caching_text_embeddings:
            print_acc("Caching embeddings and unloading text encoder")
            with torch.no_grad():
                if self.train_config.train_text_encoder:
                    raise ValueError("Cannot unload text encoder if training text encoder")
                # cache embeddings
                self.sd.text_encoder_to(self.device_torch)
                blank_path = self._static_embed_cache_path('blank', '')
                trigger_path = (
                    self._static_embed_cache_path('trigger', self.trigger_word)
                    if self.trigger_word is not None else None
                )
                self.cached_blank_embeds = self._load_static_embed(blank_path)
                if self.cached_blank_embeds is None:
                    self.cached_blank_embeds = self.encode_static_prompt("")
                    self._save_static_embed(blank_path, self.cached_blank_embeds)
                if self.trigger_word is not None:
                    self.cached_trigger_embeds = self._load_static_embed(trigger_path)
                    if self.cached_trigger_embeds is None:
                        self.cached_trigger_embeds = self.encode_static_prompt(self.trigger_word)
                        self._save_static_embed(trigger_path, self.cached_trigger_embeds)
                if self.train_config.diff_output_preservation and self.isolation_config is None:
                    # one static embed per class the job can condition on
                    classes = self._static_dop_classes()
                    self.cached_dop_class_embeds = {}
                    for class_name in classes:
                        dop_path = self._static_embed_cache_path('dop_class', class_name)
                        class_embeds = self._load_static_embed(dop_path)
                        if class_embeds is None:
                            class_embeds = self.encode_static_prompt(class_name)
                            self._save_static_embed(dop_path, class_embeds)
                        self.cached_dop_class_embeds[class_name] = class_embeds
                    if len(self.cached_dop_class_embeds) == 1:
                        self.diff_output_preservation_embeds = next(
                            iter(self.cached_dop_class_embeds.values())
                        )
                
                self.cache_sample_prompts()
                
                print_acc("\n***** UNLOADING TEXT ENCODER *****")
                if self.is_caching_text_embeddings:
                    print_acc("Embeddings cached to disk. We dont need the text encoder anymore")
                else:
                    print_acc("This will train only with a blank prompt or trigger word, if set")
                    print_acc("If this is not what you want, remove the unload_text_encoder flag")
                print_acc("***********************************")
                print_acc("")

                # unload the text encoder
                if self.is_caching_text_embeddings:
                    unload_text_encoder(self.sd)
                else:
                    # todo once every model is tested to work, unload properly. Though, this will all be merged into one thing.
                    # keep legacy usage for now. 
                    self.sd.text_encoder_to("cpu")
                flush()
        
        if self.train_config.blank_prompt_preservation and self.cached_blank_embeds is None:
            # make sure we have this if not unloading
            self.cached_blank_embeds = self.sd.encode_prompt("").to(
                self.device_torch,
                dtype=self.sd.torch_dtype
            ).detach()
        
        if self.train_config.diffusion_feature_extractor_path is not None:
            vae = self.sd.vae
            # if not (self.model_config.arch in ["flux"]) or self.sd.vae.__class__.__name__ == "AutoencoderPixelMixer":
            #     vae = self.sd.vae
            self.dfe = load_dfe(
                self.train_config.diffusion_feature_extractor_path, 
                vae=vae,
                sd=self.sd
            )
            self.dfe.to(self.device_torch)
            if hasattr(self.dfe, 'vision_encoder'):
                # must be set to train for gradient checkpointing to work
                self.dfe.vision_encoder.train()
                self.dfe.vision_encoder.gradient_checkpointing = True
            elif hasattr(self.dfe, 'model'):
                if hasattr(self.dfe.model, 'enable_gradient_checkpointing'): 
                    self.dfe.model.train()
                    self.dfe.model.enable_gradient_checkpointing()
                if hasattr(self.dfe.model, 'gradient_checkpointing_enable'): 
                    self.dfe.model.train()
                    self.dfe.model.gradient_checkpointing_enable()
                elif hasattr(self.dfe.model, 'gradient_checkpointing'):
                    self.dfe.model.train()
                    self.dfe.model.gradient_checkpointing = True
                else:
                    print_acc("Warning: Could not enable gradient checkpointing on diffusion feature extractor model.")
            else:
                self.dfe.eval()
                
            # enable gradient checkpointing on the vae
            if vae is not None and self.train_config.gradient_checkpointing:
                try:
                    vae.enable_gradient_checkpointing()
                    vae.train()
                except:
                    pass


    def process_output_for_turbo(self, pred, noisy_latents, timesteps, noise, batch):
        # to process turbo learning, we make one big step from our current timestep to the end
        # we then denoise the prediction on that remaining step and target our loss to our target latents
        # this currently only works on euler_a (that I know of). Would work on others, but needs to be coded to do so.
        # needs to be done on each item in batch as they may all have different timesteps
        batch_size = pred.shape[0]
        pred_chunks = torch.chunk(pred, batch_size, dim=0)
        noisy_latents_chunks = torch.chunk(noisy_latents, batch_size, dim=0)
        timesteps_chunks = torch.chunk(timesteps, batch_size, dim=0)
        latent_chunks = torch.chunk(batch.latents, batch_size, dim=0)
        noise_chunks = torch.chunk(noise, batch_size, dim=0)

        with torch.no_grad():
            # set the timesteps to 1000 so we can capture them to calculate the sigmas
            self.sd.noise_scheduler.set_timesteps(
                self.sd.noise_scheduler.config.num_train_timesteps,
                device=self.device_torch
            )
            train_timesteps = self.sd.noise_scheduler.timesteps.clone().detach()

            train_sigmas = self.sd.noise_scheduler.sigmas.clone().detach()

            # set the scheduler to one timestep, we build the step and sigmas for each item in batch for the partial step
            self.sd.noise_scheduler.set_timesteps(
                1,
                device=self.device_torch
            )

        denoised_pred_chunks = []
        target_pred_chunks = []

        for i in range(batch_size):
            pred_item = pred_chunks[i]
            noisy_latents_item = noisy_latents_chunks[i]
            timesteps_item = timesteps_chunks[i]
            latents_item = latent_chunks[i]
            noise_item = noise_chunks[i]
            with torch.no_grad():
                # stochastic train grids can repeat a timestep; first match
                # resolves duplicates deterministically instead of raising
                timestep_idx = [(train_timesteps == t).nonzero().view(-1)[0].item() for t in timesteps_item][0]
                single_step_timestep_schedule = [timesteps_item.squeeze().item()]
                # extract the sigma idx for our midpoint timestep
                sigmas = train_sigmas[timestep_idx:timestep_idx + 1].to(self.device_torch)

                end_sigma_idx = random.randint(timestep_idx, len(train_sigmas) - 1)
                end_sigma = train_sigmas[end_sigma_idx:end_sigma_idx + 1].to(self.device_torch)

                # add noise to our target

                # build the big sigma step. The to step will now be to 0 giving it a full remaining denoising half step
                # self.sd.noise_scheduler.sigmas = torch.cat([sigmas, torch.zeros_like(sigmas)]).detach()
                self.sd.noise_scheduler.sigmas = torch.cat([sigmas, end_sigma]).detach()
                # set our single timstep
                self.sd.noise_scheduler.timesteps = torch.from_numpy(
                    np.array(single_step_timestep_schedule, dtype=np.float32)
                ).to(device=self.device_torch)

                # set the step index to None so it will be recalculated on first step
                self.sd.noise_scheduler._step_index = None

            denoised_latent = self.sd.noise_scheduler.step(
                pred_item, timesteps_item, noisy_latents_item.detach(), return_dict=False
            )[0]

            residual_noise = (noise_item * end_sigma.flatten()).detach().to(self.device_torch, dtype=get_torch_dtype(
                self.train_config.dtype))
            # remove the residual noise from the denoised latents. Output should be a clean prediction (theoretically)
            denoised_latent = denoised_latent - residual_noise

            denoised_pred_chunks.append(denoised_latent)

        denoised_latents = torch.cat(denoised_pred_chunks, dim=0)
        # set the scheduler back to the original timesteps
        self.sd.noise_scheduler.set_timesteps(
            self.sd.noise_scheduler.config.num_train_timesteps,
            device=self.device_torch
        )

        output = denoised_latents / self.sd.vae.config['scaling_factor']
        output = self.sd.vae.decode(output).sample

        if self.train_config.show_turbo_outputs:
            # since we are completely denoising, we can show them here
            with torch.no_grad():
                show_tensors(output)

        # we return our big partial step denoised latents as our pred and our untouched latents as our target.
        # you can do mse against the two here  or run the denoised through the vae for pixel space loss against the
        # input tensor images.

        return output, batch.tensor.to(self.device_torch, dtype=get_torch_dtype(self.train_config.dtype))

    def _base_sigma(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Pre-shift base sigma per sample (1 = pure noise).

        timesteps/1000 is the post-shift sigma the latents were noised at.
        Models with a fixed training shift (MiniMax-H3: 12) expose
        timestep_to_base_sigma to undo it; others keep timesteps/1000.
        """
        sigma = timesteps.flatten().float() / 1000.0
        to_base = getattr(self.sd, 'timestep_to_base_sigma', None)
        if callable(to_base):
            return to_base(sigma)
        return sigma

    def _log_guidance_sigma_gate(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Per-sample gate. Logs batch-mean base_sigma and applied fraction.

        Base sigma is pre-shift (see _base_sigma). The gate skips the clean
        end of the draw (label-noisy steps), not high-noise timesteps.
        Returns a (B,) bool tensor; run the uncond probe when gate.any().
        """
        base_sigma = self._base_sigma(timesteps)
        gate = base_sigma >= float(self.train_config.guidance_loss_sigma_min)
        self.additional_logs['guidance/base_sigma'] = float(base_sigma.mean().item())
        self.additional_logs['guidance/applied'] = float(gate.float().mean().item())
        return gate

    @staticmethod
    def _sample_gate_view(gate: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return gate.to(device=ref.device).view(-1, *([1] * (ref.dim() - 1)))

    @staticmethod
    def _blend_sigma_gate(gate: torch.Tensor, corrected: torch.Tensor, plain: torch.Tensor) -> torch.Tensor:
        """Keep corrected on gated samples, plain elsewhere. No-op when gate.all()."""
        if bool(gate.all().item()):
            return corrected
        return torch.where(
            SDTrainer._sample_gate_view(gate, corrected),
            corrected,
            plain.to(device=corrected.device, dtype=corrected.dtype),
        )

    @staticmethod
    def _prediction_geometry_log(label: str, prediction: torch.Tensor, target: torch.Tensor):
        """Student-prediction vs target geometry. Keys stay teacher/{label}_* (musubi).

        On the D-OPSD path `target` is the frozen teacher prediction (noiseless
        regression label). If guidance loss also re-anchored `target` this step
        (unsupported combo), the reading guide does not apply.

        Reading guide: norm_ratio drifting above ~1.05 = early amplification/burn
        warning; a shrinking gap that is mostly residual_dc_rms means the model is
        learning the dataset palette, not content; at the MSE optimum per-sigma-bin
        cos and norm_ratio converge to a common value — their gap is remaining
        training distance.
        """
        student = prediction.detach()
        reference = target.detach()
        student_flat = student.reshape(-1)
        reference_flat = reference.reshape(-1)
        student_norm = student_flat.norm()
        reference_norm = reference_flat.norm()
        cos = torch.dot(student_flat, reference_flat) / (student_norm * reference_norm + 1e-12)
        norm_ratio = student_norm / (reference_norm + 1e-12)
        residual = student - reference
        dc_dims = tuple(range(2, residual.ndim))
        residual_dc = residual.mean(dim=dc_dims, keepdim=True) if dc_dims else residual.mean()
        # mean(ac^2) = mean(r^2) - mean(dc^2); do not materialize residual_ac.
        n = residual.numel()
        r2_mean = torch.dot(residual.reshape(-1), residual.reshape(-1)) / n
        dc2_mean = residual_dc.square().mean()
        packed = torch.stack((
            cos.reshape(()),
            norm_ratio.reshape(()),
            dc2_mean.sqrt().reshape(()),
            (r2_mean - dc2_mean).clamp(min=0).sqrt().reshape(()),
        )).float().cpu()
        cos_v, nr_v, dc_v, ac_v = packed.tolist()
        return {
            f"teacher/{label}_cos": cos_v,
            f"teacher/{label}_norm_ratio": nr_v,
            f"teacher/{label}_residual_dc_rms": dc_v,
            f"teacher/{label}_residual_ac_rms": ac_v,
        }



    @staticmethod
    def _decomposed_teacher_loss(loss, pred, target, settings):
        """Swap the elementwise teacher MSE for the magnitude/direction split
        (toolkit.h3_dopsd.decomposed_teacher_loss). Any per-sample weighting
        already on `loss` (scale_loss, timestep weights) is carried over as
        the ratio to the plain MSE, and the result is broadcast back to the
        elementwise shape so the rest of the pipeline is unchanged."""
        per_sample = decomposed_teacher_loss(
            pred, target, settings.loss_mag_weight, settings.loss_dc_weight
        )
        b = loss.shape[0]
        with torch.no_grad():
            plain = torch.nn.functional.mse_loss(
                pred.float(), target.float(), reduction="none"
            ).reshape(b, -1).mean(dim=1)
            ratio = loss.detach().float().reshape(b, -1).mean(dim=1) / plain.clamp(min=1e-12)
        per_sample = per_sample * ratio
        return per_sample.view(b, *([1] * (loss.ndim - 1))).expand_as(loss)

    @staticmethod
    def _mask_excluded_elements(
        values: Optional[torch.Tensor],
        weights: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Detach excluded elements before objective arithmetic.

        A zero/absent mask is an exclusion, not a request to evaluate a
        potentially non-finite model value and multiply it by zero later.
        ``torch.where`` selects a detached zero on excluded elements, so no
        NaN/Inf branch can contribute a value or gradient to the objective.
        """
        if values is None or not torch.is_tensor(values) or weights is None:
            return values
        weights = torch.as_tensor(
            weights, device=values.device, dtype=torch.float32
        )
        if weights.ndim == values.ndim - 1 and values.ndim >= 2:
            # Video losses are [B,C,T,H,W], while their masks arrive as
            # [B,C,H,W]; image masks use the channel axis.
            weights = weights.unsqueeze(2 if values.ndim == 5 else 1)
        try:
            weights = weights.expand_as(values)
        except RuntimeError:
            # Preserve the existing broadcast error at reduction time for
            # malformed callers rather than silently changing their shape.
            return values
        active = torch.isfinite(weights) & (weights > 0)
        return torch.where(active, values, torch.zeros_like(values))

    @staticmethod
    def _per_sample_weighted_mean(
        values: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        normalization_weights: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce elementwise errors with one FP32 denominator per sample.

        ``weights`` controls the contribution in the numerator. By default it
        also supplies the denominator, which is the historical focus-mask
        behavior. Region emphasis can pass ``normalization_weights`` as the
        binary/focus mask instead: configured subject amplitudes then affect
        the loss without being divided out of its denominator.
        """
        values = values.reshape(values.shape[0], -1).float()

        def _reshape_weights(raw: Optional[torch.Tensor]) -> torch.Tensor:
            if raw is None:
                return torch.ones_like(values, dtype=torch.float32)
            raw = torch.as_tensor(raw, device=values.device, dtype=torch.float32)
            if raw.ndim == 0:
                return raw.expand_as(values)
            raw = raw.reshape(raw.shape[0], -1)
            if raw.shape[1] == 1:
                return raw.expand(-1, values.shape[1])
            return raw.expand_as(values)

        weights = _reshape_weights(weights)
        denominator_weights = (
            weights if normalization_weights is None
            else _reshape_weights(normalization_weights)
        )
        finite_values = torch.isfinite(values)
        active = torch.isfinite(weights) & (weights > 0)
        denominator_active = (
            torch.isfinite(denominator_weights)
            & (denominator_weights > 0)
        )
        active_nonfinite = active & ~finite_values
        effective = active & finite_values
        safe_values = torch.where(
            effective, values, torch.zeros_like(values)
        )
        safe_weights = torch.where(
            effective, weights, torch.zeros_like(weights)
        )
        safe_denominator_weights = torch.where(
            denominator_active & finite_values,
            denominator_weights,
            torch.zeros_like(denominator_weights),
        )
        numerator = (safe_values * safe_weights).sum(dim=1)
        mass = safe_denominator_weights.sum(dim=1)
        has_mass = mass > 0
        denominator = torch.where(has_mass, mass, torch.ones_like(mass))
        result = torch.where(
            has_mass, numerator / denominator, torch.zeros_like(numerator)
        )
        valid = has_mass & ~active_nonfinite.any(dim=1)
        return result, valid


    def _set_objective_eligibility(self, eligible: torch.Tensor) -> None:
        self._last_objective_eligible = bool(torch.as_tensor(eligible).any().item())

    def _audio_loss_per_sample(
        self,
        audio_pred: torch.Tensor,
        audio_target: torch.Tensor,
        audio_mask: Optional[torch.Tensor],
        loss_multiplier: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if audio_pred is None or audio_target is None:
            count = loss_multiplier.shape[0]
            return (
                torch.zeros(count, device=self.device_torch, dtype=torch.float32),
                torch.zeros(count, device=self.device_torch, dtype=torch.bool),
            )
        batch_size = int(audio_pred.shape[0])
        multiplier = loss_multiplier.to(audio_pred.device, dtype=torch.float32).reshape(-1)
        if multiplier.numel() != batch_size:
            raise ValueError(
                f"loss multiplier has {multiplier.numel()} rows for audio batch "
                f"size {batch_size}"
            )
        if audio_mask is None:
            audio_mask = torch.ones(
                batch_size, dtype=torch.bool, device=audio_pred.device
            )
        else:
            audio_mask = torch.as_tensor(
                audio_mask, device=audio_pred.device, dtype=torch.bool
            ).reshape(-1)
            if audio_mask.numel() != batch_size:
                raise ValueError(
                    f"audio_mask has {audio_mask.numel()} rows for "
                    f"batch size {batch_size}"
                )
        positive_weight = torch.isfinite(multiplier) & (multiplier > 0)
        eligible = audio_mask & positive_weight
        per_sample = torch.zeros(
            batch_size, device=audio_pred.device, dtype=torch.float32
        )
        if not eligible.any():
            return per_sample, eligible

        # Index before subtraction/square.  An absent or zero-weight row with
        # NaN audio must not create a NaN intermediate or gradient.
        row_ids = eligible.nonzero(as_tuple=False).reshape(-1)
        raw_diff = (
            audio_pred.index_select(0, row_ids).float()
            - audio_target.index_select(0, row_ids).float()
        )
        if not torch.isfinite(raw_diff).all():
            raise FloatingPointError(
                "nonfinite H3 audio objective for an eligible row"
            )
        rows = raw_diff.square().reshape(row_ids.numel(), -1).mean(dim=1)
        if not uses_adaptive_lr_step_scale(self.train_config):
            rows = rows * multiplier.index_select(0, row_ids)
        per_sample.index_copy_(0, row_ids, rows)
        return per_sample, eligible

    def _loss_for_audio_only_batch(
            self,
            audio_pred,
            audio_target,
            audio_mask,
            audio_sigma,
            noisy_latents,
            timesteps,
            batch: 'DataLoaderBatchDTO',
            additional_loss,
            loss_multiplier,
    ):
        """Joint forward already ran. Omit video MSE; preserve B-denominator audio."""
        if audio_pred is not None:
            audio_row_active = torch.isfinite(loss_multiplier) & (loss_multiplier > 0)
            if audio_mask is not None:
                audio_row_active = audio_row_active & torch.as_tensor(
                    audio_mask, device=loss_multiplier.device, dtype=torch.bool
                ).reshape(-1)
            audio_pred = self._mask_excluded_elements(
                audio_pred, audio_row_active
            )
            audio_target = self._mask_excluded_elements(
                audio_target, audio_row_active
            )
        if self.train_config.do_guidance_loss and audio_target is not None:
            gate = self._log_guidance_sigma_gate(timesteps)
            if gate.any():
                with torch.no_grad():
                    unconditional_embeds = concat_prompt_embeds(
                        [self.unconditional_embeds] * noisy_latents.shape[0],
                    )
                    unconditional_target = self.predict_noise(
                        noisy_latents=noisy_latents,
                        timesteps=timesteps,
                        conditional_embeds=unconditional_embeds,
                        unconditional_embeds=None,
                        batch=batch,
                    )
                    audio_uncond = (
                        unconditional_target.get('audio')
                        if isinstance(unconditional_target, DTO)
                        else None
                    )
                    if audio_uncond is not None:
                        plain_audio = audio_target
                        a_dtype = audio_target.dtype
                        a_target = audio_target.float()
                        audio_uncond = audio_uncond.float()
                        audio_gap = a_target - audio_uncond
                        self.additional_logs['guidance/audio_gap_rms'] = (
                            audio_gap[gate.to(device=audio_gap.device)].square().mean().sqrt().item()
                        )
                        audio_dims = [1] * (a_target.dim() - 1)
                        if self.train_config.do_guidance_loss_cfg_zero:
                            batch_size = a_target.shape[0]
                            a_pos_flat = a_target.reshape(batch_size, -1)
                            a_neg_flat = audio_uncond.reshape(batch_size, -1)
                            a_dot = torch.sum(a_pos_flat * a_neg_flat, dim=1, keepdim=True)
                            a_squared_norm = torch.sum(
                                a_neg_flat.square(), dim=1, keepdim=True
                            ).clamp_min(1e-8)
                            audio_uncond = audio_uncond * (a_dot / a_squared_norm).view(
                                -1, *audio_dims
                            )
                        audio_guidance_scale = self._guidance_loss_target_batch
                        if isinstance(audio_guidance_scale, list):
                            audio_guidance_scale = torch.tensor(audio_guidance_scale).to(
                                a_target.device, dtype=a_target.dtype
                            ).view(-1, *audio_dims)
                        if self.train_config.guidance_loss_schedule == 'sigma':
                            a_sigma = audio_sigma
                            if a_sigma is None:
                                a_sigma = timesteps / 1000.0
                            a_sigma = a_sigma.to(
                                a_target.device, dtype=a_target.dtype
                            ).view(-1, *audio_dims)
                            audio_guidance_scale = 1.0 + (audio_guidance_scale - 1.0) * a_sigma
                        audio_target = self._blend_sigma_gate(
                            gate,
                            (audio_uncond + audio_guidance_scale * (a_target - audio_uncond)).to(a_dtype).detach(),
                            plain_audio,
                        )



        audio_per_sample, eligible = self._audio_loss_per_sample(
            audio_pred, audio_target, audio_mask, loss_multiplier
        )
        self._set_objective_eligibility(eligible)
        audio_loss = audio_per_sample.mean() * float(self.train_config.audio_loss_multiplier)
        self.additional_logs['loss/audio'] = audio_loss.detach().item()
        if additional_loss is not None:
            audio_loss = audio_loss + additional_loss
        return audio_loss

    # you can expand these in a child class to make customization easier
    def calculate_loss(
            self,
            noise_pred: torch.Tensor,
            noise: torch.Tensor,
            noisy_latents: torch.Tensor,
            timesteps: torch.Tensor,
            batch: 'DataLoaderBatchDTO',
            mask_multiplier: Union[torch.Tensor, float] = 1.0,
            prior_pred: Union[torch.Tensor, None] = None,
            **kwargs
    ):
        loss_target = self.train_config.loss_target
        _is_reg_list = batch.get_is_reg_list()
        is_reg = any(_is_reg_list)
        additional_loss = 0.0
        additional_objective_eligible = False
        # Reset every microbatch so a step where depth doesn't contribute
        # leaves the gradient-cosine dual-grad block with nothing to act on.
        self._dc_applied_for_grad = None
        self._diff_counterfactual_for_grad = None
        self._last_loss_clamped = False
        # Depth-anchor sample gating (Task 5b). Fully inert when depth is off:
        # _depth_gates stays None, so no depth code is reachable and the loss
        # path below is byte-for-byte the original.
        _depth_gates = None
        if (self._depth_loss_active()
                and getattr(batch, 'depth_gt_list', None) is not None
                and len(noise_pred.shape) == 4):
            _is_reg_per_sample = torch.tensor(
                [bool(v) for v in _is_reg_list],
                device=self.device_torch, dtype=torch.bool,
            )
            _depth_gates = self._resolve_depth_sample_gates(
                batch, timesteps, _is_reg_per_sample,
            )

        # Normal-anchor gate. Fully inert when normal is off: _normal_gates
        # stays False, so no normal code is reachable. Normal does not interact
        # with depth loss_split -- it runs independently on its own samples.
        _normal_active = (
            self._normal_loss_active()
            and getattr(batch, 'normal_gt_list', None) is not None
            and len(noise_pred.shape) == 4
        )
        # Body-proportion gate. Independent of depth/normal; fires on its own
        # timestep-window samples with cached GT ratios.
        _body_proportion_active = (
            self._body_proportion_loss_active()
            and getattr(batch, 'body_proportion_gt', None) is not None
            and len(noise_pred.shape) == 4
        )
        # Face-identity gate. Independent of the other anchors.
        _face_identity_active = (
            self._face_identity_loss_active()
            and getattr(batch, 'identity_embedding', None) is not None
            and len(noise_pred.shape) == 4
        )
        # Body-shape gate.
        _body_shape_active = (
            self._body_shape_loss_active()
            and getattr(batch, 'body_shape_gt', None) is not None
            and len(noise_pred.shape) == 4
        )
        # VAE-anchor gate.
        _vae_anchor_active = (
            self._vae_anchor_loss_active()
            and getattr(batch, 'vae_anchor_features', None)
            and len(noise_pred.shape) == 4
        )

        # Non-4D (video) latents silently deactivate every anchor above.
        # Surface that once instead of letting the losses quietly vanish.
        # Built from config-level activation (not this batch's GT), so the
        # first 5D batch reports every disabled anchor, not just the ones
        # whose GT happened to be present.
        if len(noise_pred.shape) != 4 and not getattr(self, '_warned_perceptual_5d', False):
            _dead_anchors = [
                f for f in enabled_image_only_perceptual_features(self)
                if f != 'subject_mask'
            ]
            if _dead_anchors:
                self._warned_perceptual_5d = True
                print_acc(
                    f"Warning: perceptual anchors ({', '.join(_dead_anchors)}) support "
                    f"4D image latents only; this model produces "
                    f"{len(noise_pred.shape)}-D latents, so these losses are disabled "
                    "for the whole run."
                )

        prior_mask_multiplier = None
        target_mask_multiplier = None
        dtype = get_torch_dtype(self.train_config.dtype)

        # joint audio models return a DTO: video pred as the tensor, the audio
        # pred and its target riding as extras on each pass's own prediction.
        # Grab them before any math rebinds noise_pred to a plain tensor.
        audio_pred = noise_pred.get('audio') if isinstance(noise_pred, DTO) else None
        audio_target = noise_pred.get('audio_target') if isinstance(noise_pred, DTO) else None
        audio_sigma = noise_pred.get('audio_sigma') if isinstance(noise_pred, DTO) else None
        audio_mask = noise_pred.get('audio_mask') if isinstance(noise_pred, DTO) else None
        with torch.no_grad():
            loss_multiplier = torch.as_tensor(
                batch.loss_multiplier_list,
                device=self.device_torch,
                dtype=torch.float32,
            ).reshape(-1)
        # Guard joint-audio guidance arithmetic with the same row policy as
        # the final audio reduction: absent/zero-weight rows are not evaluated.
        if audio_pred is not None:
            audio_row_active = torch.isfinite(loss_multiplier) & (loss_multiplier > 0)
            if audio_mask is not None:
                audio_row_active = audio_row_active & torch.as_tensor(
                    audio_mask, device=loss_multiplier.device, dtype=torch.bool
                ).reshape(-1)
            audio_pred = self._mask_excluded_elements(
                audio_pred, audio_row_active
            )
            audio_target = self._mask_excluded_elements(
                audio_target, audio_row_active
            )

        if is_audio_only_batch(batch):
            return self._loss_for_audio_only_batch(
                audio_pred=audio_pred,
                audio_target=audio_target,
                audio_mask=audio_mask,
                audio_sigma=audio_sigma,
                noisy_latents=noisy_latents,
                timesteps=timesteps,
                batch=batch,
                additional_loss=additional_loss,
                loss_multiplier=loss_multiplier,
            )


        _subject_weight = self._build_subject_mask_weight(
            batch, noisy_latents.shape, dtype=torch.float32
        )
        _subject_focus_weight = None
        if _subject_weight is not None:
            # Keep the focus mask as the denominator. Subject/body/clothing
            # values are amplitudes and must remain in the numerator.
            _subject_focus_weight = mask_multiplier
            if not isinstance(mask_multiplier, torch.Tensor):
                mask_multiplier = float(mask_multiplier) * _subject_weight.float()
            else:
                mask_multiplier = mask_multiplier.float() * _subject_weight.float()
        # Mask the model output before optional norm/scaler/guidance arithmetic.
        noise_pred = self._mask_excluded_elements(noise_pred, mask_multiplier)
        has_mask = batch.mask_tensor is not None


        if self.train_config.match_noise_norm:
            # match the norm of the noise
            noise_norm = torch.linalg.vector_norm(noise, ord=2, dim=(1, 2, 3), keepdim=True)
            noise_pred_norm = torch.linalg.vector_norm(noise_pred, ord=2, dim=(1, 2, 3), keepdim=True)
            noise_pred = noise_pred * (noise_norm / noise_pred_norm)

        if self.train_config.pred_scaler != 1.0:
            noise_pred = noise_pred * self.train_config.pred_scaler

        target = None
        dopsd_normal_target = None

        if self.train_config.target_noise_multiplier != 1.0:
            noise = noise * self.train_config.target_noise_multiplier

        if self.train_config.correct_pred_norm or (self.train_config.inverted_mask_prior and prior_pred is not None and has_mask):
            if self.train_config.correct_pred_norm and not is_reg:
                with torch.no_grad():
                    # this only works if doing a prior pred
                    if prior_pred is not None:
                        prior_mean = prior_pred.mean([2,3], keepdim=True)
                        prior_std = prior_pred.std([2,3], keepdim=True)
                        noise_mean = noise_pred.mean([2,3], keepdim=True)
                        noise_std = noise_pred.std([2,3], keepdim=True)

                        mean_adjust = prior_mean - noise_mean
                        std_adjust = prior_std - noise_std

                        mean_adjust = mean_adjust * self.train_config.correct_pred_norm_multiplier
                        std_adjust = std_adjust * self.train_config.correct_pred_norm_multiplier

                        target_mean = noise_mean + mean_adjust
                        target_std = noise_std + std_adjust

                        eps = 1e-5
                        # match the noise to the prior
                        noise = (noise - noise_mean) / (noise_std + eps)
                        noise = noise * (target_std + eps) + target_mean
                        noise = noise.detach()

            if self.train_config.inverted_mask_prior and prior_pred is not None and has_mask:
                assert not self.train_config.train_turbo
                with torch.no_grad():
                    prior_mask = batch.mask_tensor.to(
                        self.device_torch, dtype=torch.float32
                    )
                    if len(noise_pred.shape) == 5:
                        # video B,C,T,H,W
                        lat_height = batch.latents.shape[3]
                        lat_width = batch.latents.shape[4]
                    else:
                        lat_height = batch.latents.shape[2]
                        lat_width = batch.latents.shape[3]
                    prior_mask = torch.nn.functional.interpolate(
                        prior_mask, size=(lat_height, lat_width), mode='bicubic'
                    )
                    # Preserve every batch row; never broadcast row zero over B.
                    prior_mask = prior_mask.expand(-1, noise_pred.shape[1], -1, -1)
                    if len(noise_pred.shape) == 5:
                        prior_mask = prior_mask.unsqueeze(2).expand(
                            -1, -1, noise_pred.shape[2], -1, -1
                        )
                    prior_mask_multiplier = 1.0 - prior_mask
                if hasattr(self.sd, 'get_loss_target'):
                    target = self.sd.get_loss_target(
                        noise=noise, 
                        batch=batch, 
                        timesteps=timesteps,
                    ).detach()
                elif self.sd.is_flow_matching:
                    target = (noise - batch.latents).detach()
                else:
                    target = noise
        elif prior_pred is not None and not self.train_config.do_prior_divergence:
            assert not self.train_config.train_turbo
            # matching adapter prediction
            target = prior_pred
            if dopsd_teacher_wanted(
                getattr(self.sd, "dopsd_settings", None),
                completed_update_id=self._completed_update_clock(),
                batch=batch,
            ):
                if isinstance(prior_pred, DTO) and prior_pred.get('audio') is not None:
                    # the teacher's audio prediction is the audio target too
                    audio_target = prior_pred.get('audio').detach()
                settings = getattr(self.sd, "dopsd_settings", None)
                # Identity-first phase 1 is teacher-only; bleed is the blended path.
                # Anchor steps are pure base preservation: no photo bleed.
                if (settings is None or not settings.identity_first) and not getattr(
                    batch, "dopsd_anchor", False
                ):
                    if hasattr(self.sd, 'get_loss_target'):
                        dopsd_normal_target = self.sd.get_loss_target(
                            noise=noise,
                            batch=batch,
                            timesteps=timesteps,
                        ).detach()
                    elif self.sd.is_flow_matching:
                        dopsd_normal_target = (noise - batch.latents).detach()
                    else:
                        dopsd_normal_target = noise
        elif self.sd.prediction_type == 'v_prediction':
            # v-parameterization training
            target = self.sd.noise_scheduler.get_velocity(batch.tensor, noise, timesteps)
        elif self.train_config.do_signal_amplification:
            if not self.sd.is_flow_matching:
                raise ValueError("Signal amplification is only supported for flow matching models")
            with torch.no_grad():
                nas = 1.0 - (timesteps / 1000).to(noise.device, dtype=noise.dtype)
                nas = nas * self.train_config.signal_amplification_strength
                while len(nas.shape) < len(noise.shape):
                    nas = nas.unsqueeze(-1)
                aug = batch.latents * nas
                target = noise - (batch.latents + aug)
                target = target.detach()
        elif hasattr(self.sd, 'get_loss_target'):
            target = self.sd.get_loss_target(
                noise=noise, 
                batch=batch, 
                timesteps=timesteps,
            ).detach()
            
        elif self.sd.is_flow_matching:
            # forward ODE
            target = (noise - batch.latents).detach()
            # reverse ODE
            # target = (batch.latents - noise).detach()
        else:
            target = noise
            
        if self.dfe is not None:
            additional_objective_eligible = True
            if self.dfe.version == 1:
                model = self.sd
                if model is not None and hasattr(model, 'get_stepped_pred'):
                    stepped_latents = model.get_stepped_pred(noise_pred, noise)
                else:
                    # stepped_latents = noise - noise_pred
                    # first we step the scheduler from current timestep to the very end for a full denoise
                    bs = noise_pred.shape[0]
                    noise_pred_chunks = torch.chunk(noise_pred, bs)
                    timestep_chunks = torch.chunk(timesteps, bs)
                    noisy_latent_chunks = torch.chunk(noisy_latents, bs)
                    stepped_chunks = []
                    for idx in range(bs):
                        model_output = noise_pred_chunks[idx]
                        timestep = timestep_chunks[idx]
                        self.sd.noise_scheduler._step_index = None
                        self.sd.noise_scheduler._init_step_index(timestep)
                        sample = noisy_latent_chunks[idx].to(torch.float32)
                        
                        sigma = self.sd.noise_scheduler.sigmas[self.sd.noise_scheduler.step_index]
                        sigma_next = self.sd.noise_scheduler.sigmas[-1] # use last sigma for final step
                        prev_sample = sample + (sigma_next - sigma) * model_output
                        stepped_chunks.append(prev_sample)
                    
                    stepped_latents = torch.cat(stepped_chunks, dim=0)
                    
                stepped_latents = stepped_latents.to(self.sd.vae.device, dtype=self.sd.vae.dtype)
                sl = stepped_latents
                if len(sl.shape) == 5:
                    # video B,C,T,H,W
                    sl = sl.permute(0, 2, 1, 3, 4)  # B,T,C,H,W
                    b, t, c, h, w = sl.shape
                    sl = sl.reshape(b * t, c, h, w)
                pred_features = self.dfe(sl.float())
                with torch.no_grad():
                    bl = batch.latents
                    bl = bl.to(self.sd.vae.device)
                    if len(bl.shape) == 5:
                        # video B,C,T,H,W
                        bl = bl.permute(0, 2, 1, 3, 4)  # B,T,C,H,W
                        b, t, c, h, w = bl.shape
                        bl = bl.reshape(b * t, c, h, w)
                    target_features = self.dfe(bl.float())
                    # scale dfe so it is weaker at higher noise levels
                    dfe_scaler = 1 - (timesteps.float() / 1000.0).view(-1, 1, 1, 1).to(self.device_torch)
                
                dfe_loss = torch.nn.functional.mse_loss(pred_features, target_features, reduction="none") * \
                    self.train_config.diffusion_feature_extractor_weight * dfe_scaler
                additional_loss += dfe_loss.mean()
            elif self.dfe.version == 2:
                # version 2
                # do diffusion feature extraction on target
                with torch.no_grad():
                    rectified_flow_target = noise.float() - batch.latents.float()
                    target_feature_list = self.dfe(torch.cat([rectified_flow_target, noise.float()], dim=1))
                
                # do diffusion feature extraction on prediction
                pred_feature_list = self.dfe(torch.cat([noise_pred.float(), noise.float()], dim=1))
                
                dfe_loss = 0.0
                for i in range(len(target_feature_list)):
                    dfe_loss += torch.nn.functional.mse_loss(pred_feature_list[i], target_feature_list[i], reduction="mean")
                
                additional_loss += dfe_loss * self.train_config.diffusion_feature_extractor_weight * 100.0
            elif self.dfe.version in [3, 4, 5, 6, 7, 8, 9, 10]:
                dfe_loss = self.dfe(
                    noise=noise,
                    noise_pred=noise_pred,
                    noisy_latents=noisy_latents,
                    timesteps=timesteps,
                    batch=batch,
                    scheduler=self.sd.noise_scheduler
                )
                dfe_loss = dfe_loss.mean()
                self.additional_logs['loss/dfe'] = dfe_loss.item()
                additional_loss += dfe_loss * self.train_config.diffusion_feature_extractor_weight 
            else:
                raise ValueError(f"Unknown diffusion feature extractor version {self.dfe.version}")
        
        if self.train_config.do_guidance_loss:
            gate = self._log_guidance_sigma_gate(timesteps)
            if gate.any():
                with torch.no_grad():
                    # we make cached blank prompt embeds that match the batch size
                    unconditional_embeds = concat_prompt_embeds(
                        [self.unconditional_embeds] * noisy_latents.shape[0],
                    )
                    unconditional_target = self.predict_noise(
                        noisy_latents=noisy_latents,
                        timesteps=timesteps,
                        conditional_embeds=unconditional_embeds,
                        unconditional_embeds=None,
                        batch=batch,
                    )
                    # joint audio models: this pass's DTO carries its own audio pred
                    audio_uncond = unconditional_target.get('audio') if isinstance(unconditional_target, DTO) else None
                    is_video = len(target.shape) == 5
                    plain_target = target
                    gate_dev = gate.to(device=target.device)

                    video_gap = target.float() - unconditional_target.float()
                    self.additional_logs['guidance/video_gap_rms'] = (
                        video_gap[gate_dev].square().mean().sqrt().item()
                    )
                    if audio_target is not None and audio_uncond is not None:
                        audio_gap = audio_target.float() - audio_uncond.float()
                        self.additional_logs['guidance/audio_gap_rms'] = (
                            audio_gap[gate_dev].square().mean().sqrt().item()
                        )

                    if self.train_config.do_guidance_loss_cfg_zero:
                        # zero cfg
                        # ref https://github.com/WeichenFan/CFG-Zero-star/blob/cdac25559e3f16cb95f0016c04c709ea1ab9452b/wan_pipeline.py#L557
                        batch_size = target.shape[0]
                        # Compute CFG-Zero's dot/norm ratio in FP32 even when
                        # the model path itself is fp16/bf16.
                        positive_flat = target.float().reshape(batch_size, -1)
                        negative_flat = unconditional_target.float().reshape(batch_size, -1)
                        dot_product = torch.sum(positive_flat * negative_flat, dim=1, keepdim=True)
                        squared_norm = torch.sum(
                            negative_flat.square(), dim=1, keepdim=True
                        ).clamp_min(1e-8)
                        st_star = dot_product / squared_norm

                        alpha = st_star

                        alpha = alpha.view(batch_size, 1, 1, 1) if not is_video else alpha.view(batch_size, 1, 1, 1, 1)
                    else:
                        alpha = 1.0

                    guidance_scale = self._guidance_loss_target_batch
                    if isinstance(guidance_scale, list):
                        guidance_scale = torch.tensor(guidance_scale).to(target.device, dtype=target.dtype)
                        guidance_scale = guidance_scale.view(-1, 1, 1, 1) if not is_video else guidance_scale.view(-1, 1, 1, 1, 1)

                    if self.train_config.guidance_loss_schedule == 'sigma':
                        # the (target - uncond) sample direction carries s * fresh_noise
                        # that nothing can predict at low sigma, so decay the
                        # extrapolation toward a plain flow target as sigma falls
                        sigma = (timesteps.to(target.device) / 1000.0).to(target.dtype)
                        sigma = sigma.view(-1, 1, 1, 1) if not is_video else sigma.view(-1, 1, 1, 1, 1)
                        guidance_scale = 1.0 + (guidance_scale - 1.0) * sigma

                    unconditional_target = unconditional_target * alpha
                    target = self._blend_sigma_gate(
                        gate,
                        unconditional_target + guidance_scale * (target - unconditional_target),
                        plain_target,
                    )

                    # joint audio models carry their audio pred/target on the pred
                    # DTOs. Extrapolate the audio target the same way so the audio
                    # stream trains contrastively as well.
                    if audio_target is not None and audio_uncond is not None:
                        plain_audio = audio_target
                        a_dtype = audio_target.dtype
                        a_target = audio_target.float()
                        audio_uncond = audio_uncond.float()
                        audio_dims = [1] * (a_target.dim() - 1)
                        if self.train_config.do_guidance_loss_cfg_zero:
                            batch_size = a_target.shape[0]
                            a_pos_flat = a_target.reshape(batch_size, -1)
                            a_neg_flat = audio_uncond.reshape(batch_size, -1)
                            a_dot = torch.sum(a_pos_flat * a_neg_flat, dim=1, keepdim=True)
                            a_squared_norm = torch.sum(
                                a_neg_flat.square(), dim=1, keepdim=True
                            ).clamp_min(1e-8)
                            audio_uncond = audio_uncond * (
                                a_dot / a_squared_norm
                            ).view(-1, *audio_dims)

                        audio_guidance_scale = self._guidance_loss_target_batch
                        if isinstance(audio_guidance_scale, list):
                            audio_guidance_scale = torch.tensor(audio_guidance_scale).to(
                                a_target.device, dtype=a_target.dtype
                            ).view(-1, *audio_dims)

                        if self.train_config.guidance_loss_schedule == 'sigma':
                            # audio streams can run on their own remapped sigma
                            a_sigma = audio_sigma
                            if a_sigma is None:
                                a_sigma = timesteps / 1000.0
                            a_sigma = a_sigma.to(
                                a_target.device, dtype=a_target.dtype
                            ).view(-1, *audio_dims)
                            audio_guidance_scale = 1.0 + (audio_guidance_scale - 1.0) * a_sigma

                        audio_target = self._blend_sigma_gate(
                            gate,
                            (audio_uncond + audio_guidance_scale * (a_target - audio_uncond)).to(a_dtype).detach(),
                            plain_audio,
                        )



        if target is None:
            target = noise

        if self.train_config.do_differential_guidance:
            with torch.no_grad():
                guidance_scale = self.train_config.differential_guidance_scale
                target = noise_pred + guidance_scale * (target - noise_pred)

        pred = noise_pred
        # Exclude masked samples/elements before any squared-error, norm, or
        # guidance arithmetic.  This is masking, not NaN replacement: only
        # inactive branches are replaced by detached zeros.
        noise_pred = self._mask_excluded_elements(noise_pred, mask_multiplier)
        pred = self._mask_excluded_elements(pred, mask_multiplier)
        noisy_latents = self._mask_excluded_elements(noisy_latents, mask_multiplier)
        target = self._mask_excluded_elements(target, mask_multiplier)

        if self.train_config.train_turbo:
            pred, target = self.process_output_for_turbo(pred, noisy_latents, timesteps, noise, batch)

        ignore_snr = False

        if loss_target == 'source' or loss_target == 'unaugmented':
            assert not self.train_config.train_turbo
            # ignore_snr = True
            if self.sd.is_flow_matching:
                # Flow interpolation is defined by the sampled timestep, not
                # the scheduler's mutable inference lookup table.
                sigmas = timesteps.to(self.device_torch, dtype=torch.float32).reshape(-1) / 1000.0
            else:
                if batch.sigmas is None:
                    raise ValueError("Batch sigmas is None. This should not happen")
                sigmas = torch.as_tensor(
                    batch.sigmas, device=self.device_torch, dtype=torch.float32
                ).reshape(-1)
            if (sigmas <= 0).any():
                raise ValueError(
                    "source/unaugmented objective requires strictly positive sigma"
                )
            sigma_view = sigmas.view(-1, *([1] * (noisy_latents.ndim - 1)))
            denoised_latents = noise_pred.float() * (-sigma_view) + noisy_latents.float()
            weighing = sigma_view.square().reciprocal()
            if loss_target == 'source':
                # denoise the latent and compare to the latent in the batch
                target = batch.latents
            elif loss_target == 'unaugmented':
                # we have to encode images into latents for now
                # we also denoise as the unaugmented tensor is not a noisy diffirental
                with torch.no_grad():
                    unaugmented_latents = self.sd.encode_images(batch.unaugmented_tensor).to(self.device_torch, dtype=dtype)
                    target = unaugmented_latents.detach()

                # Get the target for loss depending on the prediction type
                if self.sd.noise_scheduler.config.prediction_type == "epsilon":
                    target = target  # we are computing loss against denoise latents
                elif self.sd.noise_scheduler.config.prediction_type == "v_prediction":
                    target = self.sd.noise_scheduler.get_velocity(target, noise, timesteps)
                else:
                    raise ValueError(f"Unknown prediction type {self.sd.noise_scheduler.config.prediction_type}")

            target = self._mask_excluded_elements(target, mask_multiplier)
            # mse loss without reduction
            loss_per_element = (weighing.float() * (denoised_latents.float() - target.float()) ** 2)
            loss = loss_per_element
        else:
            local_loss_scale = 1.0
            if self.train_config.t0_loss_target or self.train_config.do_fft_loss:
                # do the loss on a stepped timestep 0 prediction
                # doto handle doing priors, preservations, masking, etc
                with torch.no_grad():
                    tv = timesteps.to(noise_pred.device).to(noise_pred.dtype) / 1000.0
                    # expand shape to match noise_pred
                    while len(tv.shape) < len(noise_pred.shape):
                        tv = tv.unsqueeze(-1)
                        # min 0.001
                        tv = torch.clamp(tv, min=0.001)
                
                # step latent, use here or with do_fft_loss
                t0 = self.sd.get_x0_prediction(noise_pred, noisy_latents, tv)
                
                if self.train_config.t0_loss_target:
                    # replace the loss targets and pred
                    target = batch.latents.detach()
                    pred = t0
                    # handle velocity equiv loss if set. This scales t0 loss to match velocity of flowmatchhing loss
                    if self.train_config.t0_velocity_equiv_weight:
                        velocity_equiv_weight = (1.0 / torch.clamp(tv, min=0.01) ** 2)
                        local_loss_scale = velocity_equiv_weight
                        
                if self.train_config.do_fft_loss:
                    additional_objective_eligible = True
                    with torch.no_grad():
                        target_mag = torch.fft.rfft2(batch.latents.to(t0.device).float(), norm="ortho").abs()
                    pred_mag = torch.fft.rfft2(t0.float(), norm="ortho").abs()
                    fft_loss = F.mse_loss(pred_mag, target_mag, reduction="none")
                    if self.train_config.do_fft_velocity_equiv_weight:
                        velocity_equiv_weight = (1.0 / torch.clamp(tv, min=0.01) ** 2)
                        fft_loss = fft_loss * velocity_equiv_weight
                    fft_loss = fft_loss.mean()
                    self.additional_logs['loss/fft'] = fft_loss.item()
                    additional_loss += fft_loss
            if self.train_config.loss_type == "pseudo_huber":
                diff = pred.float() - target.float()
                c=0.01
                loss =(torch.sqrt(diff.pow(2) + c ** 2) - c)
            elif self.train_config.loss_type == "mae":
                loss = torch.nn.functional.l1_loss(pred.float(), target.float(), reduction="none")
            elif self.train_config.loss_type == "wavelet":
                loss = wavelet_loss(pred, batch.latents, noise)
            elif self.train_config.loss_type == "band":
                # per-sample frequency-weighted MSE: bands the noise has buried at this t drop out
                loss = band_loss(pred, target, batch.latents, noise, timesteps, self.sd.is_flow_matching, self.sd.noise_scheduler)
            elif self.train_config.loss_type == "stepped":
                loss = stepped_loss(pred, batch.latents, noise, noisy_latents, timesteps, self.sd.noise_scheduler)
                # the way this loss works, it is low, increase it to match predictable LR effects
                loss = loss * 10.0
            else:
                loss = torch.nn.functional.mse_loss(pred.float(), target.float(), reduction="none")
            
            loss = loss * local_loss_scale
            
            # apply model specific loss scaling
            loss = self.sd.scale_loss(loss)
                
            do_weighted_timesteps = False
            if self.sd.is_flow_matching:
                if self.train_config.linear_timesteps or self.train_config.linear_timesteps2:
                    do_weighted_timesteps = True
                if self.train_config.timestep_type == "weighted":
                    # use the noise scheduler to get the weights for the timesteps
                    do_weighted_timesteps = True

            # handle linear timesteps and only adjust the weight of the timesteps
            if do_weighted_timesteps:
                # calculate the weights for the timesteps
                timestep_weight = self.sd.noise_scheduler.get_weights_for_timesteps(
                    timesteps,
                    v2=self.train_config.linear_timesteps2,
                    timestep_type=self.train_config.timestep_type,
                    x0_pred=self.sd.x0_pred,
                ).to(loss.device, dtype=loss.dtype)
                if len(loss.shape) == 4:
                    timestep_weight = timestep_weight.view(-1, 1, 1, 1).detach()
                elif len(loss.shape) == 5:
                    timestep_weight = timestep_weight.view(-1, 1, 1, 1, 1).detach()
                loss = loss * timestep_weight

        if dopsd_teacher_wanted(
            getattr(self.sd, "dopsd_settings", None),
            completed_update_id=self._completed_update_clock(),
            batch=batch,
        ):
            settings = getattr(self.sd, "dopsd_settings", None)
            dopsd_anchor = bool(getattr(batch, "dopsd_anchor", False))
            if dopsd_anchor:
                # anchor steps keep the full magnitude and DC penalty (restoring
                # the base's output norm and palette is the anchor's job)
                loss = loss * settings.preservation_weight
            elif settings is not None and (
                settings.loss_mag_weight != 1.0 or settings.loss_dc_weight != 1.0
            ):
                loss = self._decomposed_teacher_loss(loss, pred, target, settings)
            if settings is not None and settings.teacher_gated:
                self.additional_logs['teacher/conditioned'] = 0.0 if dopsd_anchor else 1.0
                self.additional_logs[
                    'loss/anchor' if dopsd_anchor else 'loss/teaching'
                ] = float(loss.detach().mean().item())
            if self.train_config.loss_type == "mae":
                teacher_err = torch.nn.functional.l1_loss(
                    pred.float(), target.float(), reduction="none"
                )
            else:
                teacher_err = torch.nn.functional.mse_loss(
                    pred.float(), target.float(), reduction="none"
                )
            teacher_mean = float(teacher_err.detach().mean().item())
            photo_mean = None
            if dopsd_normal_target is not None:
                if self.train_config.loss_type == "mae":
                    bleed_loss = torch.nn.functional.l1_loss(
                        pred.float(), dopsd_normal_target.float(), reduction="none"
                    )
                else:
                    bleed_loss = torch.nn.functional.mse_loss(
                        pred.float(), dopsd_normal_target.float(), reduction="none"
                    )
                photo_mean = float(bleed_loss.detach().mean().item())
                with torch.no_grad():
                    bleed_scale = loss.detach().mean() / bleed_loss.detach().mean().clamp(min=1e-8)
                bleed_strength = float(getattr(self.sd, 'dopsd_bleed_strength', 1.0))
                loss = loss + bleed_loss * bleed_scale * bleed_strength
            parts = unweighted_errors(teacher_mean, photo_mean)
            self._last_dopsd_teacher_err = parts["teacher"]
            self._last_dopsd_photo_err = parts["photo"]
            self.additional_logs.update(self._prediction_geometry_log('video', pred, target))
            if audio_pred is not None and audio_target is not None:
                self.additional_logs.update(
                    self._prediction_geometry_log('audio', audio_pred, audio_target)
                )
            self.additional_logs['teacher/base_sigma'] = float(
                self._base_sigma(timesteps).mean().item()
            )



        if self.train_config.do_prior_divergence and prior_pred is not None:
            prior_pred_for_divergence = self._mask_excluded_elements(
                prior_pred, mask_multiplier
            )
            pred_for_divergence = self._mask_excluded_elements(
                pred, mask_multiplier
            )
            loss = loss + (
                torch.nn.functional.mse_loss(
                    pred_for_divergence.float(),
                    prior_pred_for_divergence.float(),
                    reduction="none",
                )
                * -1.0
            )


        if self.train_config.train_turbo:
            mask_multiplier = mask_multiplier[:, 3:, :, :]
            mask_multiplier = torch.nn.functional.interpolate(
                mask_multiplier, size=(pred.shape[2], pred.shape[3]), mode='nearest'
            )
            if torch.is_tensor(_subject_focus_weight):
                _subject_focus_weight = _subject_focus_weight[:, 3:, :, :]
                _subject_focus_weight = torch.nn.functional.interpolate(
                    _subject_focus_weight, size=(pred.shape[2], pred.shape[3]), mode='nearest'
                )

        visual_normalization_weights = None
        if torch.is_tensor(mask_multiplier):
            visual_weights = mask_multiplier.to(
                device=loss.device, dtype=torch.float32
            )
            if loss.ndim == 5 and visual_weights.ndim == 4:
                visual_weights = visual_weights.unsqueeze(2).expand(
                    -1, -1, loss.shape[2], -1, -1
                )
            if visual_weights.shape != loss.shape:
                # Same broadcast guard as the normalization weights: the
                # reduction flattens, so partially-shaped multipliers must be
                # expanded here where the elementwise shape is still known.
                try:
                    visual_weights = visual_weights.expand(loss.shape)
                except RuntimeError:
                    pass  # let the reduction raise its broadcast error
            if _subject_weight is not None:
                if torch.is_tensor(_subject_focus_weight):
                    visual_normalization_weights = _subject_focus_weight.to(
                        device=loss.device, dtype=torch.float32
                    )
                    if loss.ndim == 5 and visual_normalization_weights.ndim == 4:
                        visual_normalization_weights = (
                            visual_normalization_weights.unsqueeze(2).expand(
                                -1, -1, loss.shape[2], -1, -1
                            )
                        )
                    # Broadcast any partially-shaped focus multiplier out to
                    # the full elementwise loss shape before the reduction.
                    # The default no-manual-mask multiplier is ones (B,1,1,1);
                    # expanding only its channel axis (the old fixup) produced
                    # (B,C,1,1), which the flattening weighted mean cannot
                    # re-broadcast and crashed training (2026-10-12 SM1 run).
                    try:
                        visual_normalization_weights = (
                            visual_normalization_weights.expand(loss.shape)
                        )
                    except RuntimeError:
                        pass  # incompatible shapes raise at reduction time
                else:
                    visual_normalization_weights = torch.full_like(
                        visual_weights, float(_subject_focus_weight)
                    )
        else:
            visual_weights = None if float(mask_multiplier) == 1.0 else torch.full(
                loss.shape, float(mask_multiplier), device=loss.device
            )
        _keep_plan = getattr(self, '_token_keep', None)
        _keep_weight = None if _keep_plan is None else _keep_plan.loss_weight(
            self.train_config.background_kept_reweight
        )
        if _keep_weight is not None:
            if tuple(_keep_weight.shape[-2:]) != tuple(loss.shape[-2:]) or loss.ndim != 4:
                raise ValueError(
                    f"background_kept weight {tuple(_keep_weight.shape)} does not fit loss {tuple(loss.shape)}"
                )
            visual_weights, visual_normalization_weights = apply_keep_weight(
                visual_weights, visual_normalization_weights, _keep_weight, loss.shape, loss.device
            )
        visual_loss, visual_valid = self._per_sample_weighted_mean(
            loss, visual_weights, visual_normalization_weights
        )
        multiplier_float = loss_multiplier.to(loss.device).float()
        positive_weight = torch.isfinite(multiplier_float) & (multiplier_float > 0)
        raw_visual_nonfinite = ~torch.isfinite(
            loss.reshape(loss.shape[0], -1)
        )
        if visual_weights is None:
            visual_active = torch.ones_like(
                loss.reshape(loss.shape[0], -1), dtype=torch.bool
            )
        else:
            visual_active = (
                torch.isfinite(visual_weights)
                & (visual_weights > 0)
            ).reshape(loss.shape[0], -1)
        if (
            positive_weight
            & (visual_active & raw_visual_nonfinite).any(dim=1)
        ).any():
            raise FloatingPointError(
                "nonfinite visual objective for an eligible sample"
            )
        objective_eligible = visual_valid & positive_weight

        prior_loss = None
        if self.train_config.inverted_mask_prior and prior_pred is not None and prior_mask_multiplier is not None:
            assert not self.train_config.train_turbo
            prior_pred_for_loss = self._mask_excluded_elements(
                prior_pred, prior_mask_multiplier
            )
            pred_for_prior_loss = self._mask_excluded_elements(
                pred, prior_mask_multiplier
            )
            if self.train_config.loss_type == "mae":
                raw_prior_loss = torch.nn.functional.l1_loss(
                    pred_for_prior_loss.float(),
                    prior_pred_for_loss.float(),
                    reduction="none",
                )
            else:
                raw_prior_loss = torch.nn.functional.mse_loss(
                    pred_for_prior_loss.float(),
                    prior_pred_for_loss.float(),
                    reduction="none",
                )
            prior_active = (
                torch.isfinite(prior_mask_multiplier.float())
                & (prior_mask_multiplier.float() > 0)
            ).reshape(raw_prior_loss.shape[0], -1)
            prior_nonfinite = ~torch.isfinite(
                raw_prior_loss.reshape(raw_prior_loss.shape[0], -1)
            )
            prior_mass_positive = prior_active.any(dim=1)
            if (prior_mass_positive & prior_nonfinite.any(dim=1)).any():
                raise FloatingPointError(
                    "nonfinite inverted-mask prior objective for an eligible sample"
                )
            prior_per_sample, prior_valid = self._per_sample_weighted_mean(
                raw_prior_loss,
                prior_mask_multiplier.float(),
            )
            prior_loss = (
                prior_per_sample
                * float(self.train_config.inverted_mask_prior_multiplier)
                * multiplier_float
            )
            prior_valid = prior_valid & positive_weight
        loss = visual_loss
        # The Loss Report's triage view compares images on this value, the same one the
        # adaptive-lr watcher sees: before SNR weighting, the watcher's multiplier and any prior.
        _report_raw_loss = loss.detach() if torch.is_tensor(loss) else None
        # per-image adaptive LR: record each item's raw per-sample loss (pre-multiplier) against
        # its timestep, keyed by file path. Model- and network-agnostic — this is the one shared
        # loss path for every architecture and both LoKr and LoRA. Never raises into training.
        if (getattr(self.train_config, 'per_image_adaptive_lr', False)
                or getattr(self.train_config, 'per_image_adaptive_lr_stats_only', False)) \
                and self.loss_watch is not None:
            try:
                loss_detached = loss.detach()
                ts_detached = timesteps.detach()
                window_steps = max(getattr(self, '_adaptive_lr_window_steps', 1), 1)
                window_idx = self.step_num // window_steps
                # timesteps come in on a [0, num_train_timesteps] scale for every arch here
                # (flow-matching schedulers included) — normalize to [0, 1] for the bucket index.
                num_train_timesteps = float(getattr(self.train_config, 'num_train_timesteps', 1000) or 1000)
                for idx, file_item in enumerate(batch.file_items):
                    # nominal configured resolution (e.g. 256/512/1024), NOT the post-aspect-crop
                    # dimensions — with bucketing, crop_width/crop_height vary per aspect ratio
                    # within the same resolution tier (256/288/336/... are all "256"), which would
                    # fragment one tier into several and defeat the point of grouping by it.
                    res = int(getattr(getattr(file_item, 'dataset_config', None), 'resolution', 0) or 0)
                    self.loss_watch.observe(
                        epoch=window_idx,
                        item_key=file_item.path,
                        timestep=float(ts_detached[idx].item()) / num_train_timesteps,
                        loss=float(loss_detached[idx].item()),
                        resolution=res,
                    )
            except Exception as e:
                print_acc(f"[adaptive-lr] observe failed: {e}")

        # apply loss multiplier before prior loss
        # multiply by our mask
        # lr mode applies the watcher multiplier to the optimizer update instead.
        try:
            if not uses_adaptive_lr_step_scale(self.train_config):
                loss = loss * loss_multiplier
        except:
            # todo handle mask with video models
            pass
        if prior_loss is not None:
            loss = loss + prior_loss

        if not self.train_config.train_turbo:
            if self.train_config.learnable_snr_gos:
                # add snr_gamma
                loss = apply_learnable_snr_gos(loss, timesteps, self.snr_gos)
            elif self.train_config.snr_gamma is not None and self.train_config.snr_gamma > 0.000001 and not ignore_snr:
                # add snr_gamma
                loss = apply_snr_weight(loss, timesteps, self.sd.noise_scheduler, self.train_config.snr_gamma,
                                        fixed=True)
            elif self.train_config.min_snr_gamma is not None and self.train_config.min_snr_gamma > 0.000001 and not ignore_snr:
                # add min_snr_gamma
                loss = apply_snr_weight(loss, timesteps, self.sd.noise_scheduler, self.train_config.min_snr_gamma)

        rows = getattr(self, "loss_report_rows", None)
        if (rows is not None and loss.ndim == 1
                and len(batch.file_items) == loss.numel() == timesteps.numel() == objective_eligible.numel()):
            report_eligible = objective_eligible
            if _depth_gates is not None:
                report_eligible = report_eligible & ~_depth_gates["diffusion_zero"]
            raw = loss.detach()
            if (_report_raw_loss is not None and _report_raw_loss.ndim == 1
                    and _report_raw_loss.numel() == loss.numel()):
                raw = _report_raw_loss
            values = torch.stack((
                loss.detach().float(),
                timesteps.detach().reshape(-1).float(),
                report_eligible.reshape(-1).float(),
                raw.float().to(loss.device),
            ), dim=1).cpu().tolist()
            prompts = kwargs.get("report_prompts")
            num_train_timesteps = float(getattr(self.train_config, 'num_train_timesteps', 1000) or 1000)
            for index, (item, (value, timestep, eligible, raw_value)) in enumerate(zip(batch.file_items, values)):
                if (not eligible or item.is_video or item.is_audio_model
                        or getattr(item, "is_audio_only", False)):
                    continue
                # Unbucketed crops and augments need geometry the item does not retain.
                can_preview_crop = (
                    item.dataset_config.buckets and not item.augments and not item.has_augmentations
                )
                rows.append((
                    str(item.path),
                    prompts[index] if prompts is not None and index < len(prompts) else None,
                    timestep, value,
                    item.crop_x, item.crop_y, item.crop_width, item.crop_height,
                    int(item.flip_x), int(item.flip_y),
                    item.scale_to_width if can_preview_crop else None,
                    item.scale_to_height if can_preview_crop else None,
                    raw_value,
                    timestep / num_train_timesteps,
                    # nominal resolution tier, as the adaptive-lr watcher buckets it
                    int(getattr(item.dataset_config, 'resolution', 0) or 0)
                    if not isinstance(getattr(item.dataset_config, 'resolution', 0), (list, tuple)) else 0,
                ))

        # Depth-anchor alternation: alternating samples on a depth step drop out
        # of the diffusion mean. With no split active (or depth off) this is the
        # original plain .mean().
        if _depth_gates is not None and _depth_gates['diffusion_zero'].any():
            # Gradient-cosine diagnostic only: on a pure depth step the
            # diffusion term is masked to zero, so stash the UNMASKED
            # per-sample diffusion mean (same sample, same timestep) for a
            # display-only counterfactual diffusion gradient. Never enters
            # the loss the optimizer backward consumes.
            if (int(getattr(self.train_config, 'gradient_cosine_log_every', 0) or 0) > 0
                    and bool(_depth_gates['diffusion_zero'].all())
                    and torch.is_tensor(loss) and loss.requires_grad):
                self._diff_counterfactual_for_grad = loss.mean()
            # Canonical diffusion/* telemetry: weighted = pre-split
            # per-sample mean (counterfactual on depth-alternation steps).
            _diff_weighted = float(loss.detach().mean().item()) if torch.is_tensor(loss) else None
            _diff_per_sample = loss.detach() if torch.is_tensor(loss) else None
            loss = self._apply_diffusion_split_mask(loss, _depth_gates['diffusion_zero'])
        else:
            _diff_weighted = None
            _diff_per_sample = loss.detach() if torch.is_tensor(loss) else None
            loss = loss.mean()

        # t-binned diffusion loss (canonical diffusion/loss/tNN) from the
        # pre-mean per-sample weighted losses.
        _db = getattr(self, '_diffusion_loss_bins', None)
        if _db is not None and _diff_per_sample is not None and _diff_per_sample.dim() > 0:
            _numt = self.sd.noise_scheduler.config.num_train_timesteps
            # one device sync per tensor, not per sample (2B .item() stalls/step)
            _tv_list = (timesteps.reshape(-1)[:_diff_per_sample.shape[0]].float() / _numt).tolist()
            _val_list = _diff_per_sample.tolist()
            for _tv, _val in zip(_tv_list, _val_list):
                _bs = int(_tv * 10) / 10.0
                self._bin_update(_db, f'diffusion_loss_t{int(_bs * 100):02d}', _val)

        audio_per_sample, audio_valid = self._audio_loss_per_sample(
            audio_pred, audio_target, audio_mask, loss_multiplier
        )
        audio_loss = audio_per_sample.mean() * float(
            self.train_config.audio_loss_multiplier
        )
        if getattr(batch, "dopsd_anchor", False):
            audio_loss = audio_loss * self.sd.dopsd_settings.preservation_weight
        objective_eligible = objective_eligible | audio_valid
        _loss_applied = loss.detach().item()
        self.additional_logs['loss/img'] = _loss_applied
        # Canonical diffusion/* scalars: applied = what enters the objective
        # (identical to loss/img), weighted = the un-split counterfactual.
        self.additional_logs['diffusion/loss_applied'] = _loss_applied
        if _diff_weighted is not None:
            self.additional_logs['diffusion/loss_weighted'] = _diff_weighted
        if audio_pred is not None and audio_target is not None:
            self.additional_logs['loss/audio'] = audio_loss.detach().item()
            loss = loss + audio_loss

        # check for additional losses
        if self.adapter is not None and hasattr(self.adapter, "additional_loss") and self.adapter.additional_loss is not None:
            loss = loss + self.adapter.additional_loss.mean()
            objective_eligible = objective_eligible | torch.ones(
                (), dtype=torch.bool, device=loss.device
            )
            self.adapter.additional_loss = None

        if self.train_config.target_norm_std:
            # separate out the batch and channels
            pred_std = noise_pred.std([2, 3], keepdim=True)
            norm_std_loss = torch.abs(
                self.train_config.target_norm_std_value - pred_std
            ).mean()
            loss = loss + norm_std_loss
            objective_eligible = objective_eligible | torch.ones(
                (), dtype=torch.bool, device=loss.device
            )

        loss = loss + additional_loss
        if additional_objective_eligible:
            objective_eligible = objective_eligible | torch.ones(
                (), dtype=torch.bool, device=loss.device
            )

        # Depth-anchor loss: added only on depth-objective samples (in timestep
        # band, positive weight, not reg, not an alternating sample on a
        # diffusion step). Inert when depth is off (_depth_gates is None).
        if _depth_gates is not None:
            _dc_applied = self._compute_depth_anchor_loss(
                noise_pred, noisy_latents, timesteps, batch, _depth_gates,
            )
            loss = loss + _dc_applied
            # Stash the pre-detach depth contribution for the gradient-cosine
            # dual-backward. Graph-less returns (preview-only, or no sample
            # qualified) leave it unset.
            if torch.is_tensor(_dc_applied) and _dc_applied.requires_grad:
                self._dc_applied_for_grad = _dc_applied

        # Normal-anchor loss: fires on its own timestep-window samples,
        # independent of the diffusion/depth loss_split. Inert when normal is off.
        if _normal_active:
            loss = loss + self._compute_normal_anchor_loss(
                noise_pred, noisy_latents, timesteps, batch,
            )

        # Body-proportion loss: fires on its own timestep-window samples.
        if _body_proportion_active:
            loss = loss + self._compute_body_proportion_anchor_loss(
                noise_pred, noisy_latents, timesteps, batch,
            )

        # Face-identity loss: fires on its own timestep-window samples with a
        # cached GT embedding and a detected face (SCRFD quality gate).
        if _face_identity_active:
            loss = loss + self._compute_face_identity_anchor_loss(
                noise_pred, noisy_latents, timesteps, batch,
            )

        # Body-shape loss: L1 on SMPL betas, cosine-gated.
        if _body_shape_active:
            loss = loss + self._compute_body_shape_anchor_loss(
                noise_pred, noisy_latents, timesteps, batch,
            )

        # VAE-anchor loss: cross-VAE (training VAE decode -> Flux 2 VAE encode)
        # multi-scale cosine feature loss.
        if _vae_anchor_active:
            loss = loss + self._compute_vae_anchor_anchor_loss(
                noise_pred, noisy_latents, timesteps, batch,
            )

        if hasattr(self.sd, "get_additional_loss"):
            additional_model_loss = self.sd.get_additional_loss(pred, target)
            if additional_model_loss is not None:
                loss = loss + additional_model_loss
                objective_eligible = objective_eligible | torch.ones(
                    (), dtype=torch.bool, device=loss.device
                )
                self.additional_logs["additional_model_loss"] = additional_model_loss.item()
            # per-term breakdown, if the model keeps one
            self.additional_logs.update(getattr(self.sd, "additional_loss_logs", None) or {})
        if (
            _depth_gates is not None
            or _normal_active
            or _body_proportion_active
            or _face_identity_active
            or _body_shape_active
            or _vae_anchor_active
            or (self.adapter is not None and getattr(self.adapter, "additional_loss", None) is not None)
        ):
            objective_eligible = objective_eligible | torch.ones(
                (), dtype=torch.bool, device=loss.device
            )
        self._set_objective_eligibility(objective_eligible)

        if self.train_config.max_loss_debug and self.train_config.max_loss is not None:
            if loss.item() > self.train_config.max_loss:
                print_acc(f"Loss {loss.item()} is greater than max loss {self.train_config.max_loss}. Clipping to max loss.")
                print_acc(f"timesteps: {timesteps}")

        if self.train_config.max_loss is not None:
            # A saturated scalar clamp has zero backward: the optimizer
            # gradient dies while the stashed depth tensor still
            # differentiates. Flag it so the gradient-cosine diagnostic
            # (which would otherwise fabricate a cosine of -1) stays off
            # for this microbatch.
            self._last_loss_clamped = bool(loss.item() > self.train_config.max_loss)
            loss = torch.clamp(loss, max=self.train_config.max_loss)
        
        return loss

    def preprocess_batch(self, batch: 'DataLoaderBatchDTO'):
        return batch

    def get_guided_loss(
            self,
            noisy_latents: torch.Tensor,
            conditional_embeds: PromptEmbeds,
            match_adapter_assist: bool,
            network_weight_list: list,
            timesteps: torch.Tensor,
            pred_kwargs: dict,
            batch: 'DataLoaderBatchDTO',
            noise: torch.Tensor,
            unconditional_embeds: Optional[PromptEmbeds] = None,
            **kwargs
    ):
        loss = get_guidance_loss(
            noisy_latents=noisy_latents,
            conditional_embeds=conditional_embeds,
            match_adapter_assist=match_adapter_assist,
            network_weight_list=network_weight_list,
            timesteps=timesteps,
            pred_kwargs=pred_kwargs,
            batch=batch,
            noise=noise,
            sd=self.sd,
            unconditional_embeds=unconditional_embeds,
            train_config=self.train_config,
            **kwargs
        )

        return loss
    
    
    # ------------------------------------------------------------------
    #  Mean-Flow loss (Geng et al., “Mean Flows for One-step Generative
    #  Modelling”, 2025 – see Alg. 1 + Eq. (6) of the paper)
    # This version avoids jvp / double-back-prop issues with Flash-Attention
    # adapted from the work of lodestonerock
    # ------------------------------------------------------------------
    def get_mean_flow_loss(
            self,
            noisy_latents: torch.Tensor,
            conditional_embeds: PromptEmbeds,
            match_adapter_assist: bool,
            network_weight_list: list,
            timesteps: torch.Tensor,
            pred_kwargs: dict,
            batch: 'DataLoaderBatchDTO',
            noise: torch.Tensor,
            unconditional_embeds: Optional[PromptEmbeds] = None,
            **kwargs
    ):
        dtype = get_torch_dtype(self.train_config.dtype)
        total_steps = float(self.sd.noise_scheduler.config.num_train_timesteps)  # e.g. 1000
        base_eps = 1e-3
        min_time_gap = 1e-2
        
        with torch.no_grad():
            num_train_timesteps = self.sd.noise_scheduler.config.num_train_timesteps
            batch_size = batch.latents.shape[0]
            timestep_t_list = []
            timestep_r_list = []

            for i in range(batch_size):
                t1 = random.randint(0, num_train_timesteps - 1)
                t2 = random.randint(0, num_train_timesteps - 1)
                t_t = self.sd.noise_scheduler.timesteps[min(t1, t2)]
                t_r = self.sd.noise_scheduler.timesteps[max(t1, t2)]
                if (t_t - t_r).item() < min_time_gap * 1000:
                    scaled_time_gap = min_time_gap * 1000
                    if t_t.item() + scaled_time_gap > 1000:
                        t_r = t_r - scaled_time_gap
                    else:
                        t_t = t_t + scaled_time_gap
                timestep_t_list.append(t_t)
                timestep_r_list.append(t_r)

            timesteps_t = torch.stack(timestep_t_list, dim=0).float()
            timesteps_r = torch.stack(timestep_r_list, dim=0).float()

            t_frac = timesteps_t / total_steps  # [0,1]
            r_frac = timesteps_r / total_steps  # [0,1]

            latents_clean = batch.latents.to(dtype)
            noise_sample = noise.to(dtype)

            lerp_vector = latents_clean * (1.0 - t_frac[:, None, None, None]) + noise_sample * t_frac[:, None, None, None]

            eps = base_eps

            # concatenate timesteps as input for u(z, r, t)
            timesteps_cat = torch.cat([t_frac, r_frac], dim=0) * total_steps

        # model predicts u(z, r, t)
        u_pred = self.predict_noise(
            noisy_latents=lerp_vector.to(dtype),
            timesteps=timesteps_cat.to(dtype),
            conditional_embeds=conditional_embeds,
            unconditional_embeds=unconditional_embeds,
            batch=batch,
            **pred_kwargs
        )

        with torch.no_grad():
            t_frac_plus_eps = (t_frac + eps).clamp(0.0, 1.0)
            lerp_perturbed = latents_clean * (1.0 - t_frac_plus_eps[:, None, None, None]) + noise_sample * t_frac_plus_eps[:, None, None, None]
            timesteps_cat_perturbed = torch.cat([t_frac_plus_eps, r_frac], dim=0) * total_steps

            u_perturbed = self.predict_noise(
                noisy_latents=lerp_perturbed.to(dtype),
                timesteps=timesteps_cat_perturbed.to(dtype),
                conditional_embeds=conditional_embeds,
                unconditional_embeds=unconditional_embeds,
                batch=batch,
                **pred_kwargs
            )

        # compute du/dt via finite difference (detached)
        du_dt = (u_perturbed - u_pred).detach() / eps
        # du_dt = (u_perturbed - u_pred).detach()
        du_dt = du_dt.to(dtype)
        
        
        time_gap = (t_frac - r_frac)[:, None, None, None].to(dtype)
        time_gap.clamp(min=1e-4)
        u_shifted = u_pred + time_gap * du_dt
        # u_shifted = u_pred + du_dt / time_gap
        # u_shifted = u_pred

        # a step is done like this:
        # stepped_latent = model_input + (timestep_next - timestep) * model_output
        
        # flow target velocity
        # v_target = (noise_sample - latents_clean) / time_gap
        # flux predicts opposite of velocity, so we need to invert it
        v_target = (latents_clean - noise_sample) / time_gap

        # compute loss
        loss = torch.nn.functional.mse_loss(
            u_shifted.float(),
            v_target.float(),
            reduction='none'
        )

        with torch.no_grad():
            pure_loss = loss.mean().detach()
            pure_loss.requires_grad_(True)

        loss = loss.mean()
        if loss.item() > 1e3:
            pass
        self.accelerator.backward(loss)
        return pure_loss



    def get_prior_prediction(
            self,
            noisy_latents: torch.Tensor,
            conditional_embeds: PromptEmbeds,
            match_adapter_assist: bool,
            network_weight_list: list,
            timesteps: torch.Tensor,
            pred_kwargs: dict,
            batch: 'DataLoaderBatchDTO',
            noise: torch.Tensor,
            unconditional_embeds: Optional[PromptEmbeds] = None,
            conditioned_prompts=None,
            **kwargs
    ):
        # todo for embeddings, we need to run without trigger words
        was_unet_training = self.sd.unet.training
        was_network_active = False
        if self.network is not None:
            was_network_active = self.network.is_active
            self.network.is_active = False
        can_disable_adapter = False
        was_adapter_active = False
        if self.adapter is not None and (isinstance(self.adapter, IPAdapter) or
                                         isinstance(self.adapter, ReferenceAdapter) or
                                         (isinstance(self.adapter, CustomAdapter))
        ):
            can_disable_adapter = True
            was_adapter_active = self.adapter.is_active
            self.adapter.is_active = False

        try:
            if self.train_config.unload_text_encoder and self.adapter is not None and not isinstance(self.adapter, CustomAdapter):
                raise ValueError("Prior predictions currently do not support unloading text encoder with adapter")
            # do a prediction here so we can match its output with network multiplier set to 0.0
            with torch.no_grad():
                dtype = get_torch_dtype(self.train_config.dtype)

                embeds_to_use = conditional_embeds.clone().detach()
                # handle clip vision adapter by removing triggers from prompt and replacing with the class name
                if (self.adapter is not None and isinstance(self.adapter, ClipVisionAdapter)) or self.embedding is not None:
                    prompt_list = batch.get_caption_list()
                    class_name = ''

                    triggers = []
                    remove_tokens = []

                    if self.embed_config is not None:
                        triggers.append(self.embed_config.trigger)
                        for i in range(1, self.embed_config.tokens):
                            remove_tokens.append(f"{self.embed_config.trigger}_{i}")
                        if self.embed_config.trigger_class_name is not None:
                            class_name = self.embed_config.trigger_class_name

                    if self.adapter is not None:
                        triggers.append(self.adapter_config.trigger)
                        for i in range(1, self.adapter_config.num_tokens):
                            remove_tokens.append(f"{self.adapter_config.trigger}_{i}")
                        if self.adapter_config.trigger_class_name is not None:
                            class_name = self.adapter_config.trigger_class_name

                    for idx, prompt in enumerate(prompt_list):
                        for remove_token in remove_tokens:
                            prompt = prompt.replace(remove_token, '')
                        prompt = replace_trigger_tokens(prompt, class_name)
                        for trigger in triggers:
                            prompt = prompt.replace(trigger, class_name)
                        prompt_list[idx] = prompt

                    # only this branch swaps the embeds (trigger-free prompt);
                    # everyone else keeps the conditional_embeds passed in
                    # (D-OPSD teacher, DOP / blank preservation, ...)
                    if batch.prompt_embeds is not None:
                        embeds_to_use = batch.prompt_embeds.clone().to(self.device_torch, dtype=dtype)
                    else:
                        prompt_kwargs = {}
                        if self.sd.encode_control_in_text_embeddings and batch.control_tensor is not None:
                            prompt_kwargs['control_images'] = batch.control_tensor.to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                            prompt_kwargs['target_size'] = self.get_batch_target_size(batch)
                        embeds_to_use = self.sd.encode_prompt(
                            prompt_list,
                            long_prompts=self.do_long_prompts,
                            **prompt_kwargs).to(
                            self.device_torch,
                            dtype=dtype
                        ).detach()

                # dont use network on this
                # self.network.multiplier = 0.0
                self.sd.unet.eval()

                if self.adapter is not None and isinstance(self.adapter, IPAdapter) and not self.sd.is_flux and not self.sd.is_lumina2:
                    # we need to remove the image embeds from the prompt except for flux
                    embeds_to_use: PromptEmbeds = embeds_to_use.clone().detach()
                    end_pos = embeds_to_use.text_embeds.shape[1] - self.adapter_config.num_tokens
                    embeds_to_use.text_embeds = embeds_to_use.text_embeds[:, :end_pos, :]
                    if unconditional_embeds is not None:
                        unconditional_embeds = unconditional_embeds.clone().detach()
                        unconditional_embeds.text_embeds = unconditional_embeds.text_embeds[:, :end_pos]

                if unconditional_embeds is not None:
                    unconditional_embeds = unconditional_embeds.to(self.device_torch, dtype=dtype).detach()

                guidance_embedding_scale = self.train_config.cfg_scale
                if self.train_config.do_guidance_loss:
                    guidance_embedding_scale = self._guidance_loss_target_batch

                prior_pred = self.sd.predict_noise(
                    latents=noisy_latents.to(self.device_torch, dtype=dtype).detach(),
                    conditional_embeddings=embeds_to_use.to(self.device_torch, dtype=dtype).detach(),
                    unconditional_embeddings=unconditional_embeds,
                    timestep=timesteps,
                    guidance_scale=self.train_config.cfg_scale,
                    guidance_embedding_scale=guidance_embedding_scale,
                    rescale_cfg=self.train_config.cfg_rescale,
                    batch=batch,
                    **({
                        "detach_unconditional": False,
                        "bypass_guidance_embedding": self.train_config.bypass_guidance_embedding,
                    } if getattr(self, "isolation_config", None) is not None else {}),
                    **pred_kwargs  # adapter residuals in here
                )
                prior_pred = prior_pred.detach()
                # remove the residuals as we wont use them on prediction when matching control
                if match_adapter_assist and 'down_intrablock_additional_residuals' in pred_kwargs:
                    del pred_kwargs['down_intrablock_additional_residuals']
                if match_adapter_assist and 'down_block_additional_residuals' in pred_kwargs:
                    del pred_kwargs['down_block_additional_residuals']
                if match_adapter_assist and 'mid_block_additional_residual' in pred_kwargs:
                    del pred_kwargs['mid_block_additional_residual']
        finally:
            if was_unet_training:
                self.sd.unet.train()
            if can_disable_adapter and self.adapter is not None:
                self.adapter.is_active = was_adapter_active
            if self.network is not None:
                self.network.is_active = was_network_active
        return prior_pred

    def _dop_trigger_map(self, item=None) -> dict:
        # a dataset may override the train level map (a Multi Concept job trains
        # different subjects in different datasets)
        dataset_config = getattr(item, 'dataset_config', None)
        dataset_map = getattr(dataset_config, 'dop_trigger_map', None)
        if dataset_map:
            return dataset_map
        return self.train_config.dop_trigger_map

    def _static_dop_classes(self) -> List[str]:
        """Classes that need a static embed, over every dataset's own map.

        A dataset without cached text embeddings gets one class embed for the
        whole batch, so a job with such a dataset can only use a single class.
        """
        classes = dop_classes(
            self.train_config.diff_output_preservation_class,
            [
                (
                    dataset.trigger_word if dataset.trigger_word is not None else self.trigger_word,
                    dataset.dop_trigger_map or self.train_config.dop_trigger_map,
                )
                for dataset in self.dataset_configs
            ] or [(self.trigger_word, self.train_config.dop_trigger_map)],
        )
        uncached = not self.is_caching_text_embeddings or any(
            not dataset.cache_text_embeddings for dataset in self.dataset_configs
        )
        if len(classes) > 1 and uncached:
            raise ValueError(
                "This job uses more than one preservation class "
                f"({', '.join(repr(name) for name in classes)}), which needs one DOP "
                "embedding per batch item. Set cache_text_embeddings: true so they are "
                "cached per item, or use a single class: map every trigger, including "
                "each trigger_word, to the same class in every dataset."
            )
        return classes

    def _preservation_prompts(self, prompts, file_items):
        isolation = getattr(self, "isolation_config", None)
        if isolation is not None and isolation.subjects:
            return [isolation.preservation_caption(prompt) for prompt in prompts]
        class_name = self.train_config.diff_output_preservation_class
        result = []
        for prompt, item in zip(prompts, file_items):
            trigger = item.trigger_word if item.trigger_word is not None else self.trigger_word
            # swaps every mapped trigger for its class in one pass, then falls
            # back to the dataset/global trigger word for anything unmapped
            result.append(dop_caption(prompt, trigger, class_name, self._dop_trigger_map(item)))
        return result

    def _cached_preservation_embeds(self, batch, dtype):
        cached = batch.dop_prompt_embeds
        if cached is None:
            if getattr(self, "isolation_config", None) is not None:
                raise ValueError("identity_isolation requires per-item dop_prompt_embeds; rebuild the text embedding cache")
            by_class = self.cached_dop_class_embeds
            if not isinstance(by_class, dict):
                return by_class
            if not by_class:
                raise ValueError("diff_output_preservation has no cached class conditioning; rebuild the text embedding cache")
            if len(by_class) == 1:
                return next(iter(by_class.values()))
            # one class per item is only expressible as per-item embeds
            raise ValueError(
                "dop_trigger_map maps captions to more than one preservation class, so "
                "every batch item needs its own preservation embedding. Set "
                "cache_text_embeddings: true so the per-item DOP embeddings are built, "
                "or keep a single class for the whole job."
            )
        if getattr(self, "isolation_config", None) is not None:
            values = cached.text_embeds
            if isinstance(values, (tuple, list)):
                count = len(values) if values[0].ndim == 2 else values[0].shape[0]
            else:
                count = values.shape[0]
            if count != len(batch.file_items):
                raise ValueError("identity_isolation requires one preservation conditioning per batch item; rebuild the text embedding cache")
        return cached.clone().detach().to(self.device_torch, dtype=dtype)

    def _preservation_prediction_loss(
        self, *, noisy_latents, timesteps, preservation_embeds,
        unconditional_embeds, batch, pred_kwargs, prior_pred, multiplier,
    ):
        prediction = self.predict_noise(
            noisy_latents=noisy_latents,
            timesteps=timesteps,
            conditional_embeds=preservation_embeds,
            unconditional_embeds=unconditional_embeds,
            batch=batch,
            **pred_kwargs,
        )
        isolation = getattr(self, "isolation_config", None) is not None
        plan = getattr(self, '_token_keep', None)
        keep_weight = None if plan is None else plan.loss_weight(self.train_config.background_kept_reweight)
        if keep_weight is not None and not isolation:
            # both passes ran the same kept tokens; dropped rows are zero in
            # both and weigh 0, kept background counts 1/share, over the
            # whole picture's element count (as the unthinned mean)
            raw = preservation_mse_kept(prediction, prior_pred, keep_weight)
            weighted = raw * multiplier
        else:
            raw, weighted = preservation_mse(prediction, prior_pred, multiplier, isolation=isolation)
        self.additional_logs["loss/preservation"] = weighted.item()
        if isolation:
            count = int(noisy_latents.shape[0])
            self._isolation_dop_pass_count = getattr(self, "_isolation_dop_pass_count", 0) + 1
            self._isolation_preservation_samples = getattr(self, "_isolation_preservation_samples", 0) + count
            self._isolation_preservation_raw = getattr(self, "_isolation_preservation_raw", 0.0) + raw.item() * count
            self._isolation_preservation_weighted = getattr(self, "_isolation_preservation_weighted", 0.0) + weighted.item() * count
            self.additional_logs["isolation/preservation_raw"] = self._isolation_preservation_raw / self._isolation_preservation_samples
            self.additional_logs["isolation/preservation_weighted"] = self._isolation_preservation_weighted / self._isolation_preservation_samples
            self.additional_logs["isolation/preservation_pass_count"] = self._isolation_dop_pass_count
        return prediction, weighted

    def before_unet_predict(self):
        pass

    def after_unet_predict(self):
        pass

    def _mem_diag(self, label: str) -> None:
        # Phase 2 investigation tooling (env-gated, inert in normal runs).
        # Captures live vs reserved CUDA memory at step boundaries to
        # distinguish cross-step tensor retention from activation pressure.
        import os
        if os.environ.get('KREA2_MEM_DIAG', '0') != '1':
            return
        if not torch.cuda.is_available():
            return
        gb = 1024 ** 3
        alloc = torch.cuda.memory_allocated() / gb
        reserv = torch.cuda.memory_reserved() / gb
        peak_a = torch.cuda.max_memory_allocated() / gb
        peak_r = torch.cuda.max_memory_reserved() / gb
        free, _ = torch.cuda.mem_get_info()
        print_acc(
            f"[memdiag] step={self.step_num} {label:>14} | "
            f"alloc={alloc:6.2f}G reserv={reserv:6.2f}G | "
            f"peak_alloc={peak_a:6.2f}G peak_reserv={peak_r:6.2f}G | "
            f"gpu_free={free / gb:6.2f}G"
        )
    def end_of_training_loop(self):
        pass

    def predict_noise(
        self,
        noisy_latents: torch.Tensor,
        timesteps: Union[int, torch.Tensor] = 1,
        conditional_embeds: Union[PromptEmbeds, None] = None,
        unconditional_embeds: Union[PromptEmbeds, None] = None,
        batch: Optional['DataLoaderBatchDTO'] = None,
        is_primary_pred: bool = False,
        **kwargs,
    ):
        dtype = get_torch_dtype(self.train_config.dtype)
        guidance_embedding_scale = self.train_config.cfg_scale
        if self.train_config.do_guidance_loss:
            guidance_embedding_scale = self._guidance_loss_target_batch
        return self.sd.predict_noise(
            latents=noisy_latents.to(self.device_torch, dtype=dtype),
            conditional_embeddings=conditional_embeds.to(self.device_torch, dtype=dtype),
            unconditional_embeddings=unconditional_embeds,
            timestep=timesteps,
            guidance_scale=self.train_config.cfg_scale,
            guidance_embedding_scale=guidance_embedding_scale,
            detach_unconditional=False,
            rescale_cfg=self.train_config.cfg_rescale,
            bypass_guidance_embedding=self.train_config.bypass_guidance_embedding,
            batch=batch,
            **kwargs
        )
    

    def train_llm_accumulation(self, batch: DataLoaderBatchDTO, accum_scale: float = 1.0):
        """Text-generating models (BaseModel.is_llm): no noise, scheduler, VAE or prompt
        encoding. The model computes its own loss from the batch (cached media + captions)
        and reports per-term logs through additional_loss_logs."""
        network = self.network if self.network is not None else BlankNetwork()
        network.multiplier = batch.get_network_weight_list()
        with torch.no_grad():
            loss_multiplier = torch.tensor(batch.loss_multiplier_list).to(self.device_torch, dtype=torch.float32)
        with network:
            with self.timer('llm_loss'):
                loss = self.sd.get_llm_loss(batch)
            self.additional_logs.update(getattr(self.sd, "additional_loss_logs", None) or {})
            if not torch.isfinite(loss).all():
                raise FloatingPointError(
                    "nonfinite language-model objective; inspect model loss terms"
                )
            with self.timer('backward'):
                if not uses_adaptive_lr_step_scale(self.train_config):
                    loss = loss * loss_multiplier.mean()
                # backward stays inside the network context (see the note in the diffusion path)
                self.accelerator.backward(loss * accum_scale if accum_scale != 1.0 else loss)
        return loss.detach()

    def train_single_accumulation(self, batch: DataLoaderBatchDTO, accum_scale: float = 1.0):
        # accum_scale: 1 / number of micro-batches accumulated per optimizer step, so the
        # summed gradients equal the mean over the effective batch. Applied to the backward
        # only; the returned loss stays unscaled for logging.
        if getattr(self.sd, 'is_llm', False):
            return self.train_llm_accumulation(batch, accum_scale=accum_scale)
        do_dop = dop_selected(
            getattr(self, "isolation_config", None),
            self._completed_update_clock(),
            self.train_config.diff_output_preservation,
        )
        if getattr(self, "isolation_config", None) is not None:
            do_dop = getattr(self, "_isolation_dop_selected", do_dop)
            if batch.unconditional_latents is not None or self.do_guided_loss:
                raise ValueError("identity_isolation does not support guided training batches")
            if do_dop and any(getattr(item, "prior_reg", False) for item in batch.file_items):
                raise ValueError("identity_isolation DOP cannot share the prior_reg reference caption")
        self._mem_diag('step_start')
        with torch.no_grad():
            self.timer.start('preprocess_batch')
            if isinstance(self.adapter, CustomAdapter):
                batch = self.adapter.edit_batch_raw(batch)
            batch = self.preprocess_batch(batch)
            if isinstance(self.adapter, CustomAdapter):
                batch = self.adapter.edit_batch_processed(batch)
            dtype = get_torch_dtype(self.train_config.dtype)
            # sanity check
            if self.sd.vae.dtype != self.sd.vae_torch_dtype:
                self.sd.vae = self.sd.vae.to(self.sd.vae_torch_dtype)
            if isinstance(self.sd.text_encoder, list):
                for encoder in self.sd.text_encoder:
                    if encoder.dtype != self.sd.te_torch_dtype:
                        encoder.to(self.sd.te_torch_dtype)
            else:
                if self.sd.text_encoder.dtype != self.sd.te_torch_dtype:
                    self.sd.text_encoder.to(self.sd.te_torch_dtype)

            noisy_latents, noise, timesteps, conditioned_prompts, imgs = self.process_general_training_batch(batch)
            if self.train_config.do_cfg or self.train_config.do_random_cfg:
                # pick random negative prompts
                if self.negative_prompt_pool is not None:
                    negative_prompts = []
                    for i in range(noisy_latents.shape[0]):
                        num_neg = random.randint(1, self.train_config.max_negative_prompts)
                        this_neg_prompts = [random.choice(self.negative_prompt_pool) for _ in range(num_neg)]
                        this_neg_prompt = ', '.join(this_neg_prompts)
                        negative_prompts.append(this_neg_prompt)
                    self.batch_negative_prompt = negative_prompts
                else:
                    self.batch_negative_prompt = ['' for _ in range(batch.latents.shape[0])]

            if self.adapter and isinstance(self.adapter, CustomAdapter):
                # condition the prompt
                # todo handle more than one adapter image
                conditioned_prompts = self.adapter.condition_prompt(conditioned_prompts)

            network_weight_list = batch.get_network_weight_list()
            if self.train_config.single_item_batching:
                network_weight_list = network_weight_list + network_weight_list

            has_adapter_img = batch.control_tensor is not None
            has_clip_image = batch.clip_image_tensor is not None
            has_clip_image_embeds = batch.clip_image_embeds is not None
            # force it to be true if doing regs as we handle those differently
            if any([batch.file_items[idx].is_reg for idx in range(len(batch.file_items))]):
                has_clip_image = True
                if self._clip_image_embeds_unconditional is not None:
                    has_clip_image_embeds = True  # we are caching embeds, handle that differently
                    has_clip_image = False

            # do prior pred if prior regularization batch
            do_reg_prior = False
            if any([batch.file_items[idx].prior_reg for idx in range(len(batch.file_items))]):
                do_reg_prior = True

            if self.adapter is not None and isinstance(self.adapter, IPAdapter) and not has_clip_image and has_adapter_img:
                raise ValueError(
                    "IPAdapter control image is now 'clip_image_path' instead of 'control_path'. Please update your dataset config ")

            match_adapter_assist = False

            # check if we are matching the adapter assistant
            if self.assistant_adapter:
                if self.train_config.match_adapter_chance == 1.0:
                    match_adapter_assist = True
                elif self.train_config.match_adapter_chance > 0.0:
                    match_adapter_assist = torch.rand(
                        (1,), device=self.device_torch, dtype=dtype
                    ) < self.train_config.match_adapter_chance

            self.timer.stop('preprocess_batch')
            self._record_adaptive_lr_members(batch)


            is_reg = False
            loss_multiplier = torch.ones((noisy_latents.shape[0], 1, 1, 1), device=self.device_torch, dtype=dtype)
            for idx, file_item in enumerate(batch.file_items):
                if file_item.is_reg:
                    loss_multiplier[idx] = loss_multiplier[idx] * self.train_config.reg_weight
                    is_reg = True

            adapter_images = None
            sigmas = None
            if has_adapter_img and (self.adapter or self.assistant_adapter):
                with self.timer('get_adapter_images'):
                    # todo move this to data loader
                    if batch.control_tensor is not None:
                        adapter_images = batch.control_tensor.to(self.device_torch, dtype=dtype).detach()
                        # match in channels
                        if self.assistant_adapter is not None:
                            in_channels = self.assistant_adapter.config.in_channels
                            if adapter_images.shape[1] != in_channels:
                                # we need to match the channels
                                adapter_images = adapter_images[:, :in_channels, :, :]
                    else:
                        raise NotImplementedError("Adapter images now must be loaded with dataloader")

            clip_images = None
            if has_clip_image:
                with self.timer('get_clip_images'):
                    # todo move this to data loader
                    if batch.clip_image_tensor is not None:
                        clip_images = batch.clip_image_tensor.to(self.device_torch, dtype=dtype).detach()

            mask_multiplier = torch.ones(
                (noisy_latents.shape[0], 1, 1, 1),
                device=self.device_torch,
                dtype=torch.float32,
            )
            if batch.mask_tensor is not None and self.sd.do_masked_loss:
                with self.timer('get_mask_multiplier'):
                    # Keep focus masks in FP32; per-sample normalization is
                    # performed when reducing the elementwise loss.
                    mask_multiplier = batch.mask_tensor.to(
                        self.device_torch, dtype=torch.float32
                    ).detach()
                    # scale down to the size of the latents, mask multiplier shape(bs, 1, width, height), noisy_latents shape(bs, channels, width, height)
                    if len(noisy_latents.shape) == 5:
                        # video B,C,T,H,W
                        h = noisy_latents.shape[3]
                        w = noisy_latents.shape[4]
                    else:
                        h = noisy_latents.shape[2]
                        w = noisy_latents.shape[3]
                    mask_multiplier = torch.nn.functional.interpolate(
                        mask_multiplier, size=(h, w)
                    )
                    # Expand to channels while preserving FP32; reduction
                    # normalizes each sample independently.
                    mask_multiplier = mask_multiplier.expand(
                        -1, noisy_latents.shape[1], -1, -1
                    )

        def get_adapter_multiplier():
            if self.adapter and isinstance(self.adapter, T2IAdapter):
                # training a t2i adapter, not using as assistant.
                return 1.0
            elif match_adapter_assist:
                # training a texture. We want it high
                adapter_strength_min = 0.9
                adapter_strength_max = 1.0
            else:
                # training with assistance, we want it low
                # adapter_strength_min = 0.4
                # adapter_strength_max = 0.7
                adapter_strength_min = 0.5
                adapter_strength_max = 1.1

            adapter_conditioning_scale = torch.rand(
                (1,), device=self.device_torch, dtype=dtype
            )

            adapter_conditioning_scale = value_map(
                adapter_conditioning_scale,
                0.0,
                1.0,
                adapter_strength_min,
                adapter_strength_max
            )
            return adapter_conditioning_scale

        # flush()
        with self.timer('grad_setup'):

            # text encoding
            grad_on_text_encoder = False
            if self.train_config.train_text_encoder:
                grad_on_text_encoder = True

            if self.embedding is not None:
                grad_on_text_encoder = True

            if self.adapter and isinstance(self.adapter, ClipVisionAdapter):
                grad_on_text_encoder = True

            if self.adapter_config and self.adapter_config.type == 'te_augmenter':
                grad_on_text_encoder = True

            # have a blank network so we can wrap it in a context and set multipliers without checking every time
            if self.network is not None:
                network = self.network
            else:
                network = BlankNetwork()

            # set the weights
            network.multiplier = network_weight_list

        # activate network if it exits

        prompts_1 = conditioned_prompts
        prompts_2 = None
        if self.train_config.short_and_long_captions_encoder_split and self.sd.is_xl:
            prompts_1 = batch.get_caption_short_list()
            prompts_2 = conditioned_prompts

            # make the batch splits
        if self.train_config.single_item_batching:
            if self.model_config.refiner_name_or_path is not None:
                raise ValueError("Single item batching is not supported when training the refiner")
            batch_size = noisy_latents.shape[0]
            # chunk/split everything
            noisy_latents_list = torch.chunk(noisy_latents, batch_size, dim=0)
            noise_list = torch.chunk(noise, batch_size, dim=0)
            timesteps_list = torch.chunk(timesteps, batch_size, dim=0)
            conditioned_prompts_list = [[prompt] for prompt in prompts_1]
            if imgs is not None:
                imgs_list = torch.chunk(imgs, batch_size, dim=0)
            else:
                imgs_list = [None for _ in range(batch_size)]
            if adapter_images is not None:
                adapter_images_list = torch.chunk(adapter_images, batch_size, dim=0)
            else:
                adapter_images_list = [None for _ in range(batch_size)]
            if clip_images is not None:
                clip_images_list = torch.chunk(clip_images, batch_size, dim=0)
            else:
                clip_images_list = [None for _ in range(batch_size)]
            mask_multiplier_list = torch.chunk(mask_multiplier, batch_size, dim=0)
            if prompts_2 is None:
                prompt_2_list = [None for _ in range(batch_size)]
            else:
                prompt_2_list = [[prompt] for prompt in prompts_2]

        else:
            noisy_latents_list = [noisy_latents]
            noise_list = [noise]
            timesteps_list = [timesteps]
            conditioned_prompts_list = [prompts_1]
            imgs_list = [imgs]
            adapter_images_list = [adapter_images]
            clip_images_list = [clip_images]
            mask_multiplier_list = [mask_multiplier]
            if prompts_2 is None:
                prompt_2_list = [None]
            else:
                prompt_2_list = [prompts_2]

        for noisy_latents, noise, timesteps, conditioned_prompts, imgs, adapter_images, clip_images, mask_multiplier, prompt_2 in zip(
                noisy_latents_list,
                noise_list,
                timesteps_list,
                conditioned_prompts_list,
                imgs_list,
                adapter_images_list,
                clip_images_list,
                mask_multiplier_list,
                prompt_2_list
        ):

            # if self.train_config.negative_prompt is not None:
            #     # add negative prompt
            #     conditioned_prompts = conditioned_prompts + [self.train_config.negative_prompt for x in
            #                                                  range(len(conditioned_prompts))]
            #     if prompt_2 is not None:
            #         prompt_2 = prompt_2 + [self.train_config.negative_prompt for x in range(len(prompt_2))]

            with (network):
                # encode clip adapter here so embeds are active for tokenizer
                if self.adapter and isinstance(self.adapter, ClipVisionAdapter):
                    with self.timer('encode_clip_vision_embeds'):
                        if has_clip_image:
                            conditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                clip_images.detach().to(self.device_torch, dtype=dtype),
                                is_training=True,
                                has_been_preprocessed=True
                            )
                        else:
                            # just do a blank one
                            conditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                torch.zeros(
                                    (noisy_latents.shape[0], 3, 512, 512),
                                    device=self.device_torch, dtype=dtype
                                ),
                                is_training=True,
                                has_been_preprocessed=True,
                                drop=True
                            )
                        # it will be injected into the tokenizer when called
                        self.adapter(conditional_clip_embeds)

                # do the custom adapter after the prior prediction
                if self.adapter and isinstance(self.adapter, CustomAdapter) and (has_clip_image or is_reg):
                    quad_count = random.randint(1, 4)
                    self.adapter.train()
                    self.adapter.trigger_pre_te(
                        tensors_preprocessed=clip_images if not is_reg else None,  # on regs we send none to get random noise
                        is_training=True,
                        has_been_preprocessed=True,
                        quad_count=quad_count,
                        batch_tensor=batch.tensor if not is_reg else None,
                        batch_size=noisy_latents.shape[0]
                    )

                with self.timer('encode_prompt'):
                    unconditional_embeds = None
                    prompt_kwargs = {}
                    if self.sd.encode_control_in_text_embeddings and batch.control_tensor is not None:
                        prompt_kwargs['control_images'] = batch.control_tensor.to(self.sd.device_torch, dtype=self.sd.torch_dtype)
                        prompt_kwargs['target_size'] = self.get_batch_target_size(batch)
                    if self.train_config.unload_text_encoder or self.is_caching_text_embeddings:
                        with torch.set_grad_enabled(False):
                            if batch.prompt_embeds is not None:
                                # use the cached embeds
                                conditional_embeds = batch.prompt_embeds.clone().detach().to(
                                    self.device_torch, dtype=dtype
                                )
                            else:
                                embeds_to_use = self.cached_blank_embeds.clone().detach().to(
                                    self.device_torch, dtype=dtype
                                )
                                if self.cached_trigger_embeds is not None and not is_reg:
                                    embeds_to_use = self.cached_trigger_embeds.clone().detach().to(
                                        self.device_torch, dtype=dtype
                                    )
                                conditional_embeds = concat_prompt_embeds(
                                    [embeds_to_use] * noisy_latents.shape[0]
                                )
                            if self.train_config.do_cfg:
                                unconditional_embeds = self.cached_blank_embeds.clone().detach().to(
                                    self.device_torch, dtype=dtype
                                )
                                unconditional_embeds = concat_prompt_embeds(
                                    [unconditional_embeds] * noisy_latents.shape[0]
                                )

                            if do_dop:
                                self.diff_output_preservation_embeds = self._cached_preservation_embeds(batch, dtype)

                            if isinstance(self.adapter, CustomAdapter):
                                self.adapter.is_unconditional_run = False

                    elif grad_on_text_encoder:
                        with torch.set_grad_enabled(True):
                            if isinstance(self.adapter, CustomAdapter):
                                self.adapter.is_unconditional_run = False
                            conditional_embeds = self.sd.encode_prompt(
                                conditioned_prompts, prompt_2,
                                dropout_prob=self.train_config.prompt_dropout_prob,
                                long_prompts=self.do_long_prompts,
                                **prompt_kwargs
                            ).to(
                                self.device_torch,
                                dtype=dtype)

                            if self.train_config.do_cfg:
                                if isinstance(self.adapter, CustomAdapter):
                                    self.adapter.is_unconditional_run = True
                                # todo only do one and repeat it
                                unconditional_embeds = self.sd.encode_prompt(
                                    self.batch_negative_prompt,
                                    self.batch_negative_prompt,
                                    dropout_prob=self.train_config.prompt_dropout_prob,
                                    long_prompts=self.do_long_prompts,
                                    **prompt_kwargs
                                ).to(
                                    self.device_torch,
                                    dtype=dtype)
                                if isinstance(self.adapter, CustomAdapter):
                                    self.adapter.is_unconditional_run = False
                    else:
                        with torch.set_grad_enabled(False):
                            # make sure it is in eval mode
                            if isinstance(self.sd.text_encoder, list):
                                for te in self.sd.text_encoder:
                                    te.eval()
                            else:
                                self.sd.text_encoder.eval()
                            if isinstance(self.adapter, CustomAdapter):
                                self.adapter.is_unconditional_run = False
                            if self.sd.encode_control_in_text_embeddings and batch.control_tensor_list is not None:
                                prompt_kwargs['control_images'] = batch.control_tensor_list
                                prompt_kwargs['target_size'] = self.get_batch_target_size(batch)
                            conditional_embeds = self.sd.encode_prompt(
                                conditioned_prompts, prompt_2,
                                dropout_prob=self.train_config.prompt_dropout_prob,
                                long_prompts=self.do_long_prompts,
                                **prompt_kwargs
                            ).to(
                                self.device_torch,
                                dtype=dtype)
                            if self.train_config.do_cfg:
                                if isinstance(self.adapter, CustomAdapter):
                                    self.adapter.is_unconditional_run = True
                                unconditional_embeds = self.sd.encode_prompt(
                                    self.batch_negative_prompt,
                                    dropout_prob=self.train_config.prompt_dropout_prob,
                                    long_prompts=self.do_long_prompts,
                                    **prompt_kwargs
                                ).to(
                                    self.device_torch,
                                    dtype=dtype)
                                if isinstance(self.adapter, CustomAdapter):
                                    self.adapter.is_unconditional_run = False
                            
                            if do_dop:
                                dop_prompts = self._preservation_prompts(conditioned_prompts, batch.file_items)
                                dop_prompts_2 = self._preservation_prompts(prompt_2, batch.file_items) if prompt_2 is not None else None
                                self.diff_output_preservation_embeds = self.sd.encode_prompt(
                                    dop_prompts, dop_prompts_2,
                                    dropout_prob=self.train_config.prompt_dropout_prob,
                                    long_prompts=self.do_long_prompts,
                                    **prompt_kwargs
                                ).to(
                                    self.device_torch,
                                    dtype=dtype)
                        # detach the embeddings
                        conditional_embeds = conditional_embeds.detach()
                        if self.train_config.do_cfg:
                            unconditional_embeds = unconditional_embeds.detach()
                    
                    if self.decorator:
                        conditional_embeds.text_embeds = self.decorator(
                            conditional_embeds.text_embeds
                        )
                        if self.train_config.do_cfg:
                            unconditional_embeds.text_embeds = self.decorator(
                                unconditional_embeds.text_embeds, 
                                is_unconditional=True
                            )

                # flush()
                pred_kwargs = {}

                if has_adapter_img:
                    if (self.adapter and isinstance(self.adapter, T2IAdapter)) or (
                            self.assistant_adapter and isinstance(self.assistant_adapter, T2IAdapter)):
                        with torch.set_grad_enabled(self.adapter is not None):
                            adapter = self.assistant_adapter if self.assistant_adapter is not None else self.adapter
                            adapter_multiplier = get_adapter_multiplier()
                            with self.timer('encode_adapter'):
                                down_block_additional_residuals = adapter(adapter_images)
                                if self.assistant_adapter:
                                    # not training. detach
                                    down_block_additional_residuals = [
                                        sample.to(dtype=dtype).detach() * adapter_multiplier for sample in
                                        down_block_additional_residuals
                                    ]
                                else:
                                    down_block_additional_residuals = [
                                        sample.to(dtype=dtype) * adapter_multiplier for sample in
                                        down_block_additional_residuals
                                    ]

                                pred_kwargs['down_intrablock_additional_residuals'] = down_block_additional_residuals

                if self.adapter and isinstance(self.adapter, IPAdapter):
                    with self.timer('encode_adapter_embeds'):
                        # number of images to do if doing a quad image
                        quad_count = random.randint(1, 4)
                        image_size = self.adapter.input_size
                        if has_clip_image_embeds:
                            # todo handle reg images better than this
                            if is_reg:
                                # get unconditional image embeds from cache
                                embeds = [
                                    load_file(random.choice(batch.clip_image_embeds_unconditional)) for i in
                                    range(noisy_latents.shape[0])
                                ]
                                conditional_clip_embeds = self.adapter.parse_clip_image_embeds_from_cache(
                                    embeds,
                                    quad_count=quad_count
                                )

                                if self.train_config.do_cfg:
                                    embeds = [
                                        load_file(random.choice(batch.clip_image_embeds_unconditional)) for i in
                                        range(noisy_latents.shape[0])
                                    ]
                                    unconditional_clip_embeds = self.adapter.parse_clip_image_embeds_from_cache(
                                        embeds,
                                        quad_count=quad_count
                                    )

                            else:
                                conditional_clip_embeds = self.adapter.parse_clip_image_embeds_from_cache(
                                    batch.clip_image_embeds,
                                    quad_count=quad_count
                                )
                                if self.train_config.do_cfg:
                                    unconditional_clip_embeds = self.adapter.parse_clip_image_embeds_from_cache(
                                        batch.clip_image_embeds_unconditional,
                                        quad_count=quad_count
                                    )
                        elif is_reg:
                            # we will zero it out in the img embedder
                            clip_images = torch.zeros(
                                (noisy_latents.shape[0], 3, image_size, image_size),
                                device=self.device_torch, dtype=dtype
                            ).detach()
                            # drop will zero it out
                            conditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                clip_images,
                                drop=True,
                                is_training=True,
                                has_been_preprocessed=False,
                                quad_count=quad_count
                            )
                            if self.train_config.do_cfg:
                                unconditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                    torch.zeros(
                                        (noisy_latents.shape[0], 3, image_size, image_size),
                                        device=self.device_torch, dtype=dtype
                                    ).detach(),
                                    is_training=True,
                                    drop=True,
                                    has_been_preprocessed=False,
                                    quad_count=quad_count
                                )
                        elif has_clip_image:
                            conditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                clip_images.detach().to(self.device_torch, dtype=dtype),
                                is_training=True,
                                has_been_preprocessed=True,
                                quad_count=quad_count,
                                # do cfg on clip embeds to normalize the embeddings for when doing cfg
                                # cfg_embed_strength=3.0 if not self.train_config.do_cfg else None
                                # cfg_embed_strength=3.0 if not self.train_config.do_cfg else None
                            )
                            if self.train_config.do_cfg:
                                unconditional_clip_embeds = self.adapter.get_clip_image_embeds_from_tensors(
                                    clip_images.detach().to(self.device_torch, dtype=dtype),
                                    is_training=True,
                                    drop=True,
                                    has_been_preprocessed=True,
                                    quad_count=quad_count
                                )
                        else:
                            print_acc("No Clip Image")
                            print_acc([file_item.path for file_item in batch.file_items])
                            raise ValueError("Could not find clip image")

                    if not self.adapter_config.train_image_encoder:
                        # we are not training the image encoder, so we need to detach the embeds
                        conditional_clip_embeds = conditional_clip_embeds.detach()
                        if self.train_config.do_cfg:
                            unconditional_clip_embeds = unconditional_clip_embeds.detach()

                    with self.timer('encode_adapter'):
                        self.adapter.train()
                        conditional_embeds = self.adapter(
                            conditional_embeds.detach(),
                            conditional_clip_embeds,
                            is_unconditional=False
                        )
                        if self.train_config.do_cfg:
                            unconditional_embeds = self.adapter(
                                unconditional_embeds.detach(),
                                unconditional_clip_embeds,
                                is_unconditional=True
                            )
                        else:
                            # wipe out unconsitional
                            self.adapter.last_unconditional = None

                if self.adapter and isinstance(self.adapter, ReferenceAdapter):
                    # pass in our scheduler
                    self.adapter.noise_scheduler = self.lr_scheduler
                    if has_clip_image or has_adapter_img:
                        img_to_use = clip_images if has_clip_image else adapter_images
                        # currently 0-1 needs to be -1 to 1
                        reference_images = ((img_to_use - 0.5) * 2).detach().to(self.device_torch, dtype=dtype)
                        self.adapter.set_reference_images(reference_images)
                        self.adapter.noise_scheduler = self.sd.noise_scheduler
                    elif is_reg:
                        self.adapter.set_blank_reference_images(noisy_latents.shape[0])
                    else:
                        self.adapter.set_reference_images(None)

                if self.train_config.do_guidance_loss and isinstance(self.train_config.guidance_loss_target, list):
                    batch_size = noisy_latents.shape[0]
                    # sample before the prior prediction so the prior, main, uncond, and
                    # preservation passes all run at the same guidance values
                    self._guidance_loss_target_batch = [
                        random.uniform(
                            self.train_config.guidance_loss_target[0],
                            self.train_config.guidance_loss_target[1]
                        ) for _ in range(batch_size)
                    ]

                prior_pred = None

                do_inverted_masked_prior = False
                if self.train_config.inverted_mask_prior and batch.mask_tensor is not None:
                    do_inverted_masked_prior = True

                do_guidance_prior = False

                if batch.unconditional_latents is not None:
                    # for this not that, we need a prior pred to normalize
                    guidance_type: GuidanceType = batch.file_items[0].dataset_config.guidance_type
                    if guidance_type == 'tnt':
                        do_guidance_prior = True

                dopsd_teacher_now = dopsd_teacher_wanted(
                    getattr(self.sd, "dopsd_settings", None),
                    completed_update_id=self._completed_update_clock(),
                    batch=batch,
                )
                saved_control_tensor_list = None
                settings = getattr(self.sd, "dopsd_settings", None)
                prior_requested = self.do_prior_prediction
                if getattr(self, "isolation_config", None) is not None:
                    prior_requested = self._prior_without_preservation or do_dop or self.train_config.blank_prompt_preservation
                    if do_dop and (do_guidance_prior or do_inverted_masked_prior or do_reg_prior):
                        raise ValueError("identity_isolation preservation conflicts with an unrelated reference-caption objective")
                # Background kept: one token plan for the whole step. Prior,
                # primary and preservation passes all run the same kept tokens,
                # so every comparison between them is like for like.
                self._token_keep = self._plan_background_keep(batch, noisy_latents)
                batch.token_keep = self._token_keep
                if ((
                        has_adapter_img and self.assistant_adapter and match_adapter_assist) or prior_requested or do_guidance_prior or do_reg_prior or do_inverted_masked_prior or self.train_config.correct_pred_norm or dopsd_teacher_now):
                    with self.timer('prior predict'):
                        prior_embeds_to_use = conditional_embeds
                        # use diff_output_preservation embeds if doing dfe
                        if do_dop:
                            prior_embeds_to_use = self.diff_output_preservation_embeds.expand_to_batch(noisy_latents.shape[0])
                        
                        if self.train_config.blank_prompt_preservation:
                            blank_embeds = self.cached_blank_embeds.clone().detach().to(
                                self.device_torch, dtype=dtype
                            )
                            prior_embeds_to_use = concat_prompt_embeds(
                                [blank_embeds] * noisy_latents.shape[0]
                            )
                        
                        batch.dopsd_anchor = False
                        if dopsd_teacher_now and settings is not None and settings.teacher_gated:
                            # outside the teacher band the teacher drops the
                            # reference and runs on the student's own text: a
                            # base-preservation anchor (musubi-tuner)
                            batch.dopsd_anchor = not teacher_step_conditioned(
                                settings, float(self._base_sigma(timesteps)[0].item())
                            )
                        if dopsd_teacher_now and batch.dopsd_anchor:
                            prior_embeds_to_use = conditional_embeds
                            batch.dopsd_teacher_pass = False
                        elif dopsd_teacher_now:
                            if settings is not None and settings.other_ref:
                                embeds_list = []
                                ref_tensors = []
                                for item in batch.file_items:
                                    embeds, ref_t, _slot = load_chosen_other_photo(
                                        item,
                                        epoch=self.epoch_num,
                                        seed=settings.pair_seed,
                                    )
                                    embeds_list.append(embeds)
                                    ref = ref_t
                                    if ref.ndim == 4 and ref.shape[0] == 1:
                                        ref = ref[0]
                                    ref_tensors.append(ref.to(self.device_torch, dtype=dtype))
                                padding_side = batch.file_items[0].te_padding_side
                                batch.dopsd_prompt_embeds = concat_prompt_embeds(
                                    embeds_list, padding_side=padding_side
                                )
                                saved_control_tensor_list = batch.control_tensor_list
                                batch.control_tensor_list = [[t] for t in ref_tensors]
                            if batch.dopsd_prompt_embeds is None:
                                raise ValueError(
                                    "D-OPSD requires cached text embeddings; enable "
                                    "train.cache_text_embeddings"
                                )
                            prior_embeds_to_use = batch.dopsd_prompt_embeds.clone().detach().to(
                                self.device_torch, dtype=dtype
                            )
                            # Self-ref uses the target pixels; other-photo uses control_tensor_list.
                            batch.dopsd_teacher_pass = not (
                                settings is not None and settings.other_ref
                            )

                        prior_pred = self.get_prior_prediction(
                            noisy_latents=noisy_latents,
                            conditional_embeds=prior_embeds_to_use,
                            match_adapter_assist=match_adapter_assist,
                            network_weight_list=network_weight_list,
                            timesteps=timesteps,
                            pred_kwargs=pred_kwargs,
                            noise=noise,
                            batch=batch,
                            unconditional_embeds=unconditional_embeds,
                            conditioned_prompts=conditioned_prompts
                        )
                        if dopsd_teacher_now:
                            batch.dopsd_teacher_pass = False
                            if settings is not None and settings.other_ref and not batch.dopsd_anchor:
                                batch.control_tensor_list = saved_control_tensor_list
                        if prior_pred is not None:
                            # a DTO prior pred keeps its audio extras through detach
                            prior_pred = prior_pred.detach()

                # do the custom adapter after the prior prediction
                if self.adapter and isinstance(self.adapter, CustomAdapter) and (has_clip_image or self.adapter_config.type in ['llm_adapter', 'text_encoder']):
                    quad_count = random.randint(1, 4)
                    self.adapter.train()
                    conditional_embeds = self.adapter.condition_encoded_embeds(
                        tensors_0_1=clip_images,
                        prompt_embeds=conditional_embeds,
                        is_training=True,
                        has_been_preprocessed=True,
                        quad_count=quad_count
                    )
                    if self.train_config.do_cfg and unconditional_embeds is not None:
                        unconditional_embeds = self.adapter.condition_encoded_embeds(
                            tensors_0_1=clip_images,
                            prompt_embeds=unconditional_embeds,
                            is_training=True,
                            has_been_preprocessed=True,
                            is_unconditional=True,
                            quad_count=quad_count
                        )

                if self.adapter and isinstance(self.adapter, CustomAdapter) and batch.extra_values is not None:
                    self.adapter.add_extra_values(batch.extra_values.detach())

                    if self.train_config.do_cfg:
                        self.adapter.add_extra_values(torch.zeros_like(batch.extra_values.detach()),
                                                      is_unconditional=True)

                if has_adapter_img:
                    if (self.adapter and isinstance(self.adapter, ControlNetModel)) or (
                            self.assistant_adapter and isinstance(self.assistant_adapter, ControlNetModel)):
                        if self.train_config.do_cfg:
                            raise ValueError("ControlNetModel is not supported with CFG")
                        with torch.set_grad_enabled(self.adapter is not None):
                            adapter: ControlNetModel = self.assistant_adapter if self.assistant_adapter is not None else self.adapter
                            adapter_multiplier = get_adapter_multiplier()
                            with self.timer('encode_adapter'):
                                # add_text_embeds is pooled_prompt_embeds for sdxl
                                added_cond_kwargs = {}
                                if self.sd.is_xl:
                                    added_cond_kwargs["text_embeds"] = conditional_embeds.pooled_embeds
                                    added_cond_kwargs['time_ids'] = self.sd.get_time_ids_from_latents(noisy_latents)
                                down_block_res_samples, mid_block_res_sample = adapter(
                                    noisy_latents,
                                    timesteps,
                                    encoder_hidden_states=conditional_embeds.text_embeds,
                                    controlnet_cond=adapter_images,
                                    conditioning_scale=1.0,
                                    guess_mode=False,
                                    added_cond_kwargs=added_cond_kwargs,
                                    return_dict=False,
                                )
                                pred_kwargs['down_block_additional_residuals'] = down_block_res_samples
                                pred_kwargs['mid_block_additional_residual'] = mid_block_res_sample
                
                self.before_unet_predict()
                
                if unconditional_embeds is not None:
                    unconditional_embeds = unconditional_embeds.to(self.device_torch, dtype=dtype).detach()
                with self.timer('condition_noisy_latents'):
                    # do it for the model
                    noisy_latents = self.sd.condition_noisy_latents(noisy_latents, batch)
                    if self.adapter and isinstance(self.adapter, CustomAdapter):
                        noisy_latents = self.adapter.condition_noisy_latents(noisy_latents, batch)
                
                if self.train_config.timestep_type == 'next_sample':
                    with self.timer('next_sample_step'):
                        with torch.no_grad():
                            
                            stepped_timestep_indicies = [self.sd.noise_scheduler.index_for_timestep(t) + 1 for t in timesteps]
                            stepped_timesteps = [self.sd.noise_scheduler.timesteps[x] for x in stepped_timestep_indicies]
                            stepped_timesteps = torch.stack(stepped_timesteps, dim=0)
                            
                            # do a sample at the current timestep and step it, then determine new noise
                            next_sample_pred = self.predict_noise(
                                noisy_latents=noisy_latents.to(self.device_torch, dtype=dtype),
                                timesteps=timesteps,
                                conditional_embeds=conditional_embeds.to(self.device_torch, dtype=dtype),
                                unconditional_embeds=unconditional_embeds,
                                batch=batch,
                                **pred_kwargs
                            )
                            stepped_latents = self.sd.step_scheduler(
                                next_sample_pred,
                                noisy_latents,
                                timesteps,
                                self.sd.noise_scheduler
                            )
                            # stepped latents is our new noisy latents. Now we need to determine noise in the current sample
                            noisy_latents = stepped_latents
                            original_samples = batch.latents.to(self.device_torch, dtype=dtype)
                            # todo calc next timestep, for now this may work as it
                            t_01 = (stepped_timesteps / 1000).to(original_samples.device)
                            if len(stepped_latents.shape) == 4:
                                t_01 = t_01.view(-1, 1, 1, 1)
                            elif len(stepped_latents.shape) == 5:
                                t_01 = t_01.view(-1, 1, 1, 1, 1)
                            else:
                                raise ValueError("Unknown stepped latents shape", stepped_latents.shape)
                            next_sample_noise = (stepped_latents - (1.0 - t_01) * original_samples) / t_01
                            noise = next_sample_noise
                            timesteps = stepped_timesteps
                # do a prior pred if we have an unconditional image, we will swap out the giadance later
                if batch.unconditional_latents is not None or self.do_guided_loss:
                    # do guided loss
                    loss = self.get_guided_loss(
                        noisy_latents=noisy_latents,
                        conditional_embeds=conditional_embeds,
                        match_adapter_assist=match_adapter_assist,
                        network_weight_list=network_weight_list,
                        timesteps=timesteps,
                        pred_kwargs=pred_kwargs,
                        batch=batch,
                        noise=noise,
                        unconditional_embeds=unconditional_embeds,
                        mask_multiplier=mask_multiplier,
                        prior_pred=prior_pred,
                    )
                    
                elif self.train_config.loss_type == 'mean_flow':
                    loss = self.get_mean_flow_loss(
                        noisy_latents=noisy_latents,
                        conditional_embeds=conditional_embeds,
                        match_adapter_assist=match_adapter_assist,
                        network_weight_list=network_weight_list,
                        timesteps=timesteps,
                        pred_kwargs=pred_kwargs,
                        batch=batch,
                        noise=noise,
                        unconditional_embeds=unconditional_embeds,
                        prior_pred=prior_pred,
                    )
                else:
                    with self.timer('predict_unet'):
                        noise_pred = self.predict_noise(
                            noisy_latents=noisy_latents.to(self.device_torch, dtype=dtype),
                            timesteps=timesteps,
                            conditional_embeds=conditional_embeds.to(self.device_torch, dtype=dtype),
                            unconditional_embeds=unconditional_embeds,
                            batch=batch,
                            is_primary_pred=True,
                            **pred_kwargs
                        )
                    self._log_background_keep(self._token_keep)
                    self.after_unet_predict()
                    self._mem_diag('after_forward')

                    with self.timer('calculate_loss'):
                        noise = noise.to(self.device_torch, dtype=dtype).detach()
                        prior_to_calculate_loss = prior_pred
                        # if we are doing diff_output_preservation and not noing inverted masked prior
                        # then we need to send none here so it will not target the prior
                        doing_preservation = do_dop or self.train_config.blank_prompt_preservation
                        if doing_preservation and not do_inverted_masked_prior:
                            prior_to_calculate_loss = None
                        
                        loss = self.calculate_loss(
                            noise_pred=noise_pred,
                            noise=noise,
                            noisy_latents=noisy_latents,
                            timesteps=timesteps,
                            batch=batch,
                            mask_multiplier=mask_multiplier,
                            prior_pred=prior_to_calculate_loss,
                            report_prompts=conditioned_prompts,
                        )
                    self._mem_diag('after_loss')

                    if do_dop or self.train_config.blank_prompt_preservation:
                        with torch.no_grad():
                            if do_dop:
                                preservation_embeds = self.diff_output_preservation_embeds.expand_to_batch(noisy_latents.shape[0])
                            elif self.train_config.blank_prompt_preservation:
                                blank_embeds = self.cached_blank_embeds.clone().detach().to(
                                    self.device_torch, dtype=dtype
                                )
                                preservation_embeds = concat_prompt_embeds(
                                    [blank_embeds] * noisy_latents.shape[0]
                                )
                        multiplier = self.train_config.diff_output_preservation_multiplier if do_dop else self.train_config.blank_prompt_preservation_multiplier
                        preservation_pred, preservation_loss = self._preservation_prediction_loss(
                            noisy_latents=noisy_latents.to(self.device_torch, dtype=dtype),
                            timesteps=timesteps,
                            preservation_embeds=preservation_embeds.to(self.device_torch, dtype=dtype),
                            unconditional_embeds=unconditional_embeds,
                            batch=batch,
                            pred_kwargs=pred_kwargs,
                            prior_pred=prior_pred,
                            multiplier=multiplier,
                        )
                        self.additional_logs['loss/normal'] = loss.item()

                        # preserve the audio stream of joint audio models too.
                        # Both passes ran on the same noisy audio, so this holds
                        # the audio branch to its base model output.
                        audio_pres = preservation_pred.get('audio') if isinstance(preservation_pred, DTO) else None
                        audio_prior = prior_pred.get('audio') if isinstance(prior_pred, DTO) else None
                        if audio_pres is not None and audio_prior is not None:
                            audio_preservation_loss = torch.nn.functional.mse_loss(
                                audio_pres.float(),
                                audio_prior.float(),
                            ) * multiplier * self.train_config.audio_loss_multiplier
                            self.additional_logs['loss/preservation_audio'] = audio_preservation_loss.item()
                            preservation_loss = preservation_loss + audio_preservation_loss

                        loss = loss + preservation_loss
                        self._last_objective_eligible = True

                if not torch.isfinite(loss).all():
                    raise FloatingPointError(
                        "nonfinite diffusion objective; inspect prediction, target, "
                        "mask, and auxiliary terms"
                    )
                if not getattr(self, "_last_objective_eligible", True):
                    # Empty windows are not a disconnected numeric-zero loss:
                    # leave gradients untouched and let the lifecycle skip the
                    # optimizer/scheduler/EMA update.
                    return loss.detach()

                with self.timer('backward'):
                    # IMPORTANT if gradient checkpointing do not leave with network when doing backward
                    # it will destroy the gradients. This is because the network is a context manager
                    # and will change the multipliers back to 0.0 when exiting. They will be
                    # 0.0 for the backward pass and the gradients will be 0.0
                    # I spent weeks on fighting this. DON'T DO IT
                    # with fsdp_overlap_step_with_backward():
                    # if self.is_bfloat:
                    # loss.backward()
                    # else:

                    # Gradient-cosine diagnostic (display-only, perceptual-fork
                    # parity). BOTH gradient sides are captured via
                    # autograd.grad BEFORE the real backward:
                    #   g_depth = d(depth_applied)/dw
                    #   g_diff  = d(backward loss - depth_applied)/dw
                    # g_diff is differentiated directly, never recovered as
                    # g_full - g_depth: each autograd.grad traversal carries
                    # its own backend rounding noise (amplified ~40% at the
                    # early blocks of a deep bf16 DiT under some compiled
                    # backends), so the subtraction of two near-equal vectors
                    # turned a pure-depth step's exact-zero diffusion side
                    # into pure noise (DOP_5: norm 40% of depth, cos -0.2).
                    # Differentiated directly, the depth path's +1/-1 cancel
                    # inside autograd and a pure-depth step yields exact 0.
                    # Reading p.grad after the backward is not safe here:
                    # optimizer post-accumulate hooks (stochastic _accum_grad
                    # accumulation on non-fp32 params, automagic2's fused
                    # per-param step) move or clear p.grad, and offloaded
                    # params stage grads as async D2H copies into pinned
                    # tensors. autograd.grad bypasses all of that;
                    # sync_grad_transfers() joins any staged tensors it
                    # returns (no-op when offloading is inactive). Both sides
                    # are unscaled (autograd.grad skips the AMP grad scaler),
                    # so the cosine is exact under fp16 too and the norm ratio
                    # is preserved. Cost: two extra passes through the
                    # retained graph per firing step.
                    _dc_grads_snapshot = None
                    _diff_grads_snapshot = None
                    _trainable_params_snapshot = None
                    if self._grad_cosine_should_fire():
                        try:
                            _trainable_params_snapshot = [
                                p for p in self._iter_trainable_params()
                                if p.requires_grad
                            ]
                            if _trainable_params_snapshot:
                                # differentiate the exact expression the
                                # backward below consumes, so g_diff + g_dc
                                # is the optimizer's gradient (modulo the
                                # grad scaler, which cancels in the cosine)
                                _backward_loss = (
                                    loss * accum_scale if accum_scale != 1.0 else loss
                                )
                                _dc_scaled = self._dc_applied_for_grad * accum_scale
                                # Pure depth step under alternation: the real
                                # diffusion side is identically zero, so use
                                # the unmasked same-sample diffusion loss as a
                                # counterfactual ("would they agree if summed
                                # here?"). Display-only; the backward below
                                # still consumes the masked loss.
                                _diff_cf = self._diff_counterfactual_for_grad
                                if _diff_cf is not None:
                                    self._note_grad_cosine_counterfactual()
                                _diff_target = (
                                    _diff_cf * accum_scale if _diff_cf is not None
                                    else _backward_loss - _dc_scaled
                                )
                                _diff_grads_snapshot = torch.autograd.grad(
                                    _diff_target,
                                    _trainable_params_snapshot,
                                    retain_graph=True,
                                    allow_unused=True,
                                )
                                _dc_grads_snapshot = torch.autograd.grad(
                                    _dc_scaled,
                                    _trainable_params_snapshot,
                                    retain_graph=True,
                                    allow_unused=True,
                                )
                                # Join async D2H grad staging (offloaded params)
                                # BEFORE reading either result.
                                sync_grad_transfers()
                                if self._record_grad_cosine(
                                    _diff_grads_snapshot, _dc_grads_snapshot,
                                ):
                                    self._log_grad_cosine()
                                else:
                                    self._note_grad_cosine_degenerate()
                                self._grad_cos_fail_streak = 0
                        except Exception as _gc_err:  # noqa: BLE001
                            self._grad_cos_fail_streak += 1
                            if self._grad_cos_fail_streak >= 3:
                                self._grad_cos_disabled_by_failures = True
                                print_acc(
                                    f"  gradient cosine: disabled for this run after "
                                    f"{self._grad_cos_fail_streak} capture failures "
                                    f"(last: {_gc_err})"
                                )
                            else:
                                print_acc(
                                    f"  gradient cosine: autograd.grad capture failed: {_gc_err}"
                                )
                            _dc_grads_snapshot = None
                            _diff_grads_snapshot = None
                            _trainable_params_snapshot = None

                    runtime = getattr(self, 'optimizer_runtime', None)
                    opened_fused_window = self._open_optimizer_runtime_window(
                        phase="backward", batch=batch
                    )
                    try:
                        self.accelerator.backward(loss * accum_scale if accum_scale != 1.0 else loss)
                    finally:
                        if opened_fused_window and runtime is not None:
                            runtime.end_window(self.optimizer)

                    self._mem_diag('after_backward')

        return loss.detach()
        # flush()

    def _iter_trainable_params(self):
        """Yield the flat list of trainable parameter tensors.

        ``self.params`` is either a flat list of tensors or a list of
        param-group dicts (each with a ``'params'`` list). Yields only
        tensors so callers can call ``.grad`` / ``autograd.grad`` directly.
        """
        params = getattr(self, 'params', None)
        if not params:
            return
        for entry in params:
            if isinstance(entry, dict):
                for p in entry.get('params', []):
                    yield p
            else:
                yield entry

    def _grad_cosine_should_fire(self) -> bool:
        """Firing gate for the gradient-cosine diagnostic.

        Eligible only on microbatches where the depth loss contributed a real
        graph AND the returned loss was not max_loss-clamped (a saturated
        scalar clamp zeroes the optimizer gradient while the depth tensor
        still differentiates, which would fabricate a cosine of -1).

        Cadence counts DEPTH-CONTRIBUTING microbatches, not raw step parity:
        under diffusion_depth alternation depth only lands on odd steps, so
        an even `every` on raw step parity would never fire at all (the same
        even-cadence collision the depth-preview cadence fix removed).
        Side effect: each eligible call advances `_grad_cos_depth_count`.
        """
        _grad_cos_every = int(getattr(
            self.train_config, 'gradient_cosine_log_every', 0,
        ) or 0)
        if _grad_cos_every <= 0:
            return False
        if getattr(self, '_grad_cos_disabled_by_failures', False):
            return False
        if self._dc_applied_for_grad is None or self._last_loss_clamped:
            return False
        self._grad_cos_depth_count += 1
        return self._grad_cos_depth_count % _grad_cos_every == 0

    def _record_grad_cosine(self, diff_grads, dc_grads) -> bool:
        """Compute per-loss gradient norms + cosine and stash on `_last_*`.

        Both arguments are per-microbatch autograd.grad results over the same
        param list: ``diff_grads`` differentiates (backward loss - depth
        term), i.e. "diffusion" meaning everything-except-depth -- or, on a
        pure depth step under loss_split alternation, the unmasked
        same-sample diffusion loss (counterfactual: what diffusion would
        have pushed had it been summed on this sample) -- and
        ``dc_grads`` the depth-applied term alone. A ``None`` entry is a
        param that side never touched (zero contribution). Because neither
        side reads ``p.grad``, this is immune to optimizer post-accumulate
        hooks (stochastic ``_accum_grad`` accumulation, automagic2's fused
        per-param step) that move or clear grads by the time a post-backward
        read would run. Display-only; never touches ``p.grad``.

        Returns False when the diffusion side is exactly zero (no diffusion
        gradient and no counterfactual stash): there is no second gradient to
        compare, so the caller logs nothing.
        """
        norm_dc_sq = 0.0
        norm_diff_sq = 0.0
        dot = 0.0
        for g_diff, g_dc in zip(diff_grads, dc_grads):
            g_diff_f = g_diff.detach().float() if g_diff is not None else None
            g_dc_f = g_dc.detach().float() if g_dc is not None else None
            if g_diff_f is not None:
                norm_diff_sq += float((g_diff_f * g_diff_f).sum())
            if g_dc_f is not None:
                norm_dc_sq += float((g_dc_f * g_dc_f).sum())
            if g_diff_f is not None and g_dc_f is not None:
                dot += float((g_diff_f * g_dc_f).sum())

        norm_dc = norm_dc_sq ** 0.5
        norm_diff = norm_diff_sq ** 0.5
        denom = norm_dc * norm_diff
        cos = (dot / denom) if denom > 1e-12 else 0.0
        self._last_grad_norm_diffusion = norm_diff
        self._last_grad_norm_depth = norm_dc
        self._last_grad_cos_diff_depth = cos
        return norm_diff_sq > 0.0

    def _note_grad_cosine_degenerate(self) -> None:
        """One-time notice for a firing microbatch with no diffusion gradient."""
        if getattr(self, '_grad_cos_degenerate_noted', False):
            return
        self._grad_cos_degenerate_noted = True
        print_acc(
            "  gradient cosine: firing microbatch has no diffusion-side "
            "gradient, so there is nothing to compare and no grad/* row is "
            "logged for it."
        )

    def _note_grad_cosine_counterfactual(self) -> None:
        """One-time notice: alternation steps use the counterfactual diffusion side."""
        if getattr(self, '_grad_cos_cf_noted', False):
            return
        self._grad_cos_cf_noted = True
        print_acc(
            "  gradient cosine: loss_split alternation -- on depth steps the "
            "diffusion side is the same sample's unmasked diffusion loss "
            "(display-only counterfactual; training still uses the masked "
            "loss). grad/cos/diff_depth = would depth and diffusion agree on "
            "this sample if they were summed."
        )

    def _log_grad_cosine(self) -> None:
        """Aggregate firing microbatches within one optimizer step, then log.

        ``logger.log`` commits per-key last-write-wins inside a step, and
        ``step_num`` is constant across a gradient-accumulation window, so a
        naive per-microbatch log keeps only the LAST microbatch's values.
        Instead every firing microbatch logs the running cross-microbatch
        MEAN; the step's final write is the complete aggregate (matches the
        perceptual fork's metric-buffer display semantics).
        """
        acc = self._grad_cos_acc
        if acc is None or acc['step'] != self.step_num:
            acc = {'step': self.step_num, 'n': 0, 'cos': 0.0, 'ndc': 0.0, 'ndiff': 0.0}
            self._grad_cos_acc = acc
        acc['n'] += 1
        acc['cos'] += self._last_grad_cos_diff_depth
        acc['ndc'] += self._last_grad_norm_depth
        acc['ndiff'] += self._last_grad_norm_diffusion
        n = acc['n']
        # Canonical perceptual-fork telemetry names, logged directly so each
        # value is committed at the step that computed it (same convention as
        # depth/*; bypasses the log-time loss/ prefix).
        logger = getattr(self, 'logger', None)
        if logger is not None:
            logger.log({
                'grad/norm/diffusion': acc['ndiff'] / n,
                'grad/norm/depth': acc['ndc'] / n,
                'grad/cos/diff_depth': acc['cos'] / n,
            })

    def _iter_lora_params_with_grad(self):
        """Yield tagged LoRA parameters whose gradients are populated."""
        groups = self.params
        if not groups:
            return
        if isinstance(groups[0], dict):
            iterable = (p for group in groups for p in group.get('params', []))
        else:
            iterable = iter(groups)
        for parameter in iterable:
            if not getattr(parameter, '_is_lora', False):
                continue
            if parameter.grad is None:
                continue
            yield parameter

    def _inject_gradient_noise(self) -> None:
        """Inject configured Gaussian noise into tagged LoRA gradients."""
        config = self.train_config.gradient_noise
        if not config.enabled:
            return

        step = max(0, int(getattr(self, 'step_num', 0)))
        should_log = config.log_every > 0 and step % config.log_every == 0
        gradient_sq = 0.0
        noise_sq = 0.0

        for parameter in self._iter_lora_params_with_grad():
            gradient = parameter.grad
            if config.mode == 'absolute':
                sigma = float(config.sigma)
            elif config.mode == 'relative':
                rms = float(gradient.detach().pow(2).mean().sqrt())
                sigma = float(config.sigma) * rms
            else:
                sigma = float(config.eta) / max(1.0, (1.0 + step) ** float(config.gamma))

            if sigma <= 0:
                continue
            noise = torch.randn_like(gradient) * sigma
            if should_log:
                gradient_sq += float(gradient.detach().pow(2).sum())
                noise_sq += float(noise.pow(2).sum())
            gradient.add_(noise)

        if should_log:
            gradient_norm = gradient_sq ** 0.5
            noise_norm = noise_sq ** 0.5
            self._last_grad_noise_norm = noise_norm
            self._last_grad_noise_snr = gradient_norm / noise_norm if noise_norm > 1e-12 else 0.0

    def _drain_w8a8_backward_diagnostics(self) -> None:
        """Surface non-finite gradient rows the W8A8 backward quantizer
        sanitizes; one device sync per W8A8_DIAG_DRAIN_EVERY steps."""
        if self.step_num % 25 != 0:
            return
        from toolkit.util.convrot_quant import drain_w8a8_nonfinite

        count = drain_w8a8_nonfinite()
        if count > 0 and not getattr(self, "_w8a8_nonfinite_warned", False):
            self._w8a8_nonfinite_warned = True
            print_acc(
                f"W8A8 backward: {count} non-finite gradient row(s) sanitized since "
                "the last check; inspect loss/LR stability"
            )
        elif count > 0:
            print_acc(
                f"W8A8 backward: {count} more non-finite gradient row(s) sanitized"
            )

    def _record_fisher_trace(self) -> None:
        """Record the diagonal Fisher trace when optimizer state provides it."""
        if self.optimizer is None:
            return
        # sum on-device, sync once: a float() per parameter forces one device
        # sync per LoRA layer per step and stalls the pipeline
        total_t = None
        for group in self.optimizer.param_groups:
            for parameter in group.get('params', []):
                if not getattr(parameter, '_is_lora', False):
                    continue
                state = self.optimizer.state.get(parameter)
                if state is None or state.get('exp_avg_sq') is None:
                    continue
                _sum = state['exp_avg_sq'].sum(dtype=torch.float32)
                total_t = _sum if total_t is None else total_t + _sum
        if total_t is not None:
            self._last_fisher_trace = float(total_t)

    def _inject_weight_noise(self) -> None:
        """Inject configured Gaussian noise into tagged LoRA parameter values."""
        config = self.train_config.weight_noise
        if not config.enabled:
            return

        groups = self.params
        if not groups:
            return
        if isinstance(groups[0], dict):
            iterable = (p for group in groups for p in group.get('params', []))
        else:
            iterable = iter(groups)

        step = max(0, int(getattr(self, 'step_num', 0)))
        should_log = config.log_every > 0 and step % config.log_every == 0
        noise_sq = 0.0
        weight_sq = 0.0
        active_ids = getattr(self, "_post_step_active_ids", None)
        for parameter in iterable:
            if not getattr(parameter, '_is_lora', False):
                continue
            if active_ids is not None and id(parameter) not in active_ids:
                continue

            weight = parameter.data
            if should_log:
                weight_sq += float(weight.detach().pow(2).sum())
            if config.mode == 'absolute':
                sigma = float(config.sigma)
            else:
                rms = float(weight.detach().pow(2).mean().sqrt())
                sigma = float(config.sigma) * rms
            if sigma <= 0:
                continue
            pre_noise_norm = float(weight.norm()) if config.bound_norm else 0.0
            noise = torch.randn_like(weight) * sigma
            if should_log:
                noise_sq += float(noise.pow(2).sum())
            weight.add_(noise)
            if config.bound_norm and pre_noise_norm > 0.0:
                post_noise_norm = float(weight.norm())
                if post_noise_norm > 0.0:
                    weight.mul_(pre_noise_norm / post_noise_norm)

        if should_log:
            self._last_weight_noise_norm = noise_sq ** 0.5
            self._last_weight_norm = weight_sq ** 0.5

    def _drain_loss_metrics(self) -> dict:
        metrics = {}
        for metric_name in (
            '_last_grad_noise_norm',
            '_last_grad_noise_snr',
            '_last_weight_noise_norm',
            '_last_weight_norm',
            '_last_fisher_trace',
            '_last_normal_loss',
            '_last_normal_loss_applied',
            '_last_normal_cos',
            '_last_body_proportion_loss',
            '_last_body_proportion_loss_applied',
            '_last_identity_loss',
            '_last_identity_loss_applied',
            '_last_id_sim',
            '_last_id_clean_target',
            '_last_id_clean_delta',
            '_last_body_shape_loss',
            '_last_body_shape_loss_applied',
            '_last_body_shape_cos',
            '_last_body_shape_gated_pct',
            '_last_vae_anchor_loss',
            '_last_vae_anchor_loss_applied',
            '_last_lr_scheduled',
            '_last_lr_window_scale',
            '_last_lr_effective',
            '_last_lr_member_count',
            '_last_dopsd_teacher_err',
            '_last_dopsd_photo_err',
        ):
            metric_value = getattr(self, metric_name, None)
            if metric_value is not None:
                metrics[metric_name.removeprefix('_last_')] = metric_value
                setattr(self, metric_name, None)
        return metrics

    def hook_train_loop_oom(self):
        self._drain_loss_metrics()
        metric_buffer = getattr(self, '_metric_buffer', None)
        if metric_buffer is not None:
            metric_buffer.reset()
        self._id_sim_bins = {}
        self._depth_loss_bins = {}
        self._bsh_sim_bins = {}
        self._diffusion_loss_bins = {}
        self._grad_cos_acc = None
        self._last_grad_norm_diffusion = None
        self._last_grad_norm_depth = None
        self._last_grad_cos_diff_depth = None

    def _prepare_isolation_window(self, batches, *, window_start):
        config = getattr(self, "isolation_config", None)
        if config is None:
            return
        previous = None if window_start else getattr(self, "_isolation_window_category", None)
        self._isolation_window_category = isolation_batch_category(config, batches, previous)
        if not window_start:
            return
        self._isolation_dop_selected = dop_selected(
            config, self.completed_update_id, self.train_config.diff_output_preservation
        )
        self._isolation_dop_pass_count = 0
        self._isolation_preservation_samples = 0
        self._isolation_preservation_raw = 0.0
        self._isolation_preservation_weighted = 0.0
        for key in ("loss/normal", "loss/preservation", "isolation/preservation_raw", "isolation/preservation_weighted"):
            self.additional_logs.pop(key, None)
        self.additional_logs.update({
            "isolation/dop_selected": float(self._isolation_dop_selected),
            "isolation/dop_interval": config.dop_interval if config.dop_enabled else 1,
            "isolation/update_id": int(self.completed_update_id),
            "isolation/preservation_pass_count": 0,
            "isolation/category_composite": float(self._isolation_window_category == "composite"),
            "isolation/category_mixed": float(self._isolation_window_category == "mixed"),
        })

    def hook_train_loop(self, batch: Union[DataLoaderBatchDTO, List[DataLoaderBatchDTO]]):
        if isinstance(batch, list):
            batch_list = [item for item in batch if item is not None]
        else:
            batch_list = [batch] if batch is not None else []
        flush_only = not batch_list and bool(
            getattr(self, "_optimizer_window_active", False)
        )
        if not batch_list and not flush_only:
            self._last_optimizer_update_success = False
            self._last_optimizer_update_skipped = False
            return OrderedDict({'loss': 0.0})

        repeated_accumulation = int(
            getattr(self.train_config, "gradient_accumulation_steps", 1) or 1
        ) != 1
        window_start = (
            not bool(getattr(self, "_optimizer_window_active", False))
            and not flush_only
        )
        if getattr(self, "isolation_config", None) is not None:
            self._prepare_isolation_window(batch_list, window_start=window_start)
        if window_start:
            self.optimizer.zero_grad()
            # Accelerated optimizers may retain authoritative gradients in
            # private low-precision buffers; start each window cleanly.
            clear_optimizer_gradients(self.optimizer)
            self._optimizer_window_active = True
            self._window_sample_total = 0
            self._window_has_objective = False
        total_loss = torch.zeros((), device=self.device_torch)
        counts = []
        if not flush_only:
            for item in batch_list:
                file_items = getattr(item, "file_items", None)
                count = len(file_items) if file_items is not None else 0
                if count <= 0 and getattr(item, "latents", None) is not None:
                    count = int(item.latents.shape[0])
                if count <= 0:
                    raise ValueError("training batch has no samples")
                counts.append(count)
        coefficients = (
            tuple(float(count) for count in counts)
            if repeated_accumulation
            else window_sample_coefficients(counts)
        )
        if counts:
            self._window_sample_total += sum(counts)
        window_has_objective = bool(getattr(self, "_window_has_objective", False))
        batch_iter = zip(batch_list, coefficients) if not flush_only else ()
        for batch_item, accum_scale in batch_iter:
            router = getattr(self, "modality_router", None)
            runtime = getattr(self, "optimizer_runtime", None)
            if router is not None and (runtime is None or runtime.update_phase == "step"):
                router.observe_batch(batch_item)
            if self.sd.is_multistage:
                # handle multistage switching
                if (
                    self.steps_this_boundary >= self.train_config.switch_boundary_every
                    or self.current_boundary_index not in self.sd.trainable_multistage_boundaries
                ):
                    while True:
                        self.steps_this_boundary = 0
                        self.current_boundary_index += 1
                        if self.current_boundary_index >= len(self.sd.multistage_boundaries):
                            self.current_boundary_index = 0
                        if self.current_boundary_index in self.sd.trainable_multistage_boundaries:
                            break
            loss = self.train_single_accumulation(
                batch_item, accum_scale=accum_scale
            )
            window_has_objective = (
                window_has_objective
                or bool(getattr(self, "_last_objective_eligible", True))
            )
            self.steps_this_boundary += 1
            if total_loss is None:
                total_loss = loss
            else:
                total_loss += loss
            if len(batch_list) > 1 and self.model_config.low_vram:
                torch.cuda.empty_cache()
        self._window_has_objective = window_has_objective

        self._last_optimizer_update_success = False
        self._last_optimizer_update_skipped = False
        if not self.is_grad_accumulation_step and window_has_objective:
            # grads of memory-managed (offloaded) params are async D2H copies
            # into pinned tensors; join them before reading .grad.
            sync_grad_transfers()
            runtime = getattr(self, 'optimizer_runtime', None)
            opened_step_window = False
            try:
                opened_step_window = self._open_optimizer_runtime_window(phase="step")
                # Materialize private low-precision buffers before the single
                # AMP unscale and before any group norm is measured.
                materialize_private_gradients(self.optimizer)
                if repeated_accumulation:
                    total_samples = max(int(self._window_sample_total), 1)
                    for group in self.optimizer.param_groups:
                        for parameter in group.get("params", ()):
                            if parameter.grad is not None:
                                parameter.grad.div_(total_samples)
                # max_grad_norm <= 0 disables clipping; clip_grad_norm_ with a
                # zero max_norm would scale every gradient to zero instead.
                clip_enabled = float(self.train_config.max_grad_norm or 0.0) > 0.0
                if self.train_config.optimizer != 'adafactor' and clip_enabled:
                    if isinstance(self.params[0], dict):
                        # Accelerate's clip helper unscales internally. Use
                        # one explicit unscale with the native torch clip for
                        # each parameter group so group norm policy remains
                        # unchanged without unscaling once per group.
                        if hasattr(self.accelerator, "unscale_gradients"):
                            self.accelerator.unscale_gradients(self.optimizer)
                        for group in self.params:
                            torch.nn.utils.clip_grad_norm_(
                                group['params'], self.train_config.max_grad_norm
                            )
                    else:
                        self.accelerator.clip_grad_norm_(
                            self.params, self.train_config.max_grad_norm
                        )
                elif hasattr(self.accelerator, "unscale_gradients"):
                    self.accelerator.unscale_gradients(self.optimizer)
                self._inject_gradient_noise()
                prepare_optimizer_step(self.optimizer)
                with self.timer('optimizer_step'):
                    self.optimizer.step()
                skipped = optimizer_step_was_skipped(self.optimizer)
                self._last_optimizer_update_skipped = skipped
                if skipped:
                    clear_optimizer_gradients(self.optimizer)
                else:
                    self._last_optimizer_update_success = True
                    self.completed_update_id += 1
                    if self.adapter and isinstance(self.adapter, CustomAdapter):
                        self.adapter.post_weight_update()
                    if self.ema is not None:
                        with self.timer('ema_update'):
                            self.ema.update()
                    self._record_fisher_trace()
                    self._drain_w8a8_backward_diagnostics()
                    self._inject_weight_noise()
            finally:
                if opened_step_window and runtime is not None:
                    runtime.end_window(self.optimizer)
                if not self._last_optimizer_update_success:
                    clear_optimizer_gradients(self.optimizer)
                self._reset_routing_window()
                self._optimizer_window_active = False
                self._window_sample_total = 0
                self._window_has_objective = False
            if (
                self._last_optimizer_update_success
                and uses_adaptive_lr_step_scale(self.train_config)
            ):
                self._record_adaptive_lr_log_metrics()
        elif not window_has_objective and not self.is_grad_accumulation_step:
            # Empty objective windows are a lifecycle skip, not a fake
            # disconnected zero loss.  Processed-input counters still advance.
            clear_optimizer_gradients(self.optimizer)
            self._reset_routing_window()
            self._optimizer_window_active = False
            self._window_sample_total = 0
            self._window_has_objective = False
        else:
            # Gradient accumulation continues in the caller's next window.
            pass

        if self._last_optimizer_update_success and self.lr_scheduler is not None:
            with self.timer('scheduler_step'):
                self.lr_scheduler.step()

        if self.embedding is not None:
            with self.timer('restore_embeddings'):
                self.embedding.restore_embeddings()
        if self.adapter is not None and isinstance(self.adapter, ClipVisionAdapter):
            with self.timer('restore_adapter'):
                self.adapter.restore_embeddings()

        loss_value = (total_loss / max(len(batch_list), 1)).detach().item()
        loss_dict = OrderedDict({
            'loss': loss_value,
            'completed_update_id': int(self.completed_update_id),
            'optimizer_update': float(self._last_optimizer_update_success),
            'optimizer_step_skipped': float(self._last_optimizer_update_skipped),
        })


        loss_dict.update(self._drain_loss_metrics())

        # Canonical telemetry flush (perceptual-fork namespace), committed at
        # this step via the direct logger (unprefixed, like depth/*).
        _mb = getattr(self, '_metric_buffer', None)
        _buf_means = _mb.flush_scalars() if _mb is not None else {}
        _t_payload = self._canonical_telemetry_payload(loss_dict, _buf_means, {
            'id_sim': self._id_sim_bins,
            'depth_loss': getattr(self, '_depth_loss_bins', None),
            'bsh_sim': getattr(self, '_bsh_sim_bins', None),
            'diffusion_loss': getattr(self, '_diffusion_loss_bins', None),
        })
        self._id_sim_bins = {}
        self._depth_loss_bins = {}
        self._bsh_sim_bins = {}
        self._diffusion_loss_bins = {}
        if _t_payload:
            _t_logger = getattr(self, 'logger', None)
            if _t_logger is not None:
                _t_logger.log(_t_payload)

        self.end_of_training_loop()

        return loss_dict
