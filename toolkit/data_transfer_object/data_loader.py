import os
from typing import TYPE_CHECKING, List, Union
import cv2
import torch

from PIL import Image
from PIL.ImageOps import exif_transpose
import av
            
from toolkit import image_utils
from toolkit.basic import get_quick_signature_string
from toolkit.dto import DTO
from toolkit.dataloader_mixins import (
    _latent_from_uint8,
    CaptionProcessingDTOMixin,
    ImageProcessingDTOMixin,
    LatentCachingFileItemDTOMixin,
    DepthCachingFileItemDTOMixin,
    NormalCachingFileItemDTOMixin,
    BodyProportionCachingFileItemDTOMixin,
    FaceIdentityCachingFileItemDTOMixin,
    BodyShapeCachingFileItemDTOMixin,
    VAEAnchorCachingFileItemDTOMixin,
    ControlFileItemDTOMixin,
    ArgBreakMixin,
    MaskFileItemDTOMixin,
    AugmentationFileItemDTOMixin,
    UnconditionalFileItemDTOMixin,
    ClipImageFileItemDTOMixin,
    InpaintControlFileItemDTOMixin,
    TextEmbeddingFileItemDTOMixin,
    AudioProcessingDTOMixin,
)
from toolkit.prompt_utils import PromptEmbeds, concat_prompt_embeds
from toolkit.h3_audio_only import uses_h3_standalone_audio

if TYPE_CHECKING:
    from toolkit.config_modules import DatasetConfig

printed_messages = []

# keep in sync with video_extensions / audio_extensions in toolkit/data_loader.py
# (importing it here would be circular)
video_extensions = ['.mp4', '.avi', '.mov', '.webm', '.mkv', '.wmv', '.m4v', '.flv']
audio_extensions = ['.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a']


def print_once(msg):
    global printed_messages
    if msg not in printed_messages:
        print(msg)
        printed_messages.append(msg)


def read_media_size(path, is_audio_model, is_video, fast_image_size):
    # opens the file. returns (w, h, video_total_frames, video_fps); audio returns (length_ms, 1, None, None)
    video_total_frames = None
    video_fps = None
    if is_audio_model:
        # get the length of the audio file in ms
        with av.open(path) as c:
            if c.duration is not None:
                w =  int(c.duration / 1_000)
            else:
                s = c.streams.audio[0]
                w = int(float(s.duration * s.time_base) * 1_000)
        h = 1
    elif is_video:
        # Open the video file
        video = cv2.VideoCapture(path)

        # Check if video opened successfully
        if not video.isOpened():
            raise Exception(f"Error: Could not open video file {path}")

        # Get width and height
        w = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = video.get(cv2.CAP_PROP_FPS)

        # Release the video capture object immediately
        video.release()
    else:
        if fast_image_size:
            # original method is significantly faster, but some images are read sideways. Not sure why. Do slow method by default.
            try:
                w, h = image_utils.get_image_size(path)
            except image_utils.UnknownImageFormat:
                print_once(
                    f"Warning: Some images in the dataset cannot be fast read. "
                    + f"This process is faster for png, jpeg"
                )
                img = exif_transpose(Image.open(path))
                w, h = img.size
        else:
            img = exif_transpose(Image.open(path))
            w, h = img.size
    return w, h, video_total_frames, video_fps


def get_item_size(path, size_database, dataset_root, is_audio_model, is_video, fast_image_size, use_cached_image_size=True):
    # dict-backed lookup for items built without a resolved size; the dataset scan uses SizeDatabase
    # returns (w, h, video_total_frames, video_fps); audio returns (length_ms, 1, None, None)
    if dataset_root is not None:
        # remove dataset root from path
        file_key = path.replace(dataset_root, "")
    else:
        file_key = os.path.basename(path)

    file_signature = get_quick_signature_string(path)
    if file_signature is None:
        raise Exception(f"Error: Could not get file signature for {path}")

    use_db_entry = False
    db_entry = None
    if file_key in size_database:
        db_entry = size_database[file_key]
        if (
            db_entry is not None
            and len(db_entry) >= 3
            and db_entry[2] == file_signature
        ):
            use_db_entry = True
    if is_audio_model:
        return read_media_size(path, is_audio_model, is_video, fast_image_size)
    if is_video:
        # video entries also carry (total_frames, fps); older 3-item entries
        # get re-read and upgraded here
        if use_db_entry and len(db_entry) >= 5:
            w, h, _, video_total_frames, video_fps = db_entry[:5]
        else:
            w, h, video_total_frames, video_fps = read_media_size(path, is_audio_model, is_video, fast_image_size)
            size_database[file_key] = (w, h, file_signature, video_total_frames, video_fps)
        return w, h, video_total_frames, video_fps
    if use_db_entry and use_cached_image_size:
        w, h, _ = db_entry[:3]
    else:
        w, h, _, _ = read_media_size(path, is_audio_model, is_video, fast_image_size)
        size_database[file_key] = (w, h, file_signature)
    return w, h, None, None


class FileItemDTO(
    LatentCachingFileItemDTOMixin,
    DepthCachingFileItemDTOMixin,
    NormalCachingFileItemDTOMixin,
    BodyProportionCachingFileItemDTOMixin,
    FaceIdentityCachingFileItemDTOMixin,
    BodyShapeCachingFileItemDTOMixin,
    VAEAnchorCachingFileItemDTOMixin,
    TextEmbeddingFileItemDTOMixin,
    CaptionProcessingDTOMixin,
    ImageProcessingDTOMixin,
    AudioProcessingDTOMixin,
    ControlFileItemDTOMixin,
    InpaintControlFileItemDTOMixin,
    ClipImageFileItemDTOMixin,
    MaskFileItemDTOMixin,
    AugmentationFileItemDTOMixin,
    UnconditionalFileItemDTOMixin,
    ArgBreakMixin,
):
    def __init__(self, *args, **kwargs):
        self.path = kwargs.get("path", "")
        self.caption_source_path = kwargs.get("caption_source_path")
        self.cache_owner_token = kwargs.get("cache_owner_token")
        self.dataset_config: "DatasetConfig" = kwargs.get("dataset_config", None)
        # treated as single-frame items and bucketed separately from videos
        dataset_is_video = self.dataset_config.num_frames > 1 or self.dataset_config.auto_frame_count
        self.is_video = dataset_is_video and os.path.splitext(self.path)[1].lower() in video_extensions
        self.is_audio_model = kwargs.get("is_audio_model", False)
        # H3 standalone voice file — not ACE-Step `is_audio_model`
        _sd = kwargs.get("sd", None)
        self.is_audio_only = (
            not self.is_audio_model
            and uses_h3_standalone_audio(_sd, self.dataset_config)
            and os.path.splitext(self.path)[1].lower() in audio_extensions
        )
        self.sample_rate = kwargs.get("sample_rate", 48000)
        if self.is_audio_only:
            from toolkit.h3_audio_only import AUDIO_SAMPLE_RATE
            self.sample_rate = AUDIO_SAMPLE_RATE
        self.num_frames = self.dataset_config.num_frames if self.is_video else 1
        self.placeholder_latent = None
        self.temporal_compression = kwargs.get("temporal_compression", 8)
        # module-level function (picklable) for models whose valid frame
        # counts are not temporal_compression * n + 1; None = default math
        self.frame_count_snapper = (
            _sd.get_frame_count_snapper()
            if _sd is not None and hasattr(_sd, "get_frame_count_snapper")
            else None
        )
        # models with an RGBA VAE want the alpha channel loaded and encoded
        self.load_rgba = _sd is not None and _sd.load_rgba
        size_database = kwargs.get("size_database", {})
        dataset_root = kwargs.get("dataset_root", None)
        self.encode_control_in_text_embeddings = kwargs.get(
            "encode_control_in_text_embeddings", False
        )
        self.encode_first_frame_in_text_embeddings = kwargs.get(
            "encode_first_frame_in_text_embeddings", False
        )
        # D-OPSD: also cache teacher embeds with the item's own media as reference 1
        self.dopsd_self_ref = kwargs.get("dopsd_self_ref", False)
        self.dopsd_other_ref = kwargs.get("dopsd_other_ref", False)
        self.dopsd_copy_declaration = kwargs.get("dopsd_copy_declaration", False)
        self.dopsd_subject_declaration = kwargs.get("dopsd_subject_declaration", False)
        self.dopsd_ref_slots = []
        self.te_padding_side = kwargs.get("te_padding_side", "right")
        # the model reads the caption's boxes file (toolkit/caption_grounding.py)
        self.caption_boxes = kwargs.get("caption_boxes", False)
        self.latent_space_version = kwargs.get("latent_space_version", "sd1")
        self.text_embedding_space_version = kwargs.get("text_embedding_space_version", "sd1")
        # model sizes references against the item's bucket, so the cache key must carry it
        self.text_embedding_uses_target_size = kwargs.get("text_embedding_uses_target_size", False)
        item_size = kwargs.get("item_size")
        if item_size is not None:
            w, h, video_total_frames, video_fps = item_size
            if self.is_audio_only:
                self.num_frames = kwargs["audio_only_frames"]
        elif self.is_audio_only:
            from toolkit.h3_audio_only import AUDIO_PLACEHOLDER_PIXELS, admit_voice_file

            w = h = AUDIO_PLACEHOLDER_PIXELS
            self.num_frames = admit_voice_file(self.path)
            video_total_frames = video_fps = None
        else:
            w, h, video_total_frames, video_fps = get_item_size(
                self.path, size_database, dataset_root, self.is_audio_model, self.is_video,
                self.dataset_config.fast_image_size,
                use_cached_image_size=not self.dataset_config.native_resolution,
            )
        self.width: int = w
        self.height: int = h
        if self.is_video and self.dataset_config.auto_frame_count:
            # compute the real frame count now (same math as load time) so buckets
            # are keyed on the frame count this video will actually train at
            self.num_frames = self.get_auto_frame_count(video_total_frames, video_fps)
        self.dataloader_transforms = kwargs.get("dataloader_transforms", None)
        super().__init__(*args, **kwargs)

        # self.caption_path: str = kwargs.get('caption_path', None)
        self.raw_caption: str = kwargs.get("raw_caption", None)
        # we scale first, then crop
        self.scale_to_width: int = kwargs.get(
            "scale_to_width", int(self.width * self.dataset_config.scale)
        )
        self.scale_to_height: int = kwargs.get(
            "scale_to_height", int(self.height * self.dataset_config.scale)
        )
        # crop values are from scaled size
        self.crop_x: int = kwargs.get("crop_x", 0)
        self.crop_y: int = kwargs.get("crop_y", 0)
        self.crop_width: int = kwargs.get("crop_width", self.scale_to_width)
        self.crop_height: int = kwargs.get("crop_height", self.scale_to_height)
        self.flip_x: bool = kwargs.get("flip_x", False)
        self.flip_y: bool = kwargs.get("flip_x", False)
        self.augments: List[str] = self.dataset_config.augments
        self.loss_multiplier: float = self.dataset_config.loss_multiplier

        # depth-anchor per-dataset overrides (None = inherit global)
        self.depth_loss_weight: Union[float, None] = self.dataset_config.depth_loss_weight
        self.depth_loss_min_t: Union[float, None] = self.dataset_config.depth_loss_min_t
        self.depth_loss_max_t: Union[float, None] = self.dataset_config.depth_loss_max_t
        self.loss_split: Union[str, None] = self.dataset_config.loss_split

        # normal-anchor per-dataset overrides (None = inherit global)
        self.normal_loss_weight: Union[float, None] = self.dataset_config.normal_loss_weight
        self.normal_loss_min_t: Union[float, None] = self.dataset_config.normal_loss_min_t
        self.normal_loss_max_t: Union[float, None] = self.dataset_config.normal_loss_max_t

        # body-proportion per-dataset overrides (None = inherit global)
        self.body_proportion_loss_weight: Union[float, None] = self.dataset_config.body_proportion_loss_weight
        self.body_proportion_loss_min_t: Union[float, None] = self.dataset_config.body_proportion_loss_min_t
        self.body_proportion_loss_max_t: Union[float, None] = self.dataset_config.body_proportion_loss_max_t

        # face-identity per-dataset overrides (None = inherit global)
        self.identity_loss_weight: Union[float, None] = self.dataset_config.identity_loss_weight
        self.identity_loss_min_t: Union[float, None] = self.dataset_config.identity_loss_min_t
        self.identity_loss_max_t: Union[float, None] = self.dataset_config.identity_loss_max_t
        self.identity_loss_min_cos: Union[float, None] = self.dataset_config.identity_loss_min_cos

        # body-shape per-dataset overrides (None = inherit global)
        self.body_shape_loss_weight: Union[float, None] = self.dataset_config.body_shape_loss_weight
        self.body_shape_loss_min_t: Union[float, None] = self.dataset_config.body_shape_loss_min_t
        self.body_shape_loss_max_t: Union[float, None] = self.dataset_config.body_shape_loss_max_t
        self.body_shape_loss_min_cos: Union[float, None] = self.dataset_config.body_shape_loss_min_cos

        # vae-anchor per-dataset overrides (None = inherit global)
        self.vae_anchor_loss_weight: Union[float, None] = self.dataset_config.vae_anchor_loss_weight
        self.vae_anchor_loss_min_t: Union[float, None] = self.dataset_config.vae_anchor_loss_min_t
        self.vae_anchor_loss_max_t: Union[float, None] = self.dataset_config.vae_anchor_loss_max_t

        # subject-mask per-dataset overrides (None = inherit global SubjectMaskConfig)
        self.background_loss_weight: Union[float, None] = self.dataset_config.background_loss_weight
        self.clothing_loss_weight: Union[float, None] = self.dataset_config.clothing_loss_weight
        self.body_loss_weight: Union[float, None] = self.dataset_config.body_loss_weight
        self.perceptual_restrict_to_body: Union[bool, None] = self.dataset_config.perceptual_restrict_to_body
        self.subject_person_loss_weight: Union[float, None] = self.dataset_config.subject_person_loss_weight
        self.others_person_loss_weight: Union[float, None] = self.dataset_config.others_person_loss_weight
        # Populated by cache_subject_masks when subject_mask.enabled (direct-set;
        # masks are small bool tensors held resident). None when disabled.
        self.subject_mask: Union[torch.Tensor, None] = None
        self.body_mask: Union[torch.Tensor, None] = None
        self.clothing_mask: Union[torch.Tensor, None] = None
        # Identity-matched split (set only when subject_identity_dataset is
        # configured): the matched person, and everyone else.
        self.subject_person_mask: Union[torch.Tensor, None] = None
        self.others_person_mask: Union[torch.Tensor, None] = None

        self.network_weight: float = self.dataset_config.network_weight
        self.is_reg = self.dataset_config.is_reg
        self.prior_reg = self.dataset_config.prior_reg
        self.tensor: Union[torch.Tensor, None] = None
        self.audio_data = None
        self.audio_tensor = None

    def cleanup(self):
        self.tensor = None
        self.audio_data = None
        self.audio_tensor = None
        self.cleanup_latent()
        self.cleanup_depth()
        self.cleanup_normal()
        self.cleanup_body_proportion()
        self.cleanup_face_identity()
        self.cleanup_body_shape()
        self.cleanup_vae_anchor()
        self.cleanup_text_embedding()
        self.cleanup_control()
        self.cleanup_inpaint()
        self.cleanup_clip_image()
        self.cleanup_mask()
        self.cleanup_unconditional()

    @property
    def tensor(self) -> Union[torch.Tensor, None]:
        t = self.__dict__.get('_tensor')
        if t is None:
            cached = getattr(self, '_cached_tensor_uint8', None)
            if cached is not None:
                # cached pixels stay uint8 until first read, so workers ship 1 byte/px over shm;
                # fp16 on read (consumers cast up themselves)
                t = _latent_from_uint8(cached, dtype=torch.float16)
                self._tensor = t
        return t

    @tensor.setter
    def tensor(self, value):
        self._tensor = value

    @tensor.deleter
    def tensor(self):
        self._tensor = None


class DataLoaderBatchDTO:
    def __init__(self, **kwargs):
        try:
            self.file_items: List["FileItemDTO"] = kwargs.get("file_items", None)
            is_latents_cached = self.file_items[0].is_latent_cached
            self._tensor: Union[torch.Tensor, None] = None
            self._tensor_uint8: Union[torch.Tensor, None] = None
            self.latents: Union[torch.Tensor, None] = None
            self.control_tensor: Union[torch.Tensor, None] = None
            self.control_tensor_list: Union[List[List[torch.Tensor]], None] = None
            self.clip_image_tensor: Union[torch.Tensor, None] = None
            self.mask_tensor: Union[torch.Tensor, None] = None
            self.unaugmented_tensor: Union[torch.Tensor, None] = None
            self.unconditional_tensor: Union[torch.Tensor, None] = None
            self.unconditional_latents: Union[torch.Tensor, None] = None
            self.clip_image_embeds: Union[List[dict], None] = None
            self.clip_image_embeds_unconditional: Union[List[dict], None] = None
            self.sigmas: Union[torch.Tensor, None] = (
                None  # can be added elseware and passed along training code
            )
            self.extra_values: Union[torch.Tensor, None] = (
                torch.tensor([x.extra_values for x in self.file_items])
                if len(self.file_items[0].extra_values) > 0
                else None
            )
            # Keep one raw-audio slot per item.  In particular, do not let item
            # zero's missing soundtrack hide a later item's real soundtrack.
            self.audio_data: List = [x.audio_data for x in self.file_items]
            self.audio_present = torch.tensor(
                [x.audio_data is not None for x in self.file_items],
                dtype=torch.bool,
            )
            self.audio_tensor: Union[torch.Tensor, None] = None
            self.first_frame_latents: Union[torch.Tensor, None] = None
            # control-video reference paths (encoded + disk-cached lazily by
            # models with supports_video_control_images)
            self.control_video_paths_list: Union[List, None] = None
            if any(getattr(x, 'control_video_paths', None) for x in self.file_items):
                self.control_video_paths_list = [
                    list(getattr(x, 'control_video_paths', None) or [])
                    for x in self.file_items
                ]

            # set by the trainer around the D-OPSD teacher pass
            self.dopsd_teacher_pass: bool = False
            # D-OPSD teacher gated off this step: base-preservation anchor
            self.dopsd_anchor: bool = False

            self.num_frames: int = self.file_items[0].num_frames
            audio_only_batch = all(
                getattr(x, "is_audio_only", False) for x in self.file_items
            )

            if (
                not audio_only_batch
                and (
                    not is_latents_cached
                    or self.file_items[0].dataset_config.load_image_when_caching_latents
                    or self.file_items[0].dataset_config.cache_tensors_to_disk
                )
            ):
                # only return a tensor if latents are not cached, or if we are explicitly
                # loading the raw image alongside the cached latents
                if all(x.__dict__.get('_tensor') is None and getattr(x, '_cached_tensor_uint8', None) is not None for x in self.file_items):
                    # cached pixels cross the worker boundary as uint8; `tensor` expands them on first read
                    self._tensor_uint8 = torch.cat([x._cached_tensor_uint8.unsqueeze(0) for x in self.file_items])
                else:
                    self.tensor = torch.cat([x.tensor.unsqueeze(0) for x in self.file_items])
            # if we have encoded latents, we concatenate them
            self.latents: Union[torch.Tensor, None] = None
            if is_latents_cached:
                # Load each item first so an explicit persisted presence fact
                # survives DTO.stack's missing-extra zero fill.  Keep the
                # per-item marker scalar; DTO.stack then produces a [B] fact.
                latent_items = []
                presence_values = []
                for item in self.file_items:
                    item_latent = item.get_latent()
                    if isinstance(item_latent, DTO):
                        explicit = item_latent.get("audio_present")
                        if explicit is not None:
                            if torch.is_tensor(explicit):
                                present = bool(explicit.detach().reshape(-1)[0].item())
                            else:
                                present = bool(explicit)
                        else:
                            # Legacy caches have no marker; an audio extra is
                            # the only reliable stored presence fact.
                            present = item_latent.get("audio") is not None
                        extras = dict(item_latent.extras)
                        extras["audio_present"] = torch.tensor(
                            present, dtype=torch.float32
                        )
                        item_latent = DTO(item_latent.tensor, **extras)
                    else:
                        present = item.audio_data is not None
                        item_latent = DTO(
                            item_latent,
                            audio_present=torch.tensor(
                                present, dtype=torch.float32
                            ),
                        )
                    presence_values.append(present)
                    latent_items.append(item_latent)
                self.audio_present = torch.tensor(presence_values, dtype=torch.bool)
                # DTO.stack keeps any extra streams (audio, ...) riding on the
                # batch latents, including the normalized presence fact.
                self.latents = DTO.stack(latent_items)
                if any(
                    [x._cached_first_frame_latent is not None for x in self.file_items]
                ):
                    # find one to use as a base; item 0 may not have one
                    base_first_frame_latent = None
                    for x in self.file_items:
                        if x._cached_first_frame_latent is not None:
                            base_first_frame_latent = x._cached_first_frame_latent
                            break
                    self.first_frame_latents = torch.cat(
                        [
                            x._cached_first_frame_latent.unsqueeze(0)
                            if x._cached_first_frame_latent is not None
                            else torch.zeros_like(base_first_frame_latent).unsqueeze(0)
                            for x in self.file_items
                        ]
                    )
            elif audio_only_batch:
                placeholders = [x.placeholder_latent for x in self.file_items]
                if any(p is None for p in placeholders):
                    raise ValueError(
                        "audio-only item missing placeholder latents; "
                        "load_and_process_image must run first"
                    )
                self.latents = torch.stack(placeholders)
            self.prompt_embeds: Union[PromptEmbeds, None] = None
            # diff output preservation embeds (trigger word replaced with class)
            self.dop_prompt_embeds: Union[PromptEmbeds, None] = None
            # D-OPSD teacher embeds (trigger word replaced with the self-reference token)
            self.dopsd_prompt_embeds: Union[PromptEmbeds, None] = None
            # if self.file_items[0].control_tensor is not None:
            # if any have a control tensor, we concatenate them
            if any([x.control_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_control_tensor = None
                for x in self.file_items:
                    if x.control_tensor is not None:
                        base_control_tensor = x.control_tensor
                        break
                control_tensors = []
                for x in self.file_items:
                    if x.control_tensor is None:
                        control_tensors.append(torch.zeros_like(base_control_tensor))
                    else:
                        control_tensors.append(x.control_tensor)
                self.control_tensor = torch.cat(
                    [x.unsqueeze(0) for x in control_tensors]
                )

            # handle control tensor list
            if any([x.control_tensor_list is not None for x in self.file_items]):
                self.control_tensor_list = []
                for x in self.file_items:
                    if x.control_tensor_list is not None:
                        self.control_tensor_list.append(x.control_tensor_list)
                    else:
                        raise Exception(
                            f"Could not find control tensors for all file items, missing for {x.path}"
                        )

            self.inpaint_tensor: Union[torch.Tensor, None] = None
            if any([x.inpaint_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_inpaint_tensor = None
                for x in self.file_items:
                    if x.inpaint_tensor is not None:
                        base_inpaint_tensor = x.inpaint_tensor
                        break
                inpaint_tensors = []
                for x in self.file_items:
                    if x.inpaint_tensor is None:
                        inpaint_tensors.append(torch.zeros_like(base_inpaint_tensor))
                    else:
                        inpaint_tensors.append(x.inpaint_tensor)
                self.inpaint_tensor = torch.cat(
                    [x.unsqueeze(0) for x in inpaint_tensors]
                )

            self.loss_multiplier_list: List[float] = [
                x.loss_multiplier for x in self.file_items
            ]

            # depth-anchor per-dataset scalars (None = inherit global)
            self.depth_loss_weight_list: List[Union[float, None]] = [
                x.depth_loss_weight for x in self.file_items
            ]
            self.depth_loss_min_t_list: List[Union[float, None]] = [
                x.depth_loss_min_t for x in self.file_items
            ]
            self.depth_loss_max_t_list: List[Union[float, None]] = [
                x.depth_loss_max_t for x in self.file_items
            ]
            self.loss_split_list: List[Union[str, None]] = [
                x.loss_split for x in self.file_items
            ]

            # normal-anchor per-dataset scalars (None = inherit global)
            self.normal_loss_weight_list: List[Union[float, None]] = [
                x.normal_loss_weight for x in self.file_items
            ]
            self.normal_loss_min_t_list: List[Union[float, None]] = [
                x.normal_loss_min_t for x in self.file_items
            ]
            self.normal_loss_max_t_list: List[Union[float, None]] = [
                x.normal_loss_max_t for x in self.file_items
            ]

            # body-proportion per-dataset scalars (None = inherit global)
            self.body_proportion_loss_weight_list: List[Union[float, None]] = [
                x.body_proportion_loss_weight for x in self.file_items
            ]
            self.body_proportion_loss_min_t_list: List[Union[float, None]] = [
                x.body_proportion_loss_min_t for x in self.file_items
            ]
            self.body_proportion_loss_max_t_list: List[Union[float, None]] = [
                x.body_proportion_loss_max_t for x in self.file_items
            ]

            # face-identity per-dataset scalars (None = inherit global)
            self.identity_loss_weight_list: List[Union[float, None]] = [
                x.identity_loss_weight for x in self.file_items
            ]
            self.identity_loss_min_t_list: List[Union[float, None]] = [
                x.identity_loss_min_t for x in self.file_items
            ]
            self.identity_loss_max_t_list: List[Union[float, None]] = [
                x.identity_loss_max_t for x in self.file_items
            ]
            self.identity_loss_min_cos_list: List[Union[float, None]] = [
                x.identity_loss_min_cos for x in self.file_items
            ]

            # body-shape per-dataset scalars (None = inherit global)
            self.body_shape_loss_weight_list: List[Union[float, None]] = [
                x.body_shape_loss_weight for x in self.file_items
            ]
            self.body_shape_loss_min_t_list: List[Union[float, None]] = [
                x.body_shape_loss_min_t for x in self.file_items
            ]
            self.body_shape_loss_max_t_list: List[Union[float, None]] = [
                x.body_shape_loss_max_t for x in self.file_items
            ]
            self.body_shape_loss_min_cos_list: List[Union[float, None]] = [
                x.body_shape_loss_min_cos for x in self.file_items
            ]

            # vae-anchor per-dataset scalars (None = inherit global)
            self.vae_anchor_loss_weight_list: List[Union[float, None]] = [
                x.vae_anchor_loss_weight for x in self.file_items
            ]
            self.vae_anchor_loss_min_t_list: List[Union[float, None]] = [
                x.vae_anchor_loss_min_t for x in self.file_items
            ]
            self.vae_anchor_loss_max_t_list: List[Union[float, None]] = [
                x.vae_anchor_loss_max_t for x in self.file_items
            ]

            # subject-mask per-dataset overrides (None = inherit global)
            self.background_loss_weight_list: List[Union[float, None]] = [
                x.background_loss_weight for x in self.file_items
            ]
            self.clothing_loss_weight_list: List[Union[float, None]] = [
                x.clothing_loss_weight for x in self.file_items
            ]
            self.body_loss_weight_list: List[Union[float, None]] = [
                x.body_loss_weight for x in self.file_items
            ]
            self.perceptual_restrict_to_body_list: List[Union[bool, None]] = [
                x.perceptual_restrict_to_body for x in self.file_items
            ]
            self.subject_person_loss_weight_list: List[Union[float, None]] = [
                x.subject_person_loss_weight for x in self.file_items
            ]
            self.others_person_loss_weight_list: List[Union[float, None]] = [
                x.others_person_loss_weight for x in self.file_items
            ]

            # collect GT depth maps (variable per-image shape -- kept as a list);
            # only assigned when at least one item has a cached map.
            if any([getattr(x, 'depth_gt', None) is not None for x in self.file_items]):
                self.depth_gt_list: Union[List, None] = [
                    getattr(x, 'depth_gt', None) for x in self.file_items
                ]

            # collect GT normal maps (all NORMAL_SIZE x NORMAL_SIZE, but kept as
            # a list parallel to depth_gt_list); only assigned when at least one
            # item has a cached map.
            if any([getattr(x, 'normal_gt', None) is not None for x in self.file_items]):
                self.normal_gt_list: Union[List, None] = [
                    getattr(x, 'normal_gt', None) for x in self.file_items
                ]

            # collect GT body-proportion ratio vectors (2*N,); batched into one
            # tensor when at least one item has cached ratios. Variable N
            # (include_head) is constant within a run, so cat is safe.
            if any([getattr(x, 'body_proportion_gt', None) is not None for x in self.file_items]):
                bp_first = next(
                    (getattr(x, 'body_proportion_gt', None) for x in self.file_items
                     if getattr(x, 'body_proportion_gt', None) is not None),
                    None,
                )
                bp_dim = bp_first.shape[-1] if bp_first is not None else 16
                bp_embeds = []
                for x in self.file_items:
                    emb = getattr(x, 'body_proportion_gt', None)
                    bp_embeds.append(emb if emb is not None else torch.zeros(bp_dim))
                self.body_proportion_gt = torch.stack(bp_embeds, dim=0).to(torch.float32)

            # collect GT face-identity embeddings (512-d ArcFace); batched into
            # one tensor when at least one item has a cached embedding.
            if any([getattr(x, 'identity_embedding', None) is not None for x in self.file_items]):
                id_embeds = []
                for x in self.file_items:
                    emb = getattr(x, 'identity_embedding', None)
                    id_embeds.append(emb if emb is not None else torch.zeros(512))
                self.identity_embedding = torch.stack(id_embeds, dim=0).to(torch.float32)

            # collect per-item face bboxes (original-image coords); kept as a
            # list (variable presence). None means no face detected for that item.
            if any([getattr(x, 'face_bbox', None) is not None for x in self.file_items]):
                self.face_bboxes = [getattr(x, 'face_bbox', None) for x in self.file_items]

            # collect GT body-shape betas (10-dim); batched into one tensor when
            # at least one item has cached betas.
            if any([getattr(x, 'body_shape_gt', None) is not None for x in self.file_items]):
                bs_embeds = []
                for x in self.file_items:
                    emb = getattr(x, 'body_shape_gt', None)
                    bs_embeds.append(emb if emb is not None else torch.zeros(10))
                self.body_shape_gt = torch.stack(bs_embeds, dim=0).to(torch.float32)

            # collect GT vae-anchor features (dict of 5 per-level tensors); batch
            # each level into (B, C, H, W) zero-padding missing items. Only built
            # when at least one item has cached features.
            if any([getattr(x, 'vae_anchor_features', None) is not None for x in self.file_items]):
                from toolkit.vae_anchor import FEATURE_LEVELS
                self.vae_anchor_features = {}
                for level in FEATURE_LEVELS:
                    per_item = []
                    ref_shape = None
                    for x in self.file_items:
                        feats = getattr(x, 'vae_anchor_features', None) or {}
                        t = feats.get(level)
                        if t is not None:
                            # cached features carry a leading batch dim (1,C,H,W); squeeze it.
                            if t.dim() == 4 and t.shape[0] == 1:
                                t = t.squeeze(0)
                            if ref_shape is None:
                                ref_shape = t.shape
                            per_item.append(t)
                        else:
                            per_item.append(None)
                    if ref_shape is None:
                        continue
                    padded = [
                        (t if t is not None else torch.zeros(ref_shape)) for t in per_item
                    ]
                    self.vae_anchor_features[level] = torch.stack(padded, dim=0).to(torch.float32)

            # Stack cached subject masks if any (direct-set by cache_subject_masks).
            # Missing items are zero-padded so per-sample weight composition stays
            # a no-op for them. Shape (B, 1, H_c, W_c) bool.
            def _stack_mask(attr):
                tensors = [getattr(x, attr, None) for x in self.file_items]
                if not any(t is not None for t in tensors):
                    return None
                ref = next(t for t in tensors if t is not None)
                H, W = ref.shape[-2], ref.shape[-1]
                filled = []
                for t in tensors:
                    if t is None:
                        filled.append(torch.zeros((1, H, W), dtype=torch.bool))
                    else:
                        if t.dim() == 2:
                            t = t.unsqueeze(0)
                        filled.append(t.to(torch.bool))
                return torch.stack(filled, dim=0)

            self.subject_masks = _stack_mask('subject_mask')
            self.body_masks = _stack_mask('body_mask')
            self.clothing_masks = _stack_mask('clothing_mask')
            self.subject_person_masks = _stack_mask('subject_person_mask')
            self.others_person_masks = _stack_mask('others_person_mask')

            if any([x.clip_image_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_clip_image_tensor = None
                for x in self.file_items:
                    if x.clip_image_tensor is not None:
                        base_clip_image_tensor = x.clip_image_tensor
                        break
                clip_image_tensors = []
                for x in self.file_items:
                    if x.clip_image_tensor is None:
                        clip_image_tensors.append(
                            torch.zeros_like(base_clip_image_tensor)
                        )
                    else:
                        clip_image_tensors.append(x.clip_image_tensor)
                self.clip_image_tensor = torch.cat(
                    [x.unsqueeze(0) for x in clip_image_tensors]
                )

            if any([x.mask_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_mask_tensor = None
                for x in self.file_items:
                    if x.mask_tensor is not None:
                        base_mask_tensor = x.mask_tensor
                        break
                mask_tensors = []
                for x in self.file_items:
                    if x.mask_tensor is None:
                        mask_tensors.append(torch.zeros_like(base_mask_tensor))
                    else:
                        mask_tensors.append(x.mask_tensor)
                self.mask_tensor = torch.cat([x.unsqueeze(0) for x in mask_tensors])

            # add unaugmented tensors for ones with augments
            if any([x.unaugmented_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_unaugmented_tensor = None
                for x in self.file_items:
                    if x.unaugmented_tensor is not None:
                        base_unaugmented_tensor = x.unaugmented_tensor
                        break
                unaugmented_tensor = []
                for x in self.file_items:
                    if x.unaugmented_tensor is None:
                        unaugmented_tensor.append(
                            torch.zeros_like(base_unaugmented_tensor)
                        )
                    else:
                        unaugmented_tensor.append(x.unaugmented_tensor)
                self.unaugmented_tensor = torch.cat(
                    [x.unsqueeze(0) for x in unaugmented_tensor]
                )

            # add unconditional tensors
            if any([x.unconditional_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_unconditional_tensor = None
                for x in self.file_items:
                    if x.unaugmented_tensor is not None:
                        base_unconditional_tensor = x.unconditional_tensor
                        break
                unconditional_tensor = []
                for x in self.file_items:
                    if x.unconditional_tensor is None:
                        unconditional_tensor.append(
                            torch.zeros_like(base_unconditional_tensor)
                        )
                    else:
                        unconditional_tensor.append(x.unconditional_tensor)
                self.unconditional_tensor = torch.cat(
                    [x.unsqueeze(0) for x in unconditional_tensor]
                )

            if any([x.clip_image_embeds is not None for x in self.file_items]):
                self.clip_image_embeds = []
                for x in self.file_items:
                    if x.clip_image_embeds is not None:
                        self.clip_image_embeds.append(x.clip_image_embeds)
                    else:
                        raise Exception("clip_image_embeds is None for some file items")

            if any(
                [x.clip_image_embeds_unconditional is not None for x in self.file_items]
            ):
                self.clip_image_embeds_unconditional = []
                for x in self.file_items:
                    if x.clip_image_embeds_unconditional is not None:
                        self.clip_image_embeds_unconditional.append(
                            x.clip_image_embeds_unconditional
                        )
                    else:
                        raise Exception(
                            "clip_image_embeds_unconditional is None for some file items"
                        )

            self.pending_text_embedding_items = [
                x for x in self.file_items
                if getattr(x, "pending_text_embedding", False)
            ]
            if not self.pending_text_embedding_items:
                self._aggregate_prompt_embeddings()

            if any([x.audio_tensor is not None for x in self.file_items]):
                # find one to use as a base
                base_audio_tensor = None
                for x in self.file_items:
                    if x.audio_tensor is not None:
                        base_audio_tensor = x.audio_tensor
                        break
                audio_tensors = []
                for x in self.file_items:
                    if x.audio_tensor is None:
                        audio_tensors.append(torch.zeros_like(base_audio_tensor))
                    else:
                        audio_tensors.append(x.audio_tensor)
                self.audio_tensor = torch.cat([x.unsqueeze(0) for x in audio_tensors])

        except Exception as e:
            print(e)
            raise e
    def _aggregate_prompt_embeddings(self):
        if any(x.prompt_embeds is not None for x in self.file_items):
            base_prompt_embeds = next(
                x.prompt_embeds for x in self.file_items if x.prompt_embeds is not None
            )
            prompt_embeds_list = []
            for x in self.file_items:
                y = x.prompt_embeds if x.prompt_embeds is not None else base_prompt_embeds
                if x.text_embedding_space_version == "zimage":
                    if not isinstance(y.text_embeds, list):
                        y.text_embeds = [y.text_embeds]
                prompt_embeds_list.append(y)
            self.prompt_embeds = concat_prompt_embeds(
                prompt_embeds_list, padding_side=self.file_items[0].te_padding_side
            )

        if any(x.dop_prompt_embeds is not None for x in self.file_items):
            base_dop = next(
                x.dop_prompt_embeds
                for x in self.file_items
                if x.dop_prompt_embeds is not None
            )
            dop_list = []
            for x in self.file_items:
                y = x.dop_prompt_embeds if x.dop_prompt_embeds is not None else base_dop
                if x.text_embedding_space_version == "zimage":
                    if not isinstance(y.text_embeds, list):
                        y.text_embeds = [y.text_embeds]
                dop_list.append(y)
            self.dop_prompt_embeds = concat_prompt_embeds(
                dop_list, padding_side=self.file_items[0].te_padding_side
            )

        if any(getattr(x, "dopsd_prompt_embeds", None) is not None for x in self.file_items):
            base_dopsd = next(
                x.dopsd_prompt_embeds
                for x in self.file_items
                if x.dopsd_prompt_embeds is not None
            )
            dopsd_list = [
                x.dopsd_prompt_embeds
                if x.dopsd_prompt_embeds is not None else base_dopsd
                for x in self.file_items
            ]
            self.dopsd_prompt_embeds = concat_prompt_embeds(
                dopsd_list, padding_side=self.file_items[0].te_padding_side
            )

    def rebuild_prompt_embeddings(self):
        pending = [
            x for x in self.file_items
            if getattr(x, "pending_text_embedding", False)
        ]
        if pending:
            raise RuntimeError(
                "Cannot rebuild batch prompt embeddings while caption caches "
                f"remain missing: {[x.path for x in pending]}"
            )
        self.prompt_embeds = None
        self.dop_prompt_embeds = None
        self.dopsd_prompt_embeds = None
        self.pending_text_embedding_items = []
        self._aggregate_prompt_embeddings()


    def get_is_reg_list(self):
        return [x.is_reg for x in self.file_items]

    def get_network_weight_list(self):
        return [x.network_weight for x in self.file_items]

    def get_caption_list(
        self, trigger=None, to_replace_list=None, add_if_not_present=True
    ):
        return [x.caption for x in self.file_items]

    def get_caption_short_list(
        self, trigger=None, to_replace_list=None, add_if_not_present=True
    ):
        return [x.caption_short for x in self.file_items]

    @property
    def latents(self) -> Union[torch.Tensor, None]:
        return self._latents

    @latents.setter
    def latents(self, value):
        # math on a DTO returns a plain tensor, so trainer code that rescales
        # or re-noises the latents would silently drop the extra streams
        # (audio, ...) riding on them. Re-attach them here so assignments stay
        # plain tensor code everywhere else.
        prev = getattr(self, '_latents', None)
        if isinstance(prev, DTO) and value is not None and not isinstance(value, DTO):
            value = DTO(value, **prev.extras)
        self._latents = value

    @latents.deleter
    def latents(self):
        self._latents = None

    @property
    def tensor(self) -> Union[torch.Tensor, None]:
        if self._tensor is None and self._tensor_uint8 is not None:
            self._tensor = _latent_from_uint8(self._tensor_uint8, dtype=torch.float16)
            self._tensor_uint8 = None
        return self._tensor

    @tensor.setter
    def tensor(self, value):
        self._tensor = value
        self._tensor_uint8 = None

    @tensor.deleter
    def tensor(self):
        self._tensor = None
        self._tensor_uint8 = None

    @property
    def audio_latents(self) -> Union[torch.Tensor, None]:
        # cached audio rides inside the latents DTO; H3 also attaches clean
        # rows here for uncached mixed-presence batches before condition build.
        if isinstance(self.latents, DTO):
            return self.latents.get("audio")
        return getattr(self, "_h3_audio_rows", None)

    def cleanup(self):
        del self.latents
        del self.tensor
        del self.control_tensor
        del self.audio_tensor
        del self.audio_data
        del self.first_frame_latents
        for file_item in self.file_items:
            file_item.cleanup()

    @property
    def dataset_config(self) -> "DatasetConfig":
        if len(self.file_items) > 0:
            return self.file_items[0].dataset_config
        else:
            return None
