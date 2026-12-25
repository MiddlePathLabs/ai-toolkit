# Experimental options

Options that are implemented and tested, but whose effect on results is not established.

## Experimental

Default-off. Fail-closed at startup when the optimizer cannot honor the requested mode.

- **Per-image adaptive LR `lr` mode** — `train.per_image_adaptive_lr_mode: lr` (default `loss`). Requires `train.per_image_adaptive_lr: true`. In `loss` mode the effective objective is `(1/B) * sum_i w_i * [visual_i + audio_loss_multiplier * audio_present_i * audio_i]`; standalone voice omits `visual_i`, absent soundtrack rows remain in the overall `B` denominator, and zero-weight rows are excluded before sensitive arithmetic. In `lr` mode every loss component remains unscaled and the optimizer's applied update for the whole successful window is scaled instead. Requires an optimizer that `supports_step_scale`. Discrete watcher multipliers are not min/max LR bounds. On optimizers that normalise by a gradient-range statistic (Rose), a uniform loss scale cancels. Older visual-only adaptive-weight A/B results are pre-cutover evidence and must not be compared as joint/voice results.
- **H3 modality block routing** — `train.modality_block_routing` with optional `photo_blocks`, `clip_blocks`, `voice_blocks`. Default off; a blank/omitted key leaves that modality unrestricted. Spec is a range list such as `"3-12, 14-15, 22,27,31-33"`, parsed against `len(transformer.blocks)`. H3 LoRA/LoKr only. Requires an optimizer that `supports_active_param_mask` (Automagic3 is rejected). Mixed-modality windows are left unrestricted (every block trains); refiners and non-trunk adapters stay active. Measured A/B at rank-16 / 2000-step character-LoRA scale: no measurable quality benefit (interference protection only, no speed gain) — keep off for that recipe. That A/B measured the mask as built: the full backward still runs (masked gradients are computed, then dropped) and the token refiner keeps training. It is not a test of a block window with the refiner frozen; for that, see `network.train_blocks` below.
- **Block window (`network.train_blocks`, H3 and Qwen-Image 2.1)** — LoRA on a range of trunk blocks and nothing else, e.g. `"20-49"`. The token refiner, `final_layer`, and blocks outside the range get no adapter, so nothing before the first selected block is trainable and autograd stops there (Fizgig measured ~23% faster steps on int8 for its 20-49 recipe). Applies to every item type (photos, clips, voice). On `qwen_image_2` the window is over `transformer_blocks`, and `train_blocks: identity` is blocks 10-14: Fizgig's profiling of character LoRAs found the likeness lives there, and training only them ("Fast Identity Mode", their preset: rank 8, adaptive LR 2e-4..4e-4, 0.25 MP) is ~1.5x faster per step with close to full-model likeness and the base model's look left more intact. LoRA/LoKr only; mutually exclusive with `network_kwargs.only_if_contains`; `ignore_if_contains` still applies. Verified at network build by module ownership (fails if any adapter sits outside the window or a selected block got none). Refused while the text encoder or an embedding trains (text rows pass through every block). Uncompiled runs also check on the first training forward that the block before the window needs no grad; compiled runs skip that runtime check. After Fizgig's "Default" training mode.
- **Clip Target Megapixels (`datasets[].clip_megapixels`)** — video items bucket to their own pixel budget (e.g. `0.25`) while photos keep the dataset `resolution`, so a mixed photo+clip set trains stills sharp and clips cheap in one dataset. The clip budget is an area budget (0.25 MP = 250k px, aspect preserved, model bucket divisibility respected) applied at the single sizing point, so disk caches and training agree by construction; changing it re-keys affected clip cache identities. `null`/unset = clips use `resolution` like everything else. After Fizgig v6.7.0's Clip Target Megapixels.
- **Low-noise share (`train.low_noise_share`)** — fraction of training draws below sigma 0.5, e.g. `0.6`. Solves the static shift that puts exactly that share of the training grid below 0.5 and uses it for the training draw only; the model's configured shift (12 on H3), sampling and previews are unchanged. H3's own draw puts ~6.6% of steps below 0.5 (and never goes below sigma ~0.126); `0.6` is Fizgig's "Likeness and Style". On H3 the share is the *video* share: audio rows keep the model's fixed video→audio pairing (`remap_sigma` from shift 12, the pairing inference uses at every step), so audio lands cleaner — `0.6` puts ~86% of audio draws below 0.5 (default ~24%). Remapping from the training shift instead would pair clean video with noisy audio, a combination inference never produces; Fizgig trains the same way. Both shares are logged at startup. Requires `noise_scheduler: flowmatch`, `timestep_type: shift`, a static-shift scheduler, `content_or_style: balanced`, full denoising range, and `first_timestep_chance: 0`; anything else fails at startup. The startup log prints the solved shift and sigma range.
- **Category stop (`train.category_stop`)** — `photo_step` / `clip_step` / `voice_step` retire that category once the training step reaches it; blank = never. `mode: anchor` (default) keeps training it at 0.1× the optimizer's applied update (requires `supports_step_scale`); `mode: stop` skips its batches before the forward pass. Requires `batch_size: 1` (train-level and any `datasets[].batch_size`, which overrides it when buckets are on) and no gradient accumulation (one category per update). `mode` must be a string: an unquoted YAML `off` loads as a boolean and is refused, not read as anchor. Regularisation items (`is_reg`) never count toward a category, so they are neither scaled nor skipped. Anchor mode needs a trainer that opens the optimizer runtime window (`diffusion_trainer` does) and is refused otherwise. Step-based, so it holds across resume. After Fizgig's per-category stop epoch.
- **EMA warmup (`train.ema_config.warmup`)** — ramps the EMA decay in as `min(ema_decay, (1+n)/(10+n))`, where `n` is the completed successful optimizer-update count. Scheduler, EMA and this count advance only after a real optimizer update; empty, OOM-discarded and AMP-skipped windows do not advance it. Raw resumable checkpoints must restore the matched `completed_update_id`, EMA shadow/count, optimizer/scheduler, RNG and data-order state atomically. An inference/export file is a weights-only warm start and does not resume that trajectory. Exact replay is only claimed for controlled deterministic input order (first acceptance scope: `num_workers=0`); multiworker, distributed and nondeterministic paths remain uncertified.
- **H3 TREAD token routing** — training-only clip-step token skip (Krause et al., [arXiv 2501.04765](https://arxiv.org/abs/2501.04765)). H3-only (`model.arch: minimax_h3*`; VSA / `gate_compress` is rejected at bind). Default off. Clip steps with batch size 1 and more than one latent video frame skip a random `tread_ratio` of *target* video tokens around blocks `[tread_start, tread_end)` and keep `1 - tread_ratio`; skipped rows rejoin in their start-block state. Text, condition, and audio rows stay. Stills, inference, and `batch_size != 1` never route. Bind rejects a post-rejoin tail shorter than 3 blocks (`tread_end` 47 on a 50-block trunk is the Fizgig prior). No UI until a config-file experiment passes the speed gate.
- **H3 D-OPSD other-photo / identity-first** — extends existing `model.model_kwargs.dopsd` (self-reference: one ref2va DiT, two forwards). Default-off. `dopsd_ref_mode: other` pairs each still with a different photo in the same folder (never itself, never its own flip, never another folder); clips and voice sit out. `dopsd_identity_first` is teacher-only at 1/3 LR for `dopsd_identity_first_steps` optimizer updates (`-1` → 650), then drops the teacher (one forward, full LR). Other-photo requires `train.batch_size: 1`. Identity-first requires an optimizer that `supports_step_scale`. No second teacher model. A/B tested and not adopted for the character-LoRA recipe; kept for further experimentation. No UI until a config-file experiment. (Those A/Bs predate the prior-embeds fix (see [Fork features](fork_features.md#other-additions)): the teacher saw the plain caption, so they are worth re-running.)
- **Timestep focus (`train.timestep_focus_prob`)** — musubi's H3 timestep focus. With probability P a draw lands uniformly in base sigma `[timestep_focus_min, timestep_focus_max)` (default `0.4`–`0.8`, video sigma ~0.89–0.98 on H3, where content is decided); otherwise it stays as drawn. Band density becomes `P + (1-P)·band_share`; musubi measured ~2x faster convergence of that band at `0.5`. The band is on the model's own schedule, so it composes with `low_noise_share` (band points are weighted to stay uniform in base sigma on a re-bent grid) and is intersected with the denoising range. Fails closed with the cubic `content_or_style` bias and the fixed-step timestep types. Default off.
- **H3 D-OPSD teacher recipes (musubi `ref` / `subject_ref`)** — all `model.model_kwargs`, default off (D-OPSD unchanged):
  - `dopsd_loss_mag_weight` / `dopsd_loss_dc_weight` (default `1.0` = plain MSE): the teacher loss as musubi's exact magnitude/direction split of the MSE with the student-norm factor detached, so the student commits to the teacher's norm instead of the conditional mean's shrunken one (washed-out output). The DC weight scales the residual's per-channel mean, a global colour/tone cast (`0.3` keeps the dataset palette from being learned as style; keep `1.0` for style LoRAs). Needs `loss_type: mse`.
  - `dopsd_teacher_sigma_max` / `dopsd_teacher_sigma_min` (base sigma; default `1.0` / `0`): outside the band the teacher drops the reference and runs on the student's own text, a base-preservation anchor (full loss weights, no photo bleed, scaled by `dopsd_preservation_weight`). Logs `teacher/conditioned`, `loss/teaching`, `loss/anchor`. Needs `train.batch_size: 1`.
  - `dopsd_copy_declaration`: self-reference video teacher captions get the official copy declaration (`<Video 1>` fully_preserved, `<Audio 1>` fully_copy when the soundtrack rides along), which opens audio teaching.
  - `dopsd_subject_declaration`: other-photo teacher captions get the official subject-reference declaration; the reference token becomes `<Subject 1>` (defined as the subject of `<Picture 1>`), which doubles as the student's trigger.
  - `dopsd_musubi_recipe: true` fills musubi's validated values for unset keys — self: `sigma_max 0.75`, `dc 0.3`, copy declaration; other: `sigma_max 1.0`, `sigma_min 0.15`, `mag 0.5`, `dc 0.3`, subject declaration. The train-side parts are only logged: self → `timestep_focus_prob: 0.5`, keep checkpoints at or just after the ~300-step plateau; other → `lr: 3e-4`, 50 warmup steps, ~500 steps. Startup warns when a band contradicts the mode (other-photo with `sigma_max < 1` anchors the band where identity is decided).
  - `partition: fl2va` / `fl2va_pruned` is accepted with `dopsd: true` (musubi: the FL2VA weights copy a self-reference far more literally than Ref2VA); the student then trains on the FL2VA base and the LoRA records `minimax_h3_fl2va`.
  - musubi's caveat: a teacher that sees the target itself (self-reference) loses the distilled guidance amplification on image targets; for stills they use the other-photo teacher only.


```yaml
train:
  tread_ratio: 0.0   # 0.0 = off. (0, 1) enables. 0.5 skips half the target video tokens
  tread_start: 2     # first routed block (inclusive)
  tread_end: 47      # rejoin block (exclusive); 50-block trunk leaves blocks 47-49
```

```yaml
model:
  model_kwargs:
    dopsd: true
    dopsd_ref_mode: self          # self | other
    dopsd_ref_count: 1
    dopsd_identity_first: false
    dopsd_identity_first_steps: -1  # -1 = 650 optimizer updates
    dopsd_musubi_recipe: true       # musubi's per-mode teacher recipe for unset keys
    # dopsd_teacher_sigma_max: 0.75 # base sigma; above it the step is a base anchor
    # dopsd_loss_dc_weight: 0.3     # 1.0 = plain MSE
    # vae_encode_fp32: false        # keep fp16 encodes and the v1 latent caches
train:
  timestep_focus_prob: 0.5          # 0 = off; band [timestep_focus_min, timestep_focus_max)
```

```yaml
network:
  train_blocks: "20-49"     # H3 trunk blocks only; backward stops at block 20
train:
  timestep_type: shift
  low_noise_share: 0.6      # 60% of training draws below sigma 0.5
  category_stop:
    voice_step: 1500        # null = never; also photo_step, clip_step
    mode: anchor            # anchor (0.1x update) | stop (skip batches)
  ema_config:
    use_ema: true
    ema_decay: 0.98
    warmup: true
```
