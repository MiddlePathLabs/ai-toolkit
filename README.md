# Ostris AI Toolkit

AI Toolkit is an easy to use all in one training suite for diffusion models. I try to support all the latest models on consumer grade hardware. Image and video models. It can be run as a GUI or CLI. It is designed to be easy to use but still have every feature imaginable. Free and open source.

> [!NOTE]
> This is a fork of [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit). See [What's different from upstream](#whats-different-from-upstream) below for the additions in this fork.

## What's different from upstream

This fork tracks `upstream/main` closely (merged periodically; run `git rev-list --left-right --count HEAD...upstream/main` for the current ahead/behind count) and adds the following on top:

> [!NOTE]
> The perceptual anchors, weight/gradient noising, rose optimizer, and auto-masking features were ported from [BuffaloBuffaloBuffaloBuffalo/ai-toolkit-perceptual](https://github.com/BuffaloBuffaloBuffaloBuffalo/ai-toolkit-perceptual) (MIT licensed) and adapted to work with Krea 2 and Qwen-Image 2.1 on top of this fork's newer upstream base. Full credit to that project for the original implementation.

### LoRA Identity Isolation (Krea 2 / Raw)

Opt-in Fizgig v8.4/v8.5 mechanism port: subject-specific fused captions, explicit preparation of pinned stranger composites (face-aware, with a frontal-pose gate), multi-trigger conditioning for the existing DOP implementation, successful-update-window DOP cadence, approximate repeat balancing, and category-homogeneous composite optimizer LR scaling. The UI exposes Off, DOP only, Full Isolation, component overrides, and caption/composite/exposure previews. Off leaves independently configured legacy DOP intact; ordinary runs never download stranger assets.

Composite LR scaling is restricted to exercised AdamW/ROSE/Muon update paths with both accumulation settings at 1; active Isolation requires zero-worker loaders. Muon is admitted with its step-phase runtime verified lr-linear inside composite windows. Synthetic/local validation is not proof of full Krea training correctness or improved identity separation. See [usage and manual validation](docs/identity_isolation.md), [example configuration](config/examples/train_lora_krea2_identity_isolation.yaml), [reference audit/deviations](docs/identity_isolation_reference.md), and the [user-run experiment plan](docs/identity_isolation_experiments.md). Real-data training and A/B experiments remain user-run.

A tokenizer-level trigger check (Fizgig v8.4.2 port, wired into the isolation panel) verifies that the fused trigger+class word survives the Krea 2 text encoder's tokenizer — fusion joins `zwxem, a woman` into `zwxemwoman`, and a trigger like `fyxo` silently destroys the class word without any caption-rule symptom. It reports clean-join verdicts at caption start and mid-caption, cross-subject piece/first-letter clashes, and made-up alternatives that join cleanly (offline, cached tokenizer only; no model weights, no network).

### Two-GPU training share (LoRA delta-combine)

A second GPU trains a share of the dataset each round on its own copy of the LoRA and the lead merges the two weight changes every round — the Fizgig v8.9 "Helpers" training-share idea, ported for two processes on one machine sharing a folder. No NCCL, no DDP: the merge is `lead_weights + helper_delta` in fp32, both sides having started the round from an identical snapshot. The lead keeps the output folder, checkpoints and samples; the helper posts fp32 deltas under a shared `share.dir`. The per-round split is derived from a hash of seed, round number and item path, so both sides compute it identically with zero communication.

`share.adaptive: true` moves the split toward equal wall-clock each round (the slower card gets the smaller share) and hands the helper its per-round learning rate from the lead. With catch-up (default on) a round whose delta misses its deadline does not kill the run: the lead absorbs the helper's items into its own side of the next round, and after three consecutive misses it trains solo while a slow-but-alive helper can still rejoin; `share.catch_up: false` restores fail-fast. Share runs are federated, not bit-equivalent to a solo run — evaluate share checkpoints with their own pass. Fail-fast requirements: `train.batch_size 1`, no gradient accumulation, EMA off, no regularisation datasets, at least 4 dataset items, and both processes on the same commit with identical dataset paths. See [docs/training_share.md](docs/training_share.md) for the step-budget arithmetic, config and runbook.

### W8A8 int8 backward (Krea 2 ConvRot8)

`model.convrot8_backward: w8a8` (default `native`) replaces the ConvRot8 backward's dequant-to-bf16 input-gradient GEMM with a real int8 one: gradient rows are quantized with the forward's own Triton per-row quantizer (round-to-nearest, dynamic per-row scale) and multiplied through `torch._int_mm` in the transposed-B layout, reusing the forward's fused epilogue. Krea 2 with `qtype: convrot8` only — other arches are rejected at config validation. `AITK_INT8_W8A8_BACKWARD=1` remains as an ungated escape hatch, and the Krea 2 init banner reports the active mode and where it was set. The acceleration follows ZenTrainer's MIT-licensed int8 backward; the implementation is this fork's own and reuses its forward kernels.

```yaml
model:
  qtype: convrot8
  convrot8_backward: w8a8   # default native (dequant backward)
```

Measured on an RTX 5090 (Krea 2, rank 16, batch size 1, fixed 1024²; median over ~170 steady steps, arm medians reproduced twice in AB/BA order within 0.25%): 2.552 → 2.208 s/step (−13.5%). The gain sits entirely in the backward (−18.3% backward CUDA time, forward time unchanged) and VRAM is unchanged (~21 GiB run peak). It carries into real recipes: a bucketed (512–1024) character-LoRA identity recipe ran 1.683 → 1.423 s/step (−15.4%). Numerics: input-gradient error 0.89–1.04% NRMS vs an fp64 reference across all tested shapes — the same noise class as the forward's own activation-quantization floor (0.91%) — cosine ≥ 0.99995, gradient checkpointing bit-identical to eager, AdamW update deltas 0.002% of the update norm. Round-to-nearest is kept over stochastic rounding after measurement: with a dynamic per-row scale moving the quantization grid every step, RTN showed less bias and better small-signal transfer than SR.

Quality was gated on paired 1500-step identity-recipe runs (identical seed, data, and schedule; arms differing only in the backward): no degradation — the W8A8 arm matched or edged native on solo likeness at every checkpoint from 250 to 1500, twin/leak/no-face metrics were identical to the control, and loss curves were indistinguishable to the 4th decimal. A single seed pair supports "no degradation", not improvement. Caveats: non-finite gradient rows are sanitized to finite values rather than propagated (the per-step finite-loss check is the practical guard); double-backward through the path is unsupported (nothing in diffusion training uses it); benchmarks cover RTX 5090 and RTX PRO 6000 (Blackwell-class) only. These measurements and the paired quality gate are from torch 2.13 (cu130); on torch 2.15 the kernel numerics re-validated clean but two 1500-step validation runs showed training instability the native backward did not — until that is root-caused, prefer the block-compile path above on newer stacks (the two are mutually exclusive anyway).

**Accuracy on real gradients.** The error figures above come from Gaussian test tensors. Real Krea 2 gradients have a few channels up to 80–100× the row RMS, and with one int8 scale per row those cost the rest their precision: on cached latents and captions at 1024², single layers were typically 3% and at worst 15% off, and the LoRA gradient of a whole step 12–57% off the native one depending on the noise level. This may be what made the torch 2.15 runs unstable; that is not proven. Prefer `w8a8_cuda` below.

### W8A8 CUDA backward (Krea 2 ConvRot8)

`model.convrot8_backward: w8a8_cuda` runs the same int8 idea in two raw CUDA kernels adapted from [ZenTrainer](https://github.com/Nynxz/ZenTrainer) (MIT, [license](docs/licenses/ZenTrainer-MIT.txt)), and it works with block compile. This fork's changes: rows are rounded to nearest, so runs stay deterministic, and the 512 strongest gradient channels of each layer skip int8 and go through a small bf16 matmul. Sequences under 1024 tokens keep the native backward. Needs `arch: krea2`, `qtype: convrot8`, the native `convrot8_backend` and an NVIDIA GPU of compute capability 8.0 or newer; without one it falls back to native and says so. The kernels compile at first use, with no CUDA toolkit needed. In the GUI it is **ConvRot8 Backward** in the Quantize / Compile card, shown for Krea 2 and locked until Transformer is set to 8bit convrot; changing the model or quantization to something it can't run resets it to native.

```yaml
model:
  qtype: convrot8
  compile: true
  convrot8_backward: w8a8_cuda   # default native
```

Measured on an RTX 5090 (torch 2.15, rank 16, batch size 1, 1024², cached latents and captions, a Krea 2 finetune checkpoint, forward + backward of the full transformer): 1.559 → 1.334 s block-compiled (−14%), 2.199 → 1.917 s eager (−13%), same VRAM. The LoRA gradient of a whole step is 2–6% off the native one. **Experimental: no full training run or likeness comparison has been done with it yet.**

### Block compile under gradient checkpointing (Krea 2)

`model.block_compile_with_checkpointing: true` lifts the guard that auto-disables the per-block compile path while gradient checkpointing is on, so the 28 main DiT blocks run `torch.compile`d (dynamic shapes) and the checkpoint recompute pass runs compiled too. Requires `model.compile: true` and `model.block_compile: true` together (rejected otherwise). **On `krea2`, setting `compile: true` alone now defaults both keys to `true`** — each stays individually overridable, and the incompatible accelerated paths below still fail fast. Other arches keep both keys opt-in. Previews/sampling stay uncompiled (force-eager). The block-compile scope follows ZenTrainer / OneTrainer's approach (compile only the big main-block list, leave caption-length-varying lists eager); the implementation is this fork's own.

```yaml
model:
  qtype: convrot8
  compile: true   # krea2: implies the two keys below (override individually if needed)
  # block_compile: true
  # block_compile_with_checkpointing: true   # native ConvRot8 only
```

Measured on an RTX 5090 (Krea 2, convrot8, rank 16, batch size 1, torch 2.15): the fixed-1024² benchmark runs 2.45 → 1.862 s/step (−24%), and the win carries to a real bucketed (512–1024) 1500-step identity recipe with isolation losses and DOP enabled: 1.226 s/step vs 1.278 for the W8A8 backward on the same recipe, stack and GPU — compile keeps a ~4% edge over the accelerated backward even there, and the feared per-bucket recompile churn does not happen (three unique dynamo graphs across the whole run; a one-time compile warmup pays back within roughly a hundred steps). Compile quantizes nothing and the full-run training loss stays within cross-run noise of eager baselines; on the paired sample-based identity gate the block-compile arm matched or beat the W8A8 arm's solo likeness at 5 of 6 checkpoints with fewer twin detections. A single seed pair supports "no degradation", not improvement.

Mutually exclusive with the accelerated ConvRot8 paths — rejected at config validation before any model load: `convrot8_backward: w8a8` hard-segfaults inside the first training step on torch 2.13 and fails to compile on 2.15 (use `w8a8_cuda` instead), and `convrot8_backend: comfy_kitchen` raises a checkpoint `CheckpointError` (its forward returns different tensor metadata between the checkpoint forward and the recompute pass). Full training runs were validated with native ConvRot8 only.

ZenTrainer's fused QK-norm + RoPE kernel was tested and left out. With `w8a8_cuda` on an RTX 5090 it ran forward + backward 2% faster eager (1.923 → 1.882 s) but 6% slower block-compiled (1.331 → 1.405 s): it is opaque to `torch.compile`, which probably already optimizes those operations itself.

### No padding when nothing is padded (Krea 2)

Krea 2 pads its text + image sequence to a multiple of 256 tokens and passes a dense attention mask. When every token in the batch is real (always at batch size 1, otherwise when all captions have the same length), both are now skipped; the output matches the padded path within rounding. The padding stays for mixed caption lengths, isolated or cached references, and `compile: true` with `compile_dynamic: false`, which needs fixed shapes. There is no setting to turn on. Adapted from Fizgig.

Measured on forward + backward with random weights, the real block width and 14 of the 28 blocks, batch size 1, captions of 40–300 tokens: at 1024² 6.7% faster eager (RTX PRO 6000) and 3.3% faster block-compiled (RTX 5090); at 512² 4.6% and about the same. No recompiles on new caption lengths after warmup. Not yet measured on a full training run.

### Perceptual anchor training (Krea 2, Qwen-Image 2.1)

Auxiliary losses that can anchor a LoRA to structural ground truth; they do not guarantee identity/geometry usefulness without the required model weights and runtime evidence. Each anchor can be enabled independently only when its dependency/admission gate is satisfied, with per-dataset weight and timestep-range overrides (`*_loss_weight`, `*_loss_min_t/max_t`):

- **Depth anchor** — Depth Anything V2 (incl. DA2-Large option) depth-GT loss with a caching pipeline (depth maps are precomputed and round-tripped through the training VAE so train-time decode matches; the cache is keyed by VAE identity, so a Krea 2 and a Qwen-Image 2.1 run never share GT), unified latent decode, and depth-step-based preview rendering.
- **Face identity anchor** — ArcFace embedding loss. Cached face boxes are mapped through the dataloader's flip, bucket scale and crop; samples whose face was cropped out are skipped. Reference modes: per-image (default), `identity_loss_use_average`, `identity_loss_average_blend`, random reference, and `num_refs` best-of. `identity_loss_crop_decode: true` (off by default) decodes only the area around each face: on 12 images at 1024² with the Qwen-Image VAE, 449 → 96 ms and 17.4 → 10.1 GiB peak for decode, ArcFace and backward, with likeness scores within 0.004 and gradient cosine at least 0.97. Not measured on other VAEs.
- **Body proportion anchor** — ViTPose keypoint-based loss with an attached confidence-shortfall gradient; synthetic CPU graph evidence does not certify useful real-checkpoint gradients, so the licensed dependency/runtime gate remains required.
- **Surface normal anchor** — Sapiens normal-map loss.
- **Body shape anchor** — HybrIK-based loss.
- **Qwen-Image 2.1 scope** — every anchor above also runs on Qwen-Image 2.1. The live losses decode the predicted x0 through the Qwen VAE under gradient, and that VAE tiles its 16× decode stack above 1 MP (and always under `low_vram`), where tiled decode cannot carry the gradient. Fail-closed preflight and admission guards therefore reject, per anchor: `low_vram`, anchor-active buckets above the 1 MP tile threshold (1024×1024 and below stays untiled), and RGBA decodes (4-channel pixels the perceptors cannot consume). Regularisation datasets never reach the differentiable decode and are exempt from the limit. Depth/normal preview-only runs decode without gradient and are exempt from the guards. The cross-VAE anchor keeps its own licensed local `ae.safetensors` checkpoint requirement on top.
- **Cross-VAE anchor** — perceptual loss through a frozen Flux 2 VAE encoder; requires a matching licensed local `ae.safetensors` checkpoint and remains unavailable when that backend is not present. Regularisation datasets never activate it.
- **Auto subject masking + region-weighted loss** — YOLO person detection + SegFormer semantics restrict anchor losses to the subject. With `subject_mask.subject_identity_dataset`, the solo-subject dataset's faces are averaged into an ArcFace reference and every image's faces are matched against it: multi-person images split the person mask into `subject_person` (the SAM-isolated matched person) and `others_person` (everyone else), with per-dataset `subject_person_loss_weight` / `others_person_loss_weight` overrides; a failed match leaves both regions empty so the weights no-op. Also exposed for Qwen-Image 2.1, where it acts as a plain loss mask (no differentiable decode involved).
- A **loss split resolver** and **loss watch** instrumentation manage how the anchor losses combine with the base flow-matching loss, and a **Perceptual Anchors UI panel** (with safe depth-config migration) exposes all of it in the GUI.

Extra dependencies live in `requirements_perceptual.txt` (a probe inventory, not an install path; the manager installs only what `manager/spec.py` selects).

Anchors are for image datasets: video items are rejected at the start of training when an image-only anchor is enabled. Perceptual-fork configs using `face_id.*` keys are translated into the matching sections by the config checker; conflicts are errors and unsupported fork settings produce warnings.

**Gradient-cosine diagnostics** — `train.gradient_cosine_log_every` (default `0` = off). On firing steps where the depth loss contributes a graph, logs `grad/norm/diffusion`, `grad/norm/depth` and `grad/cos/diff_depth` so you can see whether the depth anchor fights the base loss. Depth telemetry (`depth/loss_raw`, `depth/loss_applied`, `depth/ssi`, `depth/grad`) is logged at the computing step and shown by default in the UI Loss Graph.

### Perceptual noising

Noise injection on LoRA weights and/or gradients (`train.weight_noise` / `train.gradient_noise`) with UI controls. Zero-RMS parameters are preserved (skipped) so sparse/perceptual parameters are not corrupted. The `weight_noise` `sigma` default is `0.0125`.

### Per-image adaptive learning rate

`per_image_adaptive_lr` tracks each dataset image's loss trend across update windows, with logging, warmup windows (`per_image_adaptive_lr_warmup_windows`), resolution-aware adjustment scaling, and an observation-only `per_image_adaptive_lr_stats_only` mode. The default `train.per_image_adaptive_lr_mode: loss` applies the advertised sample weight to the joint visual/audio objective once; the experimental `lr` mode leaves loss terms unchanged and scales the whole successful optimizer update. Audio tuning is therefore also affected by dataset mix and `train.audio_loss_multiplier`; `num_repeats` changes sampling frequency and is not a loss multiplier.

### Rose optimizer

Stateless `rose` optimizer (`toolkit/optimizers/rose.py`), usable like any other optimizer in the config.

### Muon optimizer

`train.optimizer: muon` (`toolkit/optimizers/muon.py`). Uses `torch.optim.Muon` when every parameter is 2D and a vendored copy for the rest (biases, norms, conv factors); defaults are RMS-matched to AdamW so existing learning rates carry over. Classified for adaptive-LR scaling (`group_lr` / `step`) and grad-none masking, exposed in the SimpleJob optimizer dropdown, and whitelisted for identity isolation. When every parameter is 2D the update runs as BatchedMuon — the Newton-Schulz iterations batched over same-shaped matrices (port of Fizgig #221, v9.2.0), ≈13× faster than the per-matrix loop, which cost ~0.33 s of a MOSS batch-3 step on an RTX 5090; parity with `torch.optim.Muon` is regression-tested across nesterov / weight-decay / LR-adjust variants.

### CAME optimizer

`train.optimizer: came` (`toolkit/optimizers/came.py`, vendored from the official MIT implementation). Confidence-guided Adaptive Memory Efficient optimization — Adafactor's factored second-moment state (row + column vectors instead of full matrices) plus a confidence-guided step that divides by how unsteady the update has been. It runs at the learning rate it is given — group LR drives the step exactly as in AdamW, so adaptive LR and `per_image_adaptive_lr_mode: lr` apply — but, the inverse of Muon's guarantee above, **rates do not carry over 1:1**: where the update holds steady CAME's steps grow, running larger than AdamW's at the same rate. Start from Fizgig's evidence rather than AdamW rates (port of Fizgig #416, v9.9.0: every Style preset they ship moved to CAME at a fixed 5e-5 — on 8-image style sets Muon at 5e-5 learned no style in 50 epochs where CAME had it by epoch 10–20; Z-Image Base was their one CAME failure and kept Muon). Classified for adaptive-LR scaling (`group_lr` / `step`) and grad-none masking, exposed in the SimpleJob optimizer dropdown, and **not** whitelisted for identity isolation (which admits adamw / rose / muon only). `optimizer_params.eps` may be a scalar — the factory expands it to CAME's `(eps, 1e-16)` pair — or the `(eps_sq_grad, eps_instability)` 2-tuple itself; `lr` must be > 0 and the factory rejects a non-positive rate by name.

### Turbo preview LoRA (MiniMax-H3, Qwen-Image 2.1, MOSS-Image, Krea 2)

`model.preview_lora_path` (default off) and `model.preview_lora_strength` (default `1.0`). Sampling-only; never trained or saved. Path is a local file, a filename under `models/loras`, or `user/repo/file.safetensors`. Supported on `model.arch: minimax_h3`, `qwen_image_2`, `moss_image` and `krea2`; other archs are rejected at validation. Mutually exclusive with `model.inference_lora_path`. On MiniMax-H3 the Turbo LoRA's distilled 6-step grid owns every preview: configured `sample_steps` and explicit `sample.sigmas` both give way (one-time log; the H3 pipeline ignores `guidance_scale` by architecture, so nothing to force there). `model.preview_lora_schedule` accepts `auto` / `turbo` on H3 — both mean the turbo recipe, there being one preview family; `viggle` is refused (it previously validated but was never read for H3). On MOSS-Image the adapter wraps both the training DiT and the SFT preview DiT, guidance is forced to 1.0, and the schedule picks the adapter card's recipe: `dmd` (steps clamped to its 4–8 range), `sft4` (4 steps up to ~1 MP, 6 around 2.3 MP, 8 at 4 MP) or `c16` (a fixed 16-step pass). On Qwen-Image 2.1 the adapter is matched onto the transformer by shape (kohya / PEFT / diffusers / ComfyUI keys; diffusers-layout SwiGLU files are converted), guidance is forced to 1.0 (no CFG, logged), and the training scheduler is untouched. `model.preview_lora_schedule` picks the sampling recipe: `turbo` for Comfy-Org's Qwen-Image 2.1 Turbo LoRA (`Comfy-Org/Qwen-Image-2.1/loras/qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors`, the recommended one): the Turbo checkpoint's own 8 fixed sigmas, no dynamic shift, configured `sample_steps` ignored (logged); its q/k and text-input RMSNorm `.diff` deltas are applied while previews run and restored exactly afterwards. `viggle` for Viggle's turbo LoRA: 5-8+ step sigma grid with the resolution shift on top. The default `auto` matches the resolved file name plus the last two segments of the configured path (a hub path often names the recipe only in its repo segment); an explicit step count in the name wins over the `turbo` keyword. On Qwen-Image this picks `viggle` on a name hit, otherwise `turbo`; on MOSS-Image it resolves to `dmd` / `sft4` / `c16` the same way, defaulting unknown files to `dmd`. On Krea 2 the adapter has its own slot, so unlike `inference_lora_path` it can run beside `assistant_lora_path`. Guidance is forced to 1.0 (logged); `sample_steps`, `sample.sigmas` and the resolution shift stay as configured, so set the step count your file was distilled for. Krea 2 Turbo runs 8 steps at a fixed shift; `model.model_kwargs.schedule_mu: 1.15` reproduces that. The file must match the base: on Krea-2-Raw use a Raw-to-Turbo LoRA, not a 3 or 4 step LoRA made to load on top of Krea-2-Turbo. `preview_lora_schedule` accepts `auto` / `turbo`, which mean the same. Bias deltas (`.diff_b`) are applied, which `inference_lora_path` drops, so the two keys do not render identically on a file that has them.

### Qwen-Image 2.1 training adapter

`model.assistant_lora_path` on `qwen_image_2`: a frozen LoRA that is live at strength 1 for every training step, switched off for samples, and never part of the saved LoRA (it is a separate network, never merged into the int8 base). The UI defaults it to Fizgig's adapter (`ShootTheSound/Fizgig-Qwen-Image-2.1-Training-Adapter/fizgig_qwen_image_2.1_training_adapter.safetensors`, downloaded into `models/loras/training_adapters` on first use). Fizgig's A/B: plain 2.1 LoRAs collapse into texture or wobble partway through a run without any sign in the loss; with the adapter, likeness was 77 vs 56 without. Same file-layout matching as the preview LoRA; full-tensor `.diff` deltas in an adapter file are reported as skipped, not applied.

### H3 standalone voice (audio-only) datasets

On MiniMax-H3, `datasets[].do_audio: true` enumerates standalone `.wav` / `.mp3` / `.flac` / `.m4a` (and the rest of the global audio extensions) as voice items, not ACE-Step. Requires `datasets[].buckets: true`. Durations must decode to the 17n+5 frame grid at 24 fps and the audio-VAE hop alignment; the voice gate is content/geometry based, not a visual product minimum-duration rule. Audio-only loss uses `train.audio_loss_multiplier` (default `1.0`) and does not add a video term.

### H3/Krea admission and saved-job migration

Before loading weights or preparing caches, Python resolves every process and
dataset override through the side-effect-free admission contract:

```bash
python -m toolkit.admission path/to/job.yaml
```

The JSON result is `{valid, diagnostics, deferred, resolved}`. Each diagnostic
contains `rule_id`, `severity`, `fields`, plain-language `reason`, actionable
`remedy`, and `phase`; `deferred` entries are runtime-only checks, not a
validation pass. The CLI does not construct models/optimizers/accelerators,
decode or collate media, write caches, or launch jobs (it may inspect known
dataset paths read-only to identify possible audio files). The same interface
is available to API/UI callers as
`toolkit.admission.collect_admission_diagnostics(config, source="api")`.
H3 rejects legacy accumulation, mean-flow, fused multi-backward windows,
target-builder collisions, image-only auxiliary overrides, unsupported clocks
or Fast/VSA controls, and self-D-OPSD voice targets. H3 audio itself is not
blanket-blocked: known files still receive the bucket, duration, silence, and
hop-alignment final checks.

Existing saved jobs remain editable, but imported, cloned, queued, direct-CLI,
and worker launches must revalidate the current configuration before saving or
changing queue/running state. Old jobs using
`gradient_accumulation_steps != 1`, `mean_flow`, unsupported H3 auxiliaries,
or fused multi-backward settings require an explicit config edit; admission
never silently translates, removes, or downgrades those fields. A scrubbed
accepted character recipe is maintained at
`testing/fixtures/admission/accepted_h3_character.yaml`.

### Automagic v4 optimizer runtime

`train.optimizer: automagic4` defaults to fused-backward updates. Admission and
runtime validation reject multi-backward configurations: modern accumulation
above 1, legacy accumulation other than 1, single-item batching, and mean-flow.
The default `max_grad_norm: 1.0` cannot clip those completed backward updates;
admission warns unless clipping is explicitly disabled with `max_grad_norm: 0`.
Set `optimizer_params: {fused: false}` for step-time updates that support normal
accumulation and trainer clipping. Independent legacy-accumulation and
model-specific mean-flow admission restrictions still apply.

Both modes support runtime final-update scaling, including weight decay, but
not active-parameter masks or modality block routing. The first update measures
sensitivity without moving weights; subsequent updates use the live
`state["lr"]`, not the parameter-group LR. V4 remains group-pooled: automatic
module-family tagging is reserved for v3 until v4 supplies family-pool votes.
Identity isolation remains restricted to AdamW/Rose.

### Release capability contract (Krea/H3 remediation)

This fork's Krea/H3 admission and training behavior is evidence-scoped. A CPU regression result does not certify a real checkpoint, GPU precision path, or visual/audio quality. The following labels are intentional:

- **Verified CPU contract** means the production consumer and an independent CPU oracle were exercised. It does not imply model-weight usefulness.
- **Temporary gate** means a known-broken or unproven path is rejected until its production acceptance evidence exists.
- **Experimental / uncertified** means the path is retained for controlled experiments, but this fork has no release-quality tolerance or multi-rank proof for it. Uncertified is not proof of corruption.

For joint H3 training, the fixed sample-weight contract is

```text
L = (1/B) * sum_i w_i * [visual_i + audio_loss_multiplier * audio_present_i * audio_i]
```

`visual_i` and `audio_i` are means over each item's own target elements. Standalone voice omits `visual_i`; an absent soundtrack contributes no audio term but remains in the overall `B` denominator. `audio_present` is a data fact, `do_audio` is supervision policy, and encoded silence is context. `num_repeats` changes sampling frequency and is not a replacement for `w_i` or `audio_loss_multiplier`. This is the F11 visual-only-to-joint/voice semantics cutover; prior visual-only adaptive-weight A/B results are not joint-objective evidence.

For the current flow wrappers, `sigma` is resolved in FP32 from the actual interpolation (`sigma = timestep / 1000` for the toolkit wrapper), `x_sigma = (1 - sigma) * x0 + sigma * epsilon`, and the noise-clean velocity target is `epsilon - x0`. H3 keeps its native time/sign conversion inside the H3 wrapper; the official scheduler/inference grid is a semantic reference, not a drop-in replacement for toolkit training targets. The unaugmented DDPM velocity conversion remains rejected for Krea/H3 until a model-specific contract is proven.

H3 latent and condition caches use versioned, provenance-bearing identities. The repaired cache namespace includes `latent_space_version=minimax_h3_v2` and latent provenance version `2`, while reference-video conditions use `recipe_namespace=h3_ref_video_condition_v4`; identities also include source-content fingerprint, model/VAE/checkpoint identity, transform/control/audio recipe, encoder identity, and target geometry where applicable. H3 condition keyframes use the dedicated CPU seed-42 posterior sample plus fp16-to-fp32 roundtrip before normalization; target posterior sampling remains a separate semantic and is intentionally fixed when it is cached. Cache fixes invalidate changed representations only: old entries are left in place and are not considered valid solely because shapes match; unrelated user caches are not deleted.

Krea guidance is **RAW training recommended / Turbo inference recommended**. Turbo training-adapter and edit roles are fork-specific warnings, not official equivalence claims. Krea full-tune preview/edit CFG, source-target, and CFG-Zero paths remain temporary-gated until real production acceptance evidence; adapter-only CPU state tests do not prove preview quality. H3 audio has precise 24-fps/32-kHz/stereo and 17n+5 frame/hop gates; it is not blanket-blocked, but non-grid durations, missing cached audio, and unsupported standalone-voice combinations remain scoped gates.

Quantized-base loading, FP32 islands, low-precision/AMP, offload, compile, sparse/VSA/TREAD, and distributed modes retain their current experimental labels unless the release report names an exercised tolerance. CPU arithmetic/lifecycle and static/cache contracts always run; the tiny CUDA continuation regression runs only when CUDA is available. It is not a blanket GPU claim. Distributed synchronization, rank-state resume, and exact replay outside controlled `num_workers=0` are **experimental / uncertified**.

`train.resume_mode` is `auto` by default. Fresh outputs start normally. Existing outputs require a complete matching raw `training_state.pt`; inference-only or legacy files require an explicit `weights_only` choice.

- `auto` selects exact replay when both the saved checkpoint and runtime meet the deterministic scope; otherwise it uses single-process continuation.
- `continue` restores raw parameters, optimizer, scheduler, EMA/count, lifecycle counters, watcher state, and global RNG. GPU, buckets, workers, accumulation, and compile do not imply exact data replay: loader traversal, prefetch, worker RNG, and augmentation ordering restart.
- `exact` also restores data order. Its admitted scope remains CPU, single-process, `num_workers: 0`, no buckets, accumulation 1, and compile off.
- `weights_only` loads selected weights and starts at step zero with fresh optimizer/scheduler/EMA/counters/RNG/order. Inference metadata does not restore training clocks. It is refused when the destination folder already contains raw `training_state.pt`; use a new output folder so the previous trajectory remains recoverable.

Recipe identity excludes `resume_mode` and the stop/retention settings `train.steps`, `save.save_every` and `save.max_step_saves_to_keep`, so a finished or interrupted run can be extended by raising `train.steps`; states saved before this change carry the old digest, are still accepted, and migrate on the next save. Every other configuration or dataset-membership mismatch fails closed. `auto`, `continue`, and `exact` reject `merge_network_on_save` because a merged export cannot reconstruct the original base. Serialized config and visible GPU count do not establish rank count: the accelerator process count is checked at runtime, and distributed raw state cannot continue. Raw restoration never pairs optimizer state with an inference/EMA export.

Earlier remediation verification (2026-10-04, before the stabilization repairs below): 321 scoped Python cases and 9 UI policy cases passed; UI/extension typechecks and Ruff's syntax/undefined-name checks passed. The committed CPU raw-checkpoint regression covers update 3 through update 6. Isolated production API handlers rejected invalid YAML, incompatible configs, spoofed job metadata, and invalid stored start/queue requests before database mutation.

Earlier deployment checks were separate: the already-running GUI returned HTTP 404 for the new `/api/admission` route. No live service was restarted. An isolated GUI/database later exercised Simple-view correction, raw syntax rejection/recovery, named voice-bucket repair, persistence, and stored-job/queue admission; that session is not a committed regression. Deployment of the changed sources and real Krea/H3 checkpoint acceptance remain unverified. Source checks and tiny-model regressions are not release approval for those capabilities.

#### Review repairs (2026-10-04)

- Latent checkpoint identity is prepared once per model, sharing duplicate checkpoint fingerprints. DTOs do not hash model files for disabled caches.
- JSON long/short captions remain authoritative over sidecars/defaults with text caching on or off. Caption edits refresh synchronous producers or travel as pending items from persistent workers to the owning parent dataset; the same media item is repaired before training. Encoder state is restored on success, no-op, and failure. Prompt-embedding files publish atomically.
- Nonbucket subject masks reproduce scale, center crop (including odd-offset rounding), and final resolution resize. Active random crops remain rejected because their sampled geometry is not represented in mask preprocessing.
- Actual Krea prediction establishes CFG adapter row order independently of text-fusion token expansion; checkpoint recomputation restores that semantic context. LyCORIS retains early inactive initialization.
- Admission and launch share Python resolution: explicit `AI_TOOLKIT_PYTHON` is authoritative, followed by installed embedded, `.venv`, `venv`, and system candidates. JSON admission imports no training/Hugging Face stack; dataset audio discovery is bounded, with unresolved content checks deferred to runtime.
- Queue start validates queued rows only. Canonical admission rejection or unavailability at worker launch persists a readable job error with no PID instead of leaving the job queued.
- Reference-video recipe `v4` corrects decoded RGB layout to `B,C,T,H,W`; prior recipe entries are not reused or deleted. Memory/disk parity now has numerical RGB/time-axis coverage, not only shape checks.

Review verification: **342 scoped Python cases passed, 2 skipped; 14 UI cases passed**. Worker/UI/extension typechecks and scoped Ruff syntax/undefined-name checks passed. A real randomly initialized tiny Krea DiT with checkpointing and strengths `[1,3]` matched independent predictions (maximum error `2.98e-7`) and adapter gradients (`1.12e-8`), with frozen base weights unchanged. A spawned persistent worker repaired 18 edited-caption items within the same iterator and preserved all 20 original items. A physical temporary video exercised 400 warmed reference-cache lookups with zero additional hashes, video opens, or CPU condition encodes, plus exact reverse-order disk reload. Cold JSON CLI admission passed accepted/rejected canonical recipes with optional imports denied. Real LyCORIS construction and inactive/active adapter gradients passed on CPU.

F25's production shortfall sign was already correct; a live heatmap-confidence descent regression now verifies increased confidence and reduced shortfall. These CPU checks do not certify pretrained ViTPose usefulness, actual Krea/H3 weights, GPU/compile/distributed behavior, or the deployed GUI. No running training/service or live dataset/cache/checkpoint/output was changed.

#### Stabilization repairs

- Configuration repairs are named, rule-specific actions. Enabling voice buckets or changing the loss to MSE preserves dataset/model identities; unknown diagnostics do not offer generic field deletion.
- Simple and Advanced editors revalidate current edits. Candidate-bound request generations discard stale responses; pending, unavailable, rejected, and runtime-pending validation are distinct.
- Unconditional image pairs retain their dataset transform; multimodal datasets classify each audio file independently. Full-media fingerprints are skipped without a consuming cache and shared across repeats/flips within a preparation, while fresh preparations and explicit re-keying observe media edits.
- Gradient noise reaches the optimizer after clipping. Interval/manual saves wait for complete update boundaries and record the next consumed-input cursor.

Verification: the committed resume, admission, and failed-update checkpoint regressions passed, including the GPU-conditional CUDA test when CUDA is available. `testing/test_resume.py` continues default `auto` from interval cursor 3 through update/cursor 6 on a real CUDA linear model and CUDA training tensors, with zero parameter, momentum, scheduler, and EMA error against an uninterrupted constant-input run. Constant inputs isolate trajectory restoration; the test also asserts traversal restarts, so it does not certify deterministic loader replay. `weights_only` can save a fresh trajectory repeatedly and refuses to replace an existing raw file. These checks do not certify real Krea/H3 checkpoint quality, distributed execution, or arbitrary GPU/compiled recipes.

#### Dataset cache cleanup

Cache invalidation leaves old entries on disk. Cleanup is never automatic.
Stop jobs using the selected dataset before applying a cleanup preview:

```bash
python -m toolkit.cache_cleanup path/to/dataset
python -m toolkit.cache_cleanup path/to/dataset --apply PREVIEW_TOKEN
```

The first command lists files, total bytes, and a token without deleting anything.
The second requires the exact token from an unchanged preview. The default selection
is latent and text caches; use repeated `--cache` options to select other supported
cache types. Only `.safetensors` files inside recognized dataset cache directories
are selected. Media, checkpoints outside those directories, unknown files, symbolic
links, and junctions are not deleted. Selected current and old entries are both
removed and will regenerate; this command does not classify entries as obsolete.

UI validation: run `npm run typecheck` from `ui/`; it checks both the worker and Next.js TypeScript configurations without emitting files or starting services. The worker uses different compiler settings, so checking only `tsconfig.json` does not cover the first stage of `npm run build`.

Pinned references used for this release ledger:

- Official [Krea repository revision `db3984fbc6e13b34c0064990fc2d95ac64d00058`](https://github.com/krea-ai/krea-2/commit/db3984fbc6e13b34c0064990fc2d95ac64d00058).
- Official [MiniMax H3 revision `d21241f0a4b3acbb34c97dae47fa417b7065e438`](https://github.com/MiniMax-AI/MiniMax-H3/commit/d21241f0a4b3acbb34c97dae47fa417b7065e438) and [checkpoint metadata revision `42ed227ee7df40d41602854ae760620d6eb651fe`](https://huggingface.co/MiniMaxAI/MiniMax-H3/commit/42ed227ee7df40d41602854ae760620d6eb651fe).
- [Diffusers H3 scheduler revision `8b33bfc04b6b5e8bb58a58e55f68746c1bbee4cd`](https://github.com/huggingface/diffusers/commit/8b33bfc04b6b5e8bb58a58e55f68746c1bbee4cd).


### OpenAI-compatible captioning

The remote captioner sends images or sampled video frames, not audio. Use
visual-only prompts; sound and dialogue cannot be inferred from these inputs.
Base URLs and full `/chat/completions` URLs preserve query parameters and
fragments. An explicit root-level `/chat/completions` uses `/models` for model
discovery; a bare host defaults to `/v1`.

Stopping saves completed captions without waiting for in-flight HTTP requests.
Unfinished requests run only in daemon threads and do not hold the process open.
Transport errors, body-read/JSON failures, and retryable HTTP responses use
`caption.max_retries`. Exhausted connection or timeout retries, and HTTP
401/403/404 responses, abort the job rather than repeat an endpoint-wide failure
for every file. The first request still uses `caption.request_timeout` (default
300 seconds); lower it to detect an unresponsive endpoint sooner.

### MiniMax-H3 findings ported from musubi-tuner

Measured behaviour from [kohya-ss/musubi-tuner](https://github.com/kohya-ss/musubi-tuner)'s H3 docs (`minimax_h3*.md`), checked against this fork. These change default behaviour on every H3 run:

- **Base-sigma thresholds** — H3 sigma thresholds are in the pre-shift *base* space (1 = pure noise), as in musubi. `timesteps / 1000` is the post-shift-12 video sigma, so `train.guidance_loss_sigma_min: 0.15` used to gate base ~0.0145 (~1.5% of steps); it now gates base 0.15 (= video sigma ~0.68, the intended ~15%). The `guidance/base_sigma` and `teacher/base_sigma` logs are base sigma too. Other models keep `timesteps / 1000`.
- **Encoded silence** — clips without a soundtrack, `do_audio: false` datasets and image items ride with the audio VAE's encoding of silence instead of zero latents (a zero latent decodes to broadband noise at ~-26 dBFS). Its noise is shared across passes, so guidance/teacher probes see the student's audio rows. Video-only training that keeps real audio as context: `do_audio: true` + `train.audio_loss_multiplier: 0`.
- **fp32 VAE encoding** — training targets, keyframes and references encode with the video VAE encoder upcast to fp32 (the fp16 Comfy repack left outliers up to ~0.4 on a latent std of ~1). `latent_space_version` is now `minimax_h3_v2`, so H3 latent and reference-video caches rebuild once; `model.model_kwargs.vae_encode_fp32: false` keeps fp16 encodes and the existing v1 caches.
- **Samples keep the LoRA live on quantized bases** — training samples used to merge the LoRA into the base for speed. On a quantized base (H3's ConvRot int8, any ostris / torchao / quanto layer) that re-quantizes: measured on convrot8, a LoRA with delta rms 0.2% of the weights kept 0% of its effect in samples (1% kept 79%), and merge-out walked the frozen base 0.02–0.3% per sample cycle. Samples now run the LoRA as a live branch there (musubi's `--lora_runtime_attach`); plain bases still merge.

### Other additions

- **Samples identity evaluation (fork-only)** — an "Identity…" panel on the Samples screen scores every sample face against reference faces with two independent models (ArcFace via insightface `buffalo_l`, SFace via OpenCV DNN), showing raw cosines, per-step medians with the reference LOO band, worst-first sorting and a rank-based model-disagreement flag. It also compares checkpoints: per-checkpoint identity reports with a retention graph, drift warnings, multi-person identity-leakage detection, and subject-absent / trigger-adherence verdicts (leaked / borderline / clean). Runs in its own worker process with an auto/CPU policy that never competes with training; multi-face references require an explicit face pick. Model weights are user-supplied and never bundled or auto-downloaded — `buffalo_l` is non-commercial (InsightFace terms); SFace (Apache-2.0) / YuNet (MIT) in `models/face/` are the permissive SFace-only mode. See `docs/identity_eval.md`.
- **CLI likeness eval with a selectable judge (`scripts/arcface_likeness_eval.py`)** — scores generated images against a reference folder: prints the ref×ref cosine band, per-face mean/max similarities with subject/other tagging for multi-person images, and a band-relative verdict; `--out-csv` tables carry an `embedder` column because scores from different embedders are never comparable. `--embedder arcface` (insightface `buffalo_l`, default) or `--embedder adaface` — CVLface's AdaFace ViT-Base (512-d, 5-point-aligned 112×112, mirror-averaged), pure-torch in `scripts/face_embedders.py`; its weights (`minchul/cvlface_adaface_vit_base_webface4m`, non-commercial research) are sha256-pinned and auto-download once to `models/face/`. Detection is `buffalo_l` for both (detection-only in adaface mode); embeddings are unit-tested in `testing/test_face_embedders.py`. AdaFace was adopted as the primary checkpoint-selection judge after a retrospective A/B on closed bake-offs: it picked the human-shipped checkpoint on both solo-mean and best-frame where ArcFace's best-frame went elsewhere, without manufacturing separation on known ties. Fix shipped with it: the script historically fed RGB to insightface, which expects BGR (~9% same/impostor separation lost — the same channel swap `docs/identity_eval.md` documents for the legacy eval scripts), so its numbers produced before this fix are not comparable to current output; detection now receives BGR while embeddings keep the RGB buffer.
- MOSS-Image: `timestep_type: trunc_logit_normal` ports MOSS-Image's final pretraining sigma draw (truncated logit-normal + uniform mixture, median sigma ~0.78, after Fizgig's reference implementation); the MOSS-Image UI presets select it, parameters overridable via `train.timestep_logit_loc` / `_logit_scale` / `_sigma_cutoff` / `_uniform_frac`. Fresh-install defaults follow Fizgig's tested v8.6.1 comparison: the LoRA trains all 42 DiT blocks in T2I variants (edit variants keep the exclusion), the text adapter stays out of the LoRA, Base is listed ahead of SFT, and the VAE prefers the vendor small decoder.
- MOSS-Image: `model.preview_checkpoint: 'sft' | 'both'` (moss_image only) trains on Base and renders sample rounds on the SFT DiT parked on CPU, using a frozen clone of the training LoRA at its current EMA-window weights; `'both'` adds `SFT_`-prefixed twins of the Base previews, shown alongside them on the preview screen. Training weights, saves and the trajectory are untouched. LoKr and DoRA networks are supported: the clone is built from the trainer's recorded constructor kwargs so filters, naming and full-layer rules match, module sets are checked equal, and weights copy GPU to GPU. `preview_checkpoint_path` selects an explicit DiT file (bf16 or ComfyUI int8-convrot `.safetensors`; unset = the SFT checkpoint through the normal resolver) and `preview_checkpoint_qtype` (default `convrot8`) its precision — a bf16 file is quantized on load, and `null` keeps full precision.
- MOSS-Image: masked attention (a batch's padded captions) tries the cuDNN SDP backend first — with a mask, PyTorch's default choice falls back to its slow memory-efficient kernel, while cuDNN takes the mask at almost no extra cost; unmasked attention keeps PyTorch's default (flash). `model_kwargs.text_len_pad_multiple` (default `0` = off) rounds a ragged batch's text span up to a multiple of that many tokens (16 is the tested value) so cuDNN plans only a few shapes.
- Identity isolation accepts MOSS-Image-Base as its RAW-role base alongside the Krea 2 variants.
- `inference_lora_path` for Flux and Krea 2 — load a separate LoRA for turbo sampling during training samples (other archs: use `preview_lora_path`; Krea 2 takes either). `assistant_lora_path` is limited to Flux, MiniMax-H3 (incl. Ref2VA and VSA), Qwen-Image 2.1, Z-Image (incl. L2P), Ming-Image and Krea 2.
- A preview that runs out of GPU memory no longer ends the run: previews turn off for the rest of it (logged) and training continues after cleanup. Failed previews restore raw training weights from under EMA, assistant/inference adapter state, temporary network merges, device placement and sampling hooks. A state-restoration failure aborts instead of continuing with potentially corrupted weights, including during raw-weight previews.
- Preview configuration and generation preserve the training Python RNG, including `seed: -1`, first samples and failures; generation also preserves the Torch RNG. Changing preview prompt count does not shift subsequent training RNG draws.
- Training-step OOM recovery discards pending display-only scalar metrics, identity/depth/body-shape/diffusion timestep bins and step diagnostics before the next telemetry flush. Loss computation is unchanged.
- UI: the sample comparison dialog can load another job and align panes by training step; a missing step stays empty. The Samples tab is a step-ordered matrix (see `ui/README.md`).
- A training step whose loss is NaN or infinite is skipped before it reaches the weights, and the log names its files; the fourth in a row stops the run. Multi-GPU (multi-process) runs still stop on the first one.
- Public Hugging Face downloads in caption and recaption jobs also survive an expired saved login: a refused request is tried once more without it. Gated and private repos still need `hf auth login`.
- UI: the dataset page has an "N without a caption" filter showing only files whose caption (for the selected caption type) is missing, empty or whitespace. A file you caption stays in view until the next scan.
- UI: a "Stop After Save" action on a running job saves a fully resumable checkpoint at the next step end and then shuts down gracefully.
- `train.max_grad_norm <= 0` disables gradient clipping (it previously zeroed every gradient).
- UI settings **offline mode** — starts jobs with `HF_HUB_OFFLINE=1`.
- Telemetry is off by default: onnxruntime (its Linux builds from 1.29 send a device ID and machine details to Microsoft unless told not to) and Hugging Face usage reporting are disabled at import via `ORT_DISABLE_TELEMETRY=1` / `HF_HUB_DISABLE_TELEMETRY=1` (`os.environ.setdefault` — an existing value always wins). Mirrors Fizgig v9.2.0.
- Env-gated CUDA memory diagnostics (`KREA2_MEM_DIAG`) in the SD trainer.
- Fix: timer no longer divides by zero on empty buckets after OOM recovery.
- Fix: a sampling exception no longer leaves `assistant_lora` / `inference_lora` permanently disabled — restore runs in `finally`. Affects Flux, Krea2, z_image, wan22, and H3.
- Fix: prior predictions no longer replace the embeds they are given with the batch's cached caption embeds (a re-indent had pulled that block out of the ClipVision/embedding branch). From 2026-09-09 until this fix the H3 D-OPSD teacher ran on the student's plain caption embeds, and DOP / blank-prompt preservation priors used the training caption.
- Fix: a failure while building the sample pipeline now still restores the training RNG and device state and merges the network back out.
- Test infrastructure: unit tests in `testing/` plus a real-data integration harness in `testing/integration/` (perceptual noising QA, depth consistency, gradient-contract probes).

### Experimental

Default-off. Fail-closed at startup when the optimizer cannot honor the requested mode.

- **Per-image adaptive LR `lr` mode** — `train.per_image_adaptive_lr_mode: lr` (default `loss`). Requires `train.per_image_adaptive_lr: true`. In `loss` mode the effective objective is `(1/B) * sum_i w_i * [visual_i + audio_loss_multiplier * audio_present_i * audio_i]`; standalone voice omits `visual_i`, absent soundtrack rows remain in the overall `B` denominator, and zero-weight rows are excluded before sensitive arithmetic. In `lr` mode every loss component remains unscaled and the optimizer's applied update for the whole successful window is scaled instead. Requires an optimizer that `supports_step_scale`. Discrete watcher multipliers are not min/max LR bounds. On optimizers that normalise by a gradient-range statistic (Rose), a uniform loss scale cancels. Older visual-only adaptive-weight A/B results are pre-cutover evidence and must not be compared as joint/voice results.
- **H3 modality block routing** — `train.modality_block_routing` with optional `photo_blocks`, `clip_blocks`, `voice_blocks`. Default off; a blank/omitted key leaves that modality unrestricted. Spec is a range list such as `"3-12, 14-15, 22,27,31-33"`, parsed against `len(transformer.blocks)`. H3 LoRA/LoKr only. Requires an optimizer that `supports_active_param_mask` (Automagic3 is rejected). Mixed-modality windows are left unrestricted (every block trains); refiners and non-trunk adapters stay active. Measured A/B at rank-16 / 2000-step character-LoRA scale: no measurable quality benefit (interference protection only, no speed gain) — keep off for that recipe. That A/B measured the mask as built: the full backward still runs (masked gradients are computed, then dropped) and the token refiner keeps training. It is not a test of a block window with the refiner frozen; for that, see `network.train_blocks` below.
- **Block window (`network.train_blocks`, H3 and Qwen-Image 2.1)** — LoRA on a range of trunk blocks and nothing else, e.g. `"20-49"`. The token refiner, `final_layer`, and blocks outside the range get no adapter, so nothing before the first selected block is trainable and autograd stops there (Fizgig measured ~23% faster steps on int8 for its 20-49 recipe). Applies to every item type (photos, clips, voice). On `qwen_image_2` the window is over `transformer_blocks`, and `train_blocks: identity` is blocks 10-14: Fizgig's profiling of character LoRAs found the likeness lives there, and training only them ("Fast Identity Mode", their preset: rank 8, adaptive LR 2e-4..4e-4, 0.25 MP) is ~1.5x faster per step with close to full-model likeness and the base model's look left more intact. LoRA/LoKr only; mutually exclusive with `network_kwargs.only_if_contains`; `ignore_if_contains` still applies. Verified at network build by module ownership (fails if any adapter sits outside the window or a selected block got none). Refused while the text encoder or an embedding trains (text rows pass through every block). Uncompiled runs also check on the first training forward that the block before the window needs no grad; compiled runs skip that runtime check. After Fizgig's "Default" training mode.
- **Clip Target Megapixels (`datasets[].clip_megapixels`)** — video items bucket to their own pixel budget (e.g. `0.25`) while photos keep the dataset `resolution`, so a mixed photo+clip set trains stills sharp and clips cheap in one dataset. The clip budget is an area budget (0.25 MP = 250k px, aspect preserved, model bucket divisibility respected) applied at the single sizing point, so disk caches and training agree by construction; changing it re-keys affected clip cache identities. `null`/unset = clips use `resolution` like everything else. After Fizgig v6.7.0's Clip Target Megapixels.
- **Low-noise share (`train.low_noise_share`)** — fraction of training draws below sigma 0.5, e.g. `0.6`. Solves the static shift that puts exactly that share of the training grid below 0.5 and uses it for the training draw only; the model's configured shift (12 on H3), sampling and previews are unchanged. H3's own draw puts ~6.6% of steps below 0.5 (and never goes below sigma ~0.126); `0.6` is Fizgig's "Likeness and Style". On H3 the share is the *video* share: audio rows keep the model's fixed video→audio pairing (`remap_sigma` from shift 12, the pairing inference uses at every step), so audio lands cleaner — `0.6` puts ~86% of audio draws below 0.5 (default ~24%). Remapping from the training shift instead would pair clean video with noisy audio, a combination inference never produces; Fizgig trains the same way. Both shares are logged at startup. Requires `noise_scheduler: flowmatch`, `timestep_type: shift`, a static-shift scheduler, `content_or_style: balanced`, full denoising range, and `first_timestep_chance: 0`; anything else fails at startup. The startup log prints the solved shift and sigma range.
- **Category stop (`train.category_stop`)** — `photo_step` / `clip_step` / `voice_step` retire that category once the training step reaches it; blank = never. `mode: anchor` (default) keeps training it at 0.1× the optimizer's applied update (requires `supports_step_scale`); `mode: stop` skips its batches before the forward pass. Requires `batch_size: 1` (train-level and any `datasets[].batch_size`, which overrides it when buckets are on) and no gradient accumulation (one category per update). `mode` must be a string: an unquoted YAML `off` loads as a boolean and is refused, not read as anchor. Regularisation items (`is_reg`) never count toward a category, so they are neither scaled nor skipped. Anchor mode needs a trainer that opens the optimizer runtime window (`diffusion_trainer` does) and is refused otherwise. Step-based, so it holds across resume. After Fizgig's per-category stop epoch.
- **EMA warmup (`train.ema_config.warmup`)** — ramps the EMA decay in as `min(ema_decay, (1+n)/(10+n))`, where `n` is the completed successful optimizer-update count. Scheduler, EMA and this count advance only after a real optimizer update; empty, OOM-discarded and AMP-skipped windows do not advance it. Raw resumable checkpoints must restore the matched `completed_update_id`, EMA shadow/count, optimizer/scheduler, RNG and data-order state atomically. An inference/export file is a weights-only warm start and does not resume that trajectory. Exact replay is only claimed for controlled deterministic input order (first acceptance scope: `num_workers=0`); multiworker, distributed and nondeterministic paths remain uncertified.
- **H3 TREAD token routing** — training-only clip-step token skip (Krause et al., [arXiv 2501.04765](https://arxiv.org/abs/2501.04765)). H3-only (`model.arch: minimax_h3*`; VSA / `gate_compress` is rejected at bind). Default off. Clip steps with batch size 1 and more than one latent video frame skip a random `tread_ratio` of *target* video tokens around blocks `[tread_start, tread_end)` and keep `1 - tread_ratio`; skipped rows rejoin in their start-block state. Text, condition, and audio rows stay. Stills, inference, and `batch_size != 1` never route. Bind rejects a post-rejoin tail shorter than 3 blocks (`tread_end` 47 on a 50-block trunk is the Fizgig prior). No UI until a config-file experiment passes the speed gate.
- **H3 D-OPSD other-photo / identity-first** — extends existing `model.model_kwargs.dopsd` (self-reference: one ref2va DiT, two forwards). Default-off. `dopsd_ref_mode: other` pairs each still with a different photo in the same folder (never itself, never its own flip, never another folder); clips and voice sit out. `dopsd_identity_first` is teacher-only at 1/3 LR for `dopsd_identity_first_steps` optimizer updates (`-1` → 650), then drops the teacher (one forward, full LR). Other-photo requires `train.batch_size: 1`. Identity-first requires an optimizer that `supports_step_scale`. No second teacher model. A/B tested and not adopted for the character-LoRA recipe; kept for further experimentation. No UI until a config-file experiment. (Those A/Bs predate the prior-embeds fix above: the teacher saw the plain caption, so they are worth re-running.)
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



## Supported Models

### Image
- [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) (FLUX.1)
- [black-forest-labs/FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) (FLUX.2)
- [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) (FLUX.2-klein-base-4B)
- [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) (FLUX.2-klein-base-9B)
- [black-forest-labs/flux-3-image-klein-base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) (FLUX.3 Image Klein)
- [ostris/Flex.1-alpha](https://huggingface.co/ostris/Flex.1-alpha) (Flex.1)
- [ostris/Flex.2-preview](https://huggingface.co/ostris/Flex.2-preview) (Flex.2)
- [lodestones/Chroma1-Base](https://huggingface.co/lodestones/Chroma1-Base) (Chroma)
- [Alpha-VLLM/Lumina-Image-2.0](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0) (Lumina2)
- [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) (Qwen-Image)
- [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) (Qwen-Image-2512)
- [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (Qwen-Image-2.1)
- [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (Qwen-Image-2.1 Turbo)
- [HiDream-ai/HiDream-I1-Full](https://huggingface.co/HiDream-ai/HiDream-I1-Full) (HiDream I1)
- [OmniGen2/OmniGen2](https://huggingface.co/OmniGen2/OmniGen2) (OmniGen2)
- [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (Z-Image Turbo)
- [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) (Z-Image)
- [ostris/Z-Image-De-Turbo](https://huggingface.co/ostris/Z-Image-De-Turbo) (Z-Image De-Turbo)
- [zhen-nan/L2P](https://huggingface.co/zhen-nan/L2P) (Z-Image L2P)
- [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (SDXL)
- [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) (SD 1.5)
- [baidu/ERNIE-Image](https://huggingface.co/baidu/ERNIE-Image) (ERNIE-Image)
- [NucleusAI/Nucleus-Image](https://huggingface.co/NucleusAI/Nucleus-Image) (Nucleus-Image)
- [Boogu/Boogu-Image-0.1-Base](https://huggingface.co/Boogu/Boogu-Image-0.1-Base) (Boogu Image 0.1)
- [HiDream-ai/HiDream-O1-Image](https://huggingface.co/HiDream-ai/HiDream-O1-Image) (HiDream O1)
- [ideogram-ai/ideogram-4-fp8](https://huggingface.co/ideogram-ai/ideogram-4-fp8) (Ideogram 4 FP8)
- [Photoroom/prxpixel-t2i](https://huggingface.co/Photoroom/prxpixel-t2i) (PRXPixel)
- [speridlabs/iris-3b](https://huggingface.co/speridlabs/iris-3b) (Iris-3B)
- [circlestone-labs/Anima-Base-v1.0-Diffusers](https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers) (Anima)
- [krea/Krea-2-Raw](https://huggingface.co/krea/Krea-2-Raw) (Krea 2)
- [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) (Krea 2 Turbo)
- [inclusionAI/Ming-Image-0.1-Design](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design) (Ming-Image 0.1 Design)
- [microsoft/Mage-Flow-Base](https://huggingface.co/microsoft/Mage-Flow-Base) (Mage-Flow)
- [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) (MOSS-Image SFT)
- [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) (MOSS-Image Base)
- [briaai/Fibo-2.0-dev](https://huggingface.co/briaai/Fibo-2.0-dev) (Fibo 2.0 Dev)

### Instruction / Edit
- [black-forest-labs/FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) (FLUX.1-Kontext-dev)
- [Qwen/Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) (Qwen-Image-Edit)
- [Qwen/Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) (Qwen-Image-Edit-2509)
- [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) (Qwen-Image-Edit-2511)
- [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (Qwen-Image-2.1) - one model for both; it edits when your dataset has control images
- [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (Qwen-Image-2.1 Turbo) - same, with the 8-step turbo weights
- [HiDream-ai/HiDream-E1-1](https://huggingface.co/HiDream-ai/HiDream-E1-1) (HiDream E1)
- [Boogu/Boogu-Image-0.1-Edit](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit) (Boogu Image Edit)
- [krea/Krea-2-Raw](https://huggingface.co/krea/Krea-2-Raw) (Krea 2 Edit Training)
- [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) (Krea 2 Turbo Edit Training)
- [microsoft/Mage-Flow-Edit-Base](https://huggingface.co/microsoft/Mage-Flow-Edit-Base) (Mage-Flow Edit)
- [PrunaAI/P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image) (P-H3-Image) - text-to-image and editing with up to 8 reference images; it edits when your dataset has control images
- [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) (MiniMax-H3-Image) - text-to-image and editing with reference images; it edits when your dataset has control images

#### Edit and Omni training notes

- FastH3 Omni (`model.arch: minimax_h3_omni`) accepts its training adapter through `assistant_lora_path` and supports Ref2VA D-OPSD training through `model.model_kwargs.dopsd`.
- Fibo 2.0 edit training supports multiple samples with `train.do_cfg`: each sample's encoded reference latents condition both CFG branches. Preview negative prompts remain text-only, with or without `train.cache_text_embeddings`; reference latents still condition both branches.

### Video
- [Wan-AI/Wan2.1-T2V-1.3B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) (Wan 2.1 1.3B)
- [Wan-AI/Wan2.1-I2V-14B-480P-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers) (Wan 2.1 I2V 14B-480P)
- [Wan-AI/Wan2.1-I2V-14B-720P-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P-Diffusers) (Wan 2.1 I2V 14B-720P)
- [Wan-AI/Wan2.1-T2V-14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers) (Wan 2.1 14B)
- [Wan-AI/Wan2.2-T2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) (Wan 2.2 14B)
- [Wan-AI/Wan2.2-I2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) (Wan 2.2 I2V 14B)
- [Wan-AI/Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) (Wan 2.2 TI2V 5B)
- [Lightricks/LTX-2](https://huggingface.co/Lightricks/LTX-2) (LTX-2)
- [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) (LTX-2.3)
- [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) (LTX-2.5)
- [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) (MiniMaxAI/MiniMax-H3)
- [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) (MiniMax-H3 Ref2V) - reference image to video

### Audio
- [ACE-Step/Ace-Step1.5](https://huggingface.co/ACE-Step/Ace-Step1.5) (Ace Step 1.5)
- [ACE-Step/acestep-v15-xl-base](https://huggingface.co/ACE-Step/acestep-v15-xl-base) (Ace Step 1.5 XL)
- [m-a-p/YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) (YuE2) - the official audio-to-token encoder is unreleased; training uses the community tokenizer by Kytra ([@sin_ceriously](https://x.com/sin_ceriously)), [Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4](https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4).

### LLM
- [Qwen/Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) (Qwen2.5-Omni)

### Experimental
- [lodestones/Zeta-Chroma](https://huggingface.co/lodestones/Zeta-Chroma) (Zeta Chroma)

## Installation

### Install with the AI Toolkit Manager (experimental)

The recommended way to install and run AI Toolkit is with the **AI Toolkit
Manager**, built into this repo. The manager detects your hardware and sets up
the right PyTorch build, creates the python environment, and grabs local copies
of Node.js and FFmpeg — everything stays inside the ai-toolkit folder, nothing
is installed system-wide. On every launch the manager checks for updates and
applies them (your local changes are never overwritten — if you have modified
files, the update is skipped with a warning), then starts the UI at
`http://localhost:8675`.

The manager is still **experimental** — please let me know if you have any
issues with it. The manual instructions below still work if you prefer them
or run into problems.

The only requirement is **git** (on Windows the manager can even fetch a
portable git for updates, but you need one installed to clone the repo first).

```bash
git clone https://github.com/ostris/ai-toolkit.git
cd ai-toolkit
```

Then start the manager with the script for your platform:

Linux (x86_64 and ARM64, including DGX Spark / DGX OS):
```bash
chmod +x run_linux.sh
./run_linux.sh
```

MacOS (Apple Silicon, experimental):
```bash
chmod +x run_mac.zsh
./run_mac.zsh
```

Windows: double-click `run_windows.bat` (or run it from a terminal).

You can also use the manager directly from a terminal (handy on headless
servers):

```bash
python3 -m manager install   # first-time setup
python3 -m manager update    # pull updates + sync dependencies
python3 -m manager launch    # start the UI
python3 -m manager doctor    # diagnose problems
```

### Manual installation

Requirements:
- python >=3.10 (3.12 recommended)
- Nvidia GPU with enough ram to do what you need
- python venv
- git


Linux:
```bash
git clone https://github.com/ostris/ai-toolkit.git
cd ai-toolkit
python3 -m venv venv
source venv/bin/activate
# install torch first
pip3 install --no-cache-dir torch==2.15.0 torchvision==0.29.2 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cu134
pip3 install -r requirements.txt
```

These steps also work on ARM64 Linux, including DGX Spark / DGX OS.


Windows:

If you are having issues with Windows. I recommend using the easy install script at [https://github.com/Tavris1/AI-Toolkit-Easy-Install](https://github.com/Tavris1/AI-Toolkit-Easy-Install)

```bash
git clone https://github.com/ostris/ai-toolkit.git
cd ai-toolkit
python -m venv venv
.\venv\Scripts\activate
pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cu134
pip install -r requirements.txt
```


# AI Toolkit UI

<img src="https://ostris.com/wp-content/uploads/2025/02/toolkit-ui.jpg" alt="AI Toolkit UI" width="100%">

The AI Toolkit UI is a web interface for the AI Toolkit. It allows you to easily start, stop, and monitor jobs. It also allows you to easily train models with a few clicks. It also allows you to set a token for the UI to prevent unauthorized access so it is mostly safe to run on an exposed server.

## Running the UI

Requirements:
- Node.js > 20

The UI does not need to be kept running for the jobs to run. It is only needed to start/stop/monitor jobs. The commands below
will install / update the UI and it's dependencies and start the UI. 

```bash
cd ui
npm run build_and_start
```

You can now access the UI at `http://localhost:8675` or `http://<your-ip>:8675` if you are running it on a server.

## Securing the UI

If you are hosting the UI on a cloud provider or any network that is not secure, I highly recommend securing it with an auth token. 
You can do this by setting the environment variable `AI_TOOLKIT_AUTH` to super secure password. This token will be required to access
the UI. You can set this when starting the UI like so:

```bash
# Linux
AI_TOOLKIT_AUTH=super_secure_password npm run build_and_start

# Windows
set AI_TOOLKIT_AUTH=super_secure_password && npm run build_and_start

# Windows Powershell
$env:AI_TOOLKIT_AUTH="super_secure_password"; npm run build_and_start
```

### Training
1. Copy the example config file located at `config/examples/train_lora_flux_24gb.yaml` (`config/examples/train_lora_flux_schnell_24gb.yaml` for schnell) to the `config` folder and rename it to `whatever_you_want.yml`
2. Edit the file following the comments in the file
3. Run the file like so `python run.py config/whatever_you_want.yml`

A folder with the name and the training folder from the config file will be created when you start. It will have all 
checkpoints and images in it. You can stop the training at any time using ctrl+c and when you resume, it will pick back up
from the last checkpoint.

IMPORTANT. If you press crtl+c while it is saving, it will likely corrupt that checkpoint. So wait until it is done saving

### Training suddenly several times slower on Windows?

If iterations per second drop severalfold after a driver or Windows update, the NVIDIA driver is probably spilling GPU allocations into shared system memory instead of failing — watch **Shared GPU memory** in Task Manager's GPU tab while training. Fix: NVIDIA Control Panel → Manage 3D Settings → **Global Settings** → *CUDA − Sysmem Fallback Policy* → **Prefer No Sysmem Fallback**, then restart training. Use Global Settings, not a Program Settings profile: a venv's `python.exe` is a launcher that spawns the base interpreter, so a profile pinned to the venv path never reaches the process actually holding the GPU. With fallback off, an oversized job fails with a hard out-of-memory error instead of silently training ~6× slower — stop-after-save and resume handle the hard error. (After Fizgig v9.6.3's install guide.)

### Need help?

Please do not open a bug report unless it is a bug in the code. You are welcome to [Join my Discord](https://discord.gg/VXmU2f5WEU)
and ask for help there. However, please refrain from PMing me directly with general question or support. Ask in the discord
and I will answer when I can.

## Ostris Cloud

You can use many cloud providers to rent GPUs. If you want to help support this project in the largest way possible, please consider using [Ostris Cloud](https://cloud.ostris.com). Ostris Cloud is owned and operated by me, Ostris, and every dollar earned goes directly back into funding the development of this project.

<a href="https://cloud.ostris.com" target="_blank"><img src="https://cloud.ostris.com/api/og" alt="Ostris Cloud" style="max-width:100%;width:600px;height:auto;"></a>


## Training in RunPod
If you would like to use Runpod, but have not signed up yet, please consider using [my Runpod affiliate link](https://runpod.io?ref=h0y9jyr2) to help support this project.


I maintain an official Runpod Pod template here which can be accessed [here](https://console.runpod.io/deploy?template=0fqzfjy6f3&ref=h0y9jyr2).

I have also created a short video showing how to get started using AI Toolkit with Runpod [here](https://youtu.be/HBNeS-F6Zz8).

## Training in Modal

### 1. Setup
#### ai-toolkit:
```
git clone https://github.com/ostris/ai-toolkit.git
cd ai-toolkit
git submodule update --init --recursive
python -m venv venv
source venv/bin/activate
pip install torch
pip install -r requirements.txt
pip install --upgrade accelerate transformers diffusers huggingface_hub #Optional, run it if you run into issues
```
#### Modal:
- Run `pip install modal` to install the modal Python package.
- Run `modal setup` to authenticate (if this doesn’t work, try `python -m modal setup`).

#### Hugging Face:
- Get a READ token from [here](https://huggingface.co/settings/tokens) and request access to Flux.1-dev model from [here](https://huggingface.co/black-forest-labs/FLUX.1-dev).
- Run `huggingface-cli login` and paste your token.

### 2. Upload your dataset
- Drag and drop your dataset folder containing the .jpg, .jpeg, or .png images and .txt files in `ai-toolkit`.

### 3. Configs
- Copy an example config file located at ```config/examples/modal``` to the `config` folder and rename it to ```whatever_you_want.yml```.
- Edit the config following the comments in the file, **<ins>be careful and follow the example `/root/ai-toolkit` paths</ins>**.

### 4. Edit run_modal.py
- Set your entire local `ai-toolkit` path at `code_mount = modal.Mount.from_local_dir` like:
  
   ```
   code_mount = modal.Mount.from_local_dir("/Users/username/ai-toolkit", remote_path="/root/ai-toolkit")
   ```
- Choose a `GPU` and `Timeout` in `@app.function` _(default is A100 40GB and 2 hour timeout)_.

### 5. Training
- Run the config file in your terminal: `modal run run_modal.py --config-file-list-str=/root/ai-toolkit/config/whatever_you_want.yml`.
- You can monitor your training in your local terminal, or on [modal.com](https://modal.com/).
- Models, samples and optimizer will be stored in `Storage > flux-lora-models`.

### 6. Saving the model
- Check contents of the volume by running `modal volume ls flux-lora-models`. 
- Download the content by running `modal volume get flux-lora-models your-model-name`.
- Example: `modal volume get flux-lora-models my_first_flux_lora_v1`.

### Screenshot from Modal

<img width="1728" alt="Modal Traning Screenshot" src="https://github.com/user-attachments/assets/7497eb38-0090-49d6-8ad9-9c8ea7b5388b">

---

## Dataset Preparation

Datasets generally need to be a folder containing images and associated text files. Currently, the only supported
formats are jpg, jpeg, and png. Webp currently has issues. The text files should be named the same as the images
but with a `.txt` extension. For example `image2.jpg` and `image2.txt`. The text file should contain only the caption.
You can add the word `[trigger]` in the caption file and if you have `trigger_word` in your config, it will be automatically
replaced. 

Images are never upscaled but they are downscaled and placed in buckets for batching. **You do not need to crop/resize your images**.
The loader will automatically resize them and can handle varying aspect ratios. 

### Adaptive LR auto-recaption

Enable `train.per_image_adaptive_lr_recaption.enabled` with Per-Image Adaptive LR to caption
confirmed-stuck images through an OpenAI-compatible endpoint or a spare-GPU captioner.
Temporary GPU unavailability is retried at later watcher windows; per-file errors do not
restart a healthy worker. Failed requests and proposal writes stop retrying after three failures.
`max_attempts` must be at least one; `min_free_vram_gb` and `idle_shutdown_seconds` must be non-negative.

Stats Only or cached text embeddings (including dataset-level caching) force proposals:
`<image stem>.recaption_proposal.txt` is written without changing training captions.
Use proposals while editing captions in another tool; live caption updates are not coordinated
with external editors. In particular, dataset JSON updates replace the whole file after editing
the selected entry, so do not modify that JSON concurrently.

Original captions are recorded in `<output folder>/recaption_state.json`. Existing sidecars
also get a `.orig` backup; JSON sources get a whole-file `.orig` snapshot. Restore the
per-image originals without replacing unrelated JSON entries:

```sh
python -m toolkit.recaption revert "<output folder>/recaption_state.json"
```

Restore failures are logged per image; other images are still restored.
New training checkpoints record the recaption reset cursor with watcher history, so distributed
resume replays only later resets. Legacy checkpoints lack this cursor: resume warns and preserves
their history without replaying the old log; changes made after that checkpoint cannot be identified.



## Training Specific Layers

To train specific layers with LoRA, you can use the `only_if_contains` network kwargs. For instance, if you want to train only the 2 layers
used by The Last Ben, [mentioned in this post](https://x.com/__TheBen/status/1829554120270987740), you can adjust your
network kwargs like so:

```yaml
      network:
        type: "lora"
        linear: 128
        linear_alpha: 128
        network_kwargs:
          only_if_contains:
            - "transformer.single_transformer_blocks.7.proj_out"
            - "transformer.single_transformer_blocks.20.proj_out"
```

The naming conventions of the layers are in diffusers format, so checking the state dict of a model will reveal 
the suffix of the name of the layers you want to train. You can also use this method to only train specific groups of weights.
For instance to only train the `single_transformer` for FLUX.1, you can use the following:

```yaml
      network:
        type: "lora"
        linear: 128
        linear_alpha: 128
        network_kwargs:
          only_if_contains:
            - "transformer.single_transformer_blocks."
```

You can also exclude layers by their names by using `ignore_if_contains` network kwarg. So to exclude all the single transformer blocks,


```yaml
      network:
        type: "lora"
        linear: 128
        linear_alpha: 128
        network_kwargs:
          ignore_if_contains:
            - "transformer.single_transformer_blocks."
```

`ignore_if_contains` takes priority over `only_if_contains`. So if a weight is covered by both,
if will be ignored.

## LoKr Training

To learn more about LoKr, read more about it at [KohakuBlueleaf/LyCORIS](https://github.com/KohakuBlueleaf/LyCORIS/blob/main/docs/Guidelines.md). To train a LoKr model, you can adjust the network type in the config file like so:

```yaml
      network:
        type: "lokr"
        lokr_full_rank: true
        lokr_factor: 8
```

Everything else should work the same including layer targeting.


## Support My Work

If you enjoy my projects or use them commercially, please consider sponsoring me. Every bit helps! 💖

<a href="https://ostris.com/support" target="_blank"><img src="https://ostris.com/wp-content/uploads/2025/05/support-banner2.png" alt="Support my work" style="max-width:100%;height:auto;"></a>

### Current Sponsors

All of these people / organizations are the ones who selflessly make this project possible. Thank you!!

<a href="https://ostris.com/support"><img src="https://ostris.com/sponsors.svg" alt="Sponsors" style="width:100%;height:auto;"></a>
