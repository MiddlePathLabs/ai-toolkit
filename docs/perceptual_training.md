# Perceptual anchors and noising

Auxiliary losses for structure and likeness, and noise injection on LoRA weights and gradients.

> [!NOTE]
> The perceptual anchors, weight/gradient noising, rose optimizer, and auto-masking features were ported from [BuffaloBuffaloBuffaloBuffalo/ai-toolkit-perceptual](https://github.com/BuffaloBuffaloBuffaloBuffalo/ai-toolkit-perceptual) (MIT licensed) and adapted to work with Krea 2 and Qwen-Image 2.1 on top of this fork's newer upstream base. Full credit to that project for the original implementation.

## Perceptual anchor training (Krea 2, Qwen-Image 2.1)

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

## Perceptual noising

Noise injection on LoRA weights and/or gradients (`train.weight_noise` / `train.gradient_noise`) with UI controls. Zero-RMS parameters are preserved (skipped) so sparse/perceptual parameters are not corrupted. The `weight_noise` `sigma` default is `0.0125`.
