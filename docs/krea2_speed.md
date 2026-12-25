# Krea 2 training speed

Options that make Krea 2 training steps faster, and what was measured for each.

## Block compile under gradient checkpointing (Krea 2)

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

## W8A8 CUDA backward (Krea 2 ConvRot8)

`model.convrot8_backward: w8a8_cuda` runs the same int8 idea in two raw CUDA kernels adapted from [ZenTrainer](https://github.com/Nynxz/ZenTrainer) (MIT, [license](licenses/ZenTrainer-MIT.txt)), and it works with block compile. This fork's changes: rows are rounded to nearest, so runs stay deterministic, and the 512 strongest gradient channels of each layer skip int8 and go through a small bf16 matmul. Sequences under 1024 tokens keep the native backward. Needs `arch: krea2`, `qtype: convrot8`, the native `convrot8_backend` and an NVIDIA GPU of compute capability 8.0 or newer; without one it falls back to native and says so. The kernels compile at first use, with no CUDA toolkit needed. In the GUI it is **ConvRot8 Backward** in the Quantize / Compile card, shown for Krea 2 and locked until Transformer is set to 8bit convrot; changing the model or quantization to something it can't run resets it to native.

```yaml
model:
  qtype: convrot8
  compile: true
  convrot8_backward: w8a8_cuda   # default native
```

Measured on an RTX 5090 (torch 2.15, rank 16, batch size 1, 1024², cached latents and captions, a Krea 2 finetune checkpoint, forward + backward of the full transformer): 1.559 → 1.334 s block-compiled (−14%), 2.199 → 1.917 s eager (−13%), same VRAM. The LoRA gradient of a whole step is 2–6% off the native one. **Experimental: no full training run or likeness comparison has been done with it yet.**

## No padding when nothing is padded (Krea 2)

Krea 2 pads its text + image sequence to a multiple of 256 tokens and passes a dense attention mask. When every token in the batch is real (always at batch size 1, otherwise when all captions have the same length), both are now skipped; the output matches the padded path within rounding. The padding stays for mixed caption lengths, isolated or cached references, and `compile: true` with `compile_dynamic: false`, which needs fixed shapes. There is no setting to turn on. Adapted from Fizgig.

Measured on forward + backward with random weights, the real block width and 14 of the 28 blocks, batch size 1, captions of 40–300 tokens: at 1024² 6.7% faster eager (RTX PRO 6000) and 3.3% faster block-compiled (RTX 5090); at 512² 4.6% and about the same. No recompiles on new caption lengths after warmup. Not yet measured on a full training run.

## Older W8A8 int8 backward

> [!WARNING]
> Not recommended, and no longer offered in the UI. On real data its LoRA gradients were 12–57% off native, and it does not work with block compile. Use `w8a8_cuda` instead. The measurements below predate that finding.

`model.convrot8_backward: w8a8` (default `native`) replaces the ConvRot8 backward's dequant-to-bf16 input-gradient GEMM with a real int8 one: gradient rows are quantized with the forward's own Triton per-row quantizer (round-to-nearest, dynamic per-row scale) and multiplied through `torch._int_mm` in the transposed-B layout, reusing the forward's fused epilogue. Krea 2 with `qtype: convrot8` only — other arches are rejected at config validation. `AITK_INT8_W8A8_BACKWARD=1` remains as an ungated escape hatch, and the Krea 2 init banner reports the active mode and where it was set. The acceleration follows ZenTrainer's MIT-licensed int8 backward; the implementation is this fork's own and reuses its forward kernels.

```yaml
model:
  qtype: convrot8
  convrot8_backward: w8a8   # default native (dequant backward)
```

Measured on an RTX 5090 (Krea 2, rank 16, batch size 1, fixed 1024²; median over ~170 steady steps, arm medians reproduced twice in AB/BA order within 0.25%): 2.552 → 2.208 s/step (−13.5%). The gain sits entirely in the backward (−18.3% backward CUDA time, forward time unchanged) and VRAM is unchanged (~21 GiB run peak). It carries into real recipes: a bucketed (512–1024) character-LoRA identity recipe ran 1.683 → 1.423 s/step (−15.4%). Numerics: input-gradient error 0.89–1.04% NRMS vs an fp64 reference across all tested shapes — the same noise class as the forward's own activation-quantization floor (0.91%) — cosine ≥ 0.99995, gradient checkpointing bit-identical to eager, AdamW update deltas 0.002% of the update norm. Round-to-nearest is kept over stochastic rounding after measurement: with a dynamic per-row scale moving the quantization grid every step, RTN showed less bias and better small-signal transfer than SR.

Quality was gated on paired 1500-step identity-recipe runs (identical seed, data, and schedule; arms differing only in the backward): no degradation — the W8A8 arm matched or edged native on solo likeness at every checkpoint from 250 to 1500, twin/leak/no-face metrics were identical to the control, and loss curves were indistinguishable to the 4th decimal. A single seed pair supports "no degradation", not improvement. Caveats: non-finite gradient rows are sanitized to finite values rather than propagated (the per-step finite-loss check is the practical guard); double-backward through the path is unsupported (nothing in diffusion training uses it); benchmarks cover RTX 5090 and RTX PRO 6000 (Blackwell-class) only. These measurements and the paired quality gate are from torch 2.13 (cu130); on torch 2.15 the kernel numerics re-validated clean but two 1500-step validation runs showed training instability the native backward did not — until that is root-caused, prefer the block-compile path above on newer stacks (the two are mutually exclusive anyway).

**Accuracy on real gradients.** The error figures above come from Gaussian test tensors. Real Krea 2 gradients have a few channels up to 80–100× the row RMS, and with one int8 scale per row those cost the rest their precision: on cached latents and captions at 1024², single layers were typically 3% and at worst 15% off, and the LoRA gradient of a whole step 12–57% off the native one depending on the noise level. This may be what made the torch 2.15 runs unstable; that is not proven. Prefer `w8a8_cuda` above.
