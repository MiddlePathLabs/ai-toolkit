# MiniMax-H3 notes

H3-specific behavior in this fork. More H3 options are in [Experimental options](experimental_options.md).

## H3 standalone voice (audio-only) datasets

On MiniMax-H3, `datasets[].do_audio: true` enumerates standalone `.wav` / `.mp3` / `.flac` / `.m4a` (and the rest of the global audio extensions) as voice items, not ACE-Step. Requires `datasets[].buckets: true`. Durations must decode to the 17n+5 frame grid at 24 fps and the audio-VAE hop alignment; the voice gate is content/geometry based, not a visual product minimum-duration rule. Audio-only loss uses `train.audio_loss_multiplier` (default `1.0`) and does not add a video term.

## MiniMax-H3 findings ported from musubi-tuner

Measured behaviour from [kohya-ss/musubi-tuner](https://github.com/kohya-ss/musubi-tuner)'s H3 docs (`minimax_h3*.md`), checked against this fork. These change default behaviour on every H3 run:

- **Base-sigma thresholds** — H3 sigma thresholds are in the pre-shift *base* space (1 = pure noise), as in musubi. `timesteps / 1000` is the post-shift-12 video sigma, so `train.guidance_loss_sigma_min: 0.15` used to gate base ~0.0145 (~1.5% of steps); it now gates base 0.15 (= video sigma ~0.68, the intended ~15%). The `guidance/base_sigma` and `teacher/base_sigma` logs are base sigma too. Other models keep `timesteps / 1000`.
- **Encoded silence** — clips without a soundtrack, `do_audio: false` datasets and image items ride with the audio VAE's encoding of silence instead of zero latents (a zero latent decodes to broadband noise at ~-26 dBFS). Its noise is shared across passes, so guidance/teacher probes see the student's audio rows. Video-only training that keeps real audio as context: `do_audio: true` + `train.audio_loss_multiplier: 0`.
- **fp32 VAE encoding** — training targets, keyframes and references encode with the video VAE encoder upcast to fp32 (the fp16 Comfy repack left outliers up to ~0.4 on a latent std of ~1). `latent_space_version` is now `minimax_h3_v2`, so H3 latent and reference-video caches rebuild once; `model.model_kwargs.vae_encode_fp32: false` keeps fp16 encodes and the existing v1 caches.
- **Samples keep the LoRA live on quantized bases** — training samples used to merge the LoRA into the base for speed. On a quantized base (H3's ConvRot int8, any ostris / torchao / quanto layer) that re-quantizes: measured on convrot8, a LoRA with delta rms 0.2% of the weights kept 0% of its effect in samples (1% kept 79%), and merge-out walked the frozen base 0.02–0.3% per sample cycle. Samples now run the LoRA as a live branch there (musubi's `--lora_runtime_attach`); plain bases still merge.
