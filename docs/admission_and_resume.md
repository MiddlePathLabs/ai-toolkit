# Config checks, resume and caches

What is checked before a job starts, how resume works, how to clean up dataset caches, and which Krea/H3 paths are proven.

## H3/Krea admission and saved-job migration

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

## Release capability contract (Krea/H3 remediation)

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

## Dataset cache cleanup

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

## Development history (October 2026)

Kept for reference. These are notes from the release work, not instructions.

Earlier remediation verification (2026-10-04, before the stabilization repairs below): 321 scoped Python cases and 9 UI policy cases passed; UI/extension typechecks and Ruff's syntax/undefined-name checks passed. The committed CPU raw-checkpoint regression covers update 3 through update 6. Isolated production API handlers rejected invalid YAML, incompatible configs, spoofed job metadata, and invalid stored start/queue requests before database mutation.

Earlier deployment checks were separate: the already-running GUI returned HTTP 404 for the new `/api/admission` route. No live service was restarted. An isolated GUI/database later exercised Simple-view correction, raw syntax rejection/recovery, named voice-bucket repair, persistence, and stored-job/queue admission; that session is not a committed regression. Deployment of the changed sources and real Krea/H3 checkpoint acceptance remain unverified. Source checks and tiny-model regressions are not release approval for those capabilities.

### Review repairs (2026-10-04)

- Latent checkpoint identity is prepared once per model, sharing duplicate checkpoint fingerprints. DTOs do not hash model files for disabled caches.
- JSON long/short captions remain authoritative over sidecars/defaults with text caching on or off. Caption edits refresh synchronous producers or travel as pending items from persistent workers to the owning parent dataset; the same media item is repaired before training. Encoder state is restored on success, no-op, and failure. Prompt-embedding files publish atomically.
- Nonbucket subject masks reproduce scale, center crop (including odd-offset rounding), and final resolution resize. Active random crops remain rejected because their sampled geometry is not represented in mask preprocessing.
- Actual Krea prediction establishes CFG adapter row order independently of text-fusion token expansion; checkpoint recomputation restores that semantic context. LyCORIS retains early inactive initialization.
- Admission and launch share Python resolution: explicit `AI_TOOLKIT_PYTHON` is authoritative, followed by installed embedded, `.venv`, `venv`, and system candidates. JSON admission imports no training/Hugging Face stack; dataset audio discovery is bounded, with unresolved content checks deferred to runtime.
- Queue start validates queued rows only. Canonical admission rejection or unavailability at worker launch persists a readable job error with no PID instead of leaving the job queued.
- Reference-video recipe `v4` corrects decoded RGB layout to `B,C,T,H,W`; prior recipe entries are not reused or deleted. Memory/disk parity now has numerical RGB/time-axis coverage, not only shape checks.

Review verification: **342 scoped Python cases passed, 2 skipped; 14 UI cases passed**. Worker/UI/extension typechecks and scoped Ruff syntax/undefined-name checks passed. A real randomly initialized tiny Krea DiT with checkpointing and strengths `[1,3]` matched independent predictions (maximum error `2.98e-7`) and adapter gradients (`1.12e-8`), with frozen base weights unchanged. A spawned persistent worker repaired 18 edited-caption items within the same iterator and preserved all 20 original items. A physical temporary video exercised 400 warmed reference-cache lookups with zero additional hashes, video opens, or CPU condition encodes, plus exact reverse-order disk reload. Cold JSON CLI admission passed accepted/rejected canonical recipes with optional imports denied. Real LyCORIS construction and inactive/active adapter gradients passed on CPU.

F25's production shortfall sign was already correct; a live heatmap-confidence descent regression now verifies increased confidence and reduced shortfall. These CPU checks do not certify pretrained ViTPose usefulness, actual Krea/H3 weights, GPU/compile/distributed behavior, or the deployed GUI. No running training/service or live dataset/cache/checkpoint/output was changed.

### Stabilization repairs

- Configuration repairs are named, rule-specific actions. Enabling voice buckets or changing the loss to MSE preserves dataset/model identities; unknown diagnostics do not offer generic field deletion.
- Simple and Advanced editors revalidate current edits. Candidate-bound request generations discard stale responses; pending, unavailable, rejected, and runtime-pending validation are distinct.
- Unconditional image pairs retain their dataset transform; multimodal datasets classify each audio file independently. Full-media fingerprints are skipped without a consuming cache and shared across repeats/flips within a preparation, while fresh preparations and explicit re-keying observe media edits.
- Gradient noise reaches the optimizer after clipping. Interval/manual saves wait for complete update boundaries and record the next consumed-input cursor.

Verification: the committed resume, admission, and failed-update checkpoint regressions passed, including the GPU-conditional CUDA test when CUDA is available. `testing/test_resume.py` continues default `auto` from interval cursor 3 through update/cursor 6 on a real CUDA linear model and CUDA training tensors, with zero parameter, momentum, scheduler, and EMA error against an uninterrupted constant-input run. Constant inputs isolate trajectory restoration; the test also asserts traversal restarts, so it does not certify deterministic loader replay. `weights_only` can save a fresh trajectory repeatedly and refuses to replace an existing raw file. These checks do not certify real Krea/H3 checkpoint quality, distributed execution, or arbitrary GPU/compiled recipes.

### References and UI checks

UI validation: run `npm run typecheck` from `ui/`; it checks both the worker and Next.js TypeScript configurations without emitting files or starting services. The worker uses different compiler settings, so checking only `tsconfig.json` does not cover the first stage of `npm run build`.

Pinned references used for this release ledger:

- Official [Krea repository revision `db3984fbc6e13b34c0064990fc2d95ac64d00058`](https://github.com/krea-ai/krea-2/commit/db3984fbc6e13b34c0064990fc2d95ac64d00058).
- Official [MiniMax H3 revision `d21241f0a4b3acbb34c97dae47fa417b7065e438`](https://github.com/MiniMax-AI/MiniMax-H3/commit/d21241f0a4b3acbb34c97dae47fa417b7065e438) and [checkpoint metadata revision `42ed227ee7df40d41602854ae760620d6eb651fe`](https://huggingface.co/MiniMaxAI/MiniMax-H3/commit/42ed227ee7df40d41602854ae760620d6eb651fe).
- [Diffusers H3 scheduler revision `8b33bfc04b6b5e8bb58a58e55f68746c1bbee4cd`](https://github.com/huggingface/diffusers/commit/8b33bfc04b6b5e8bb58a58e55f68746c1bbee4cd).
