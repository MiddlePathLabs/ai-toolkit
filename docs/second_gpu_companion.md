# Second GPU: training helper and preview offload

A training job can use a second GPU through one extra process, the **companion**.
You pick the GPU and its job in the UI (Job card, **Second GPU**). It is saved as a
process-level `companion` block:

```json
"companion": {"mode": "previews", "gpu": "1", "frac": 0.5}
```

| mode | what the second GPU does |
|---|---|
| `off` (default) | nothing |
| `helper` | trains part of every round; the two halves merge (training share, `docs/training_share.md`) |
| `previews` | renders every sample round, so training never pauses to sample |
| `helper_previews` | trains its share **and** renders the sample rounds between its own steps |

## How it runs

- The training job (the **lead**) starts the companion itself, once its own setup is done.
  By then the dataset and text caches the companion reads are complete. The companion runs
  `run.py` on the companion GPU with a config built from the lead's: same model,
  quantization, network, datasets and sample prompts. Saves, logging backends and the UI
  database are turned off for it.
- Everything the companion writes is under `<job folder>/.companion/`:
  - `log.txt`: the companion's log. The previous run's log is kept as `log_prev.txt`.
  - `companion_config.json`: the config the companion was started with.
  - `share/`: the training-share protocol files (helper modes).
  - `previews/`: the preview queue (preview modes).
  - `companion/`: the companion's own run folder.

  The lead wipes `.companion/` at every start, so a stopped and restarted job never sees
  stale protocol files.
- Lifetime: the lead stops the companion when the run ends, fails or is stopped. The
  companion also watches the lead's pid and exits on its own within a few seconds if the lead
  disappears, for example after a hard kill.
- Queue: while the job runs, the companion's GPU counts as busy. No other job starts on it,
  and a queued job whose second GPU is in use waits ("Waiting for the second GPU to be free").

## Previews mode

At a sample step the lead:
1. writes the round's sample plan, so the UI shows placeholders right away;
2. copies the LoRA weights to CPU (under EMA eval when EMA is on). If EMA is on and the round
   has `raw_weights` items, it copies the raw training weights too;
3. posts a job to `.companion/previews/` and keeps training. A background thread writes the
   weights files.

The companion loads those weights into its copy of the network and renders the round: the EMA
items from the EMA weights, then the `raw_weights` items (`RAW_` files) from the raw weights. It
uses the plan's timestamp, so the images land on the planned filenames. It then deletes the
job. If it falls behind by more than two rounds it drops the oldest ones (the final round is
never dropped) and removes their placeholders.

At the end of the run the lead waits for the queue to drain (`companion.drain_timeout_s`,
default 1800 s), with job status "Waiting for the companion GPU to render N preview round(s)".
It then stops the companion.

**Fallback:** if the companion dies or reports it cannot render (for example out of GPU
memory), the lead logs it and renders the remaining previews itself.

**Supported:** LoRA/LoKr networks, with or without EMA (including `raw_weights` sample items),
and `preview_checkpoint` (the companion loads its own preview DiT).
**Not supported yet** (rejected by admission, or the job renders locally): full fine-tunes
and trained embeddings or adapters.

Memory: the companion holds the full model for inference on its GPU, so the model and
quantization settings must fit that card. If the training GPU is the larger one, set
`companion.preview_qtype` (UI: **Preview quantization**) to quantize only the companion's
transformer:

```json
"companion": {"mode": "previews", "gpu": "1", "preview_qtype": "convrot8"}
```

The text encoder keeps the job's own setting. Training and checkpoints are unaffected, and the
value can be changed when resuming a run. It is rejected in the helper modes, where the second
GPU must train on the same base weights as the lead.

Fidelity without `preview_qtype` (measured on a quantized model, 8-step previews): an offloaded preview is
bit-identical to a local render of the same weights on the same GPU model. Two different
GPU models differed slightly (mean abs pixel diff 2–10/255), so
previews rendered on the second GPU can differ by a hair from ones rendered on the training
GPU. Within one run they are all consistent with each other.

## Helper modes

These use the training share with **adaptive split** and **catch-up** on
(see `docs/training_share.md`):

- The helper's starting share is `companion.frac`. From round 2 it moves toward equal
  wall-clock time on both GPUs.
- `wait_for_join`: while the helper is still loading its model, the lead trains solo without
  sitting out delta deadlines. The helper writes `share/helper_ready.json` when it is about to
  adopt the lead's live round. From then on the lead waits on its deltas.
- Requirements (admission errors otherwise): batch size 1, gradient accumulation 1, EMA off,
  no `datasets_reg`, at least 4 dataset items.
- **Steps** still counts the lead's steps. Each lead step trains about `1/(1-frac)` images in
  total across both GPUs. With a 50% share, halve Steps to match a single-GPU run.

### helper_previews

The helper renders queued sample rounds at the top of its next step. It keeps its own
training weights aside while it renders and restores them afterwards. The render time is
kept out of the timing it reports, so the adaptive split is not skewed. The helper reports
how long rendering took (`render_s`). The lead then gives the helper a smaller share in the
next round where it renders:

`n = (N*t_lead - render_s) / (t_lead + t_helper)`

That way the lead does not sit idle waiting for the delta. The first sample round is not
rebalanced, because no render time has been measured yet. Compared with `previews` mode, this
saves less sampling time, but the job also gets the helper's training speed-up.

## Files

- `toolkit/companion.py`: config, derived companion config, launcher, lead-pid watchdog
- `toolkit/preview_queue.py`: the preview offload queue
- `toolkit/training_share.py`: `wait_for_join`, `exclude_time`, `render_round_frac`
- `jobs/process/BaseSDTrainProcess.py`: sample offload, preview worker loop, helper render
  hook, companion start and finish
- `extensions_built_in/sd_trainer/SDTrainer.py`: parses `companion` / `companion_worker`
- `toolkit/admission.py`: `admission.second_gpu_companion` rules
- `ui/cron/companionGpu.ts`, `ui/cron/actions/processQueue.ts`: queue GPU accounting
- `ui/src/app/jobs/new/SimpleJob.tsx`: the Second GPU controls
- Tests: `testing/test_companion.py`, `ui/testing/companion-gpu.test.ts`
