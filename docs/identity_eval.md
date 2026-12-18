# Identity Evaluation (fork-only)

Scores generated sample faces against reference faces on the **Samples** screen
("Identity…" button). This is a fork-only feature of the MiddlePathLabs
AI-Toolkit; it is not intended for upstream.

Two independent recognition models score every face; their raw cosines are
shown side by side and are **never averaged or merged**:

| Model | Embedding | Source | License |
|---|---|---|---|
| ArcFace `w600k_r50` (+ SCRFD `det_10g` detection) | 512-d | `~/.insightface/models/buffalo_l/` | InsightFace non-commercial research terms |
| SFace `face_recognition_sface_2021dec` | 128-d | `models/face/` (user-supplied) | Apache-2.0 (opencv_zoo) |
| YuNet `face_detection_yunet_2023mar` (optional detector for SFace-only mode) | — | `models/face/` (user-supplied) | MIT (opencv_zoo) |

**SFace-only mode is the permissive option**: if `buffalo_l` is absent but
SFace + YuNet are installed, detection runs on YuNet and scoring on SFace only.
If one recognition model is missing the feature runs with the other; the UI
shows which models are active. If both are missing the worker fails with a
clear error naming the expected paths.

## Licensing rules

- No model weights are committed, bundled, or auto-downloaded by this code.
  `insightface`'s download path is never used (model files are pre-checked on
  disk before any insightface object is constructed).
- `buffalo_l` weights must be installed by the user into the insightface home
  (`~/.insightface/models/buffalo_l`). They are the same weights the trainer's
  face_id feature uses. Non-commercial research terms — fork-only.
- SFace and YuNet go in `AI-Toolkit/models/face/` (configurable via the
  `IDENTITY_MODELS_DIR` settings key). Keep the Apache-2.0/ MIT attribution if
  the files are ever redistributed.

## Method

- Detection: SCRFD `det_10g` at `det_size=(640,640)`, default threshold 0.5.
  Faces are ordered by bbox area (descending); that order defines the stable
  face index used by picks in `selection.json`. The legacy eval scripts'
  biggest-face-is-the-subject shortcut is deliberately **not** used.
- Images are fed to insightface exactly as `cv2.imread` returns them (BGR).
  insightface swaps to RGB internally (`blobFromImage(..., swapRB=True)`).
  The legacy `Scripts/*_eval.py` fed channel-swapped RGB and lost ~9%
  same/impostor separation — their historical numbers are **not comparable**
  to this feature's numbers. A regression test pins the BGR path.
- Per model, per reference source (training / external / combined):
  - **primary** = `mean(R @ g)`, the mean of per-reference raw cosines
    (same scale as the existing eval scripts);
  - **max** = `max(R @ g)` (detail view; a high max with a low mean can
    indicate a near-copy of one training image);
  - **reference LOO band** (leave-one-out) = mean over references of each
    reference's mean cosine to the others — how similar real photos of the
    person are to each other; a same-person baseline, not an upper bound (a
    generated face that captures the shared identity can score above the
    band, and strong checkpoints often do); shown as `0.42 (refs: 0.35)`.
- Raw cosines, 3 decimals, no percentages. The trainer's identity loss
  subtracts a noise-mean direction (bias-corrected); this UI shows **raw**
  cosine, so trainer-logged identity values are not comparable to these.
- ArcFace and SFace scales differ. Disagreement is surfaced as a rank-based
  flag (ranks differing by more than a third of the evaluated set), never as
  a cross-model threshold.

## References

- **Training refs** are discovered from the job config: datasets with
  `is_reg`/`prior_reg` false, `dataset_path` when set (trainer precedence)
  else `folder_path`; a divergent pair surfaces the same conflict the trainer
  fail-fasts on. Control/mask folders are excluded. The dataloader's image
  extensions are accepted (`.jpg .jpeg .png .webp`). json dataset files are
  reported as unsupported.
- **External refs** are user-uploaded images stored content-addressed
  (sha256 filenames) under `output/<job>/identity_eval/external_refs/` to
  dedupe. External-ref similarity tests generalization; training-ref
  similarity partly measures memorization.
- **Multi-face references are excluded by default** (marked "needs review").
  The user picks the subject's face from thumbnails; the pick is stored in
  `selection.json`. Single-face references are accepted automatically;
  no-face references are marked and never scored as 0.

## Samples

- One face → `evaluated`, primary score on the card overlay (`A 0.420 · S 0.381`).
- Several faces → `ambiguous` (per-face scores in the detail data; a subject
  face picker is Phase 2). Excluded from summary medians.
- No face / unreadable → `failed` with the reason; never scored as 0.

## Video samples

Video samples (`.mp4 .mov .mkv .webm .avi .m4v`, e.g. minimax_h3) are scored
on a **fixed set of evenly spaced frames**: first, 25%, 50%, 75% and last by
default (`--video-frames K` on the worker). Frames are decoded sequentially
with `cv2.VideoCapture` (BGR, same input path as images; no container seeking,
which lands on keyframes). The frame set is never chosen by score or detection
confidence, because a best-of-K pick would bias likeness upward.

- **One record per video.** It keeps step/prompt/seed from the filename, so
  checkpoint pairing, the retention graph and the drift signals work
  unchanged, except the pose signal: it skips video samples (with a note),
  because the score is a clip median and one frame's landmarks don't describe it.
- **primary** = per model, per source median of `mean` (and of `max`) over the
  frames with exactly one face. ArcFace and SFace stay separate.
- **Status** needs a strict majority of the *sampled* frames, since which
  frames have a detectable face is itself a selection: `evaluated` when most
  frames have one face; `failed` when most (or all) have none or the file can't
  be decoded; otherwise `ambiguous` (multi-face majority, or no majority class).
- **Representative frame:** the frame nearest the clip middle in the majority
  class. Its faces (bbox, landmarks, closest ref) fill `faces`, and a JPEG still
  of it is saved to `identity_eval/frames/` (`still_path`) for the UI face crops.
  Subject picks, twin marks and absent marks on a multi-face video refer to
  that frame's faces. A pick does not follow a face across frames, so a picked
  video's score comes from that single frame, not a median.
- **`video` block** (results v4): `total_frames`, `frames_sampled`, `counts`
  (single/multi/none), per-frame `scores`, `frame0` (first-frame score) and
  `frame_spread` (max − min of the per-frame mean, per model and source: how
  much likeness moves within the clip). The card tooltip shows both.
- Frames are cached like images under `video sha + #f<index>`.
- References are still images only. Video files in a dataset folder aren't
  used as references; add stills as external refs when a dataset is video-only.
- Scores from compressed video frames are **not comparable** to image-model
  sample scores, even against the same references.

## Execution and GPU policy

The worker (`ui_scripts/identity_eval.py`, thin CLI over
`toolkit/identity_eval/`) is spawned by the API routes as its own process —
all memory is freed on exit. Progress is JSON-lines on stdout plus
`progress.json` for polling; cancel is a process kill and partial
`results.json` stays valid (it is written incrementally and atomically).

One active evaluation per job; a second start returns the running one.

Device selection (`auto` default, `gpu`/`cpu` override):

1. A job is running on the job's GPU (SQLite `Job.status` + `gpu_ids`) —
   **including the evaluated job itself** (watching a training job's samples
   mid-run is the normal case) → CPU.
2. Else > 4 GB free VRAM on that GPU (nvidia-smi) → CUDA, with the ORT arena
   capped (~2 GB, `arena_extend_strategy=kSameAsRequested`) **on that same
   GPU id** — the policy-checked device and the session device always agree.
3. Else CPU. Unknown GPU state → CPU (conservative).
4. Any CUDA init/OOM → CPU fallback recorded as a warning in the result.

Forcing GPU while training runs asks for confirmation in the UI.
`CUDA_DEVICE_ORDER=PCI_BUS_ID` is set so nvidia-smi indices match ORT device
ids. SFace runs on CPU unless the installed OpenCV build actually has the
CUDA DNN target (checked, not assumed — pip wheels usually don't); OpenCV's
CUDA target cannot select a device, so on multi-GPU hosts with a non-zero
selected GPU, SFace stays on CPU with a recorded note.

Selection keys for training references use one canonical form everywhere
(panel writes, UI reads, worker lookups): lowercase, forward-slash,
normalized paths (`normalizeRefPath` in the UI, `canonical_ref_key` in the
worker). Installing a recognition model after discovery is self-healing:
the run detects reference faces missing the new model's embeddings and
re-runs discovery (cache-first) before scoring.

## Storage

All under `output/<job>/identity_eval/` (never `samples/`, never Prisma):

```
refs.json          discovery output (per-image face status, models)
subjects.json      multi-subject proposal (per-face assignment, thresholds)
selection.json     user exclusions + face picks + subject confirmation
external_refs/     user-added reference images (sha256-named)
emb_cache/         per-image cache: key = image sha + detector sig
                   (weights hash + det size + order version); each face keeps
                   per-model embeddings under that model's own file hash
frames/            JPEG stills of video samples' representative frames
results.json       per-sample scores (partial-valid, written incrementally)
progress.json      live progress for the status route
run_state.json     pid + start time of the active worker (route-managed)
run.log            worker stdout/stderr for debugging
checkpoint_report.json   Phase 2b: per-checkpoint stats + paired comparisons
checkpoint_report.subject<N>.json   multi-subject: per-subject report
prompt_categories.json   Phase 2b: user prompt-index category tags (per job)
```

## Checkpoint comparison (Phase 2b)

Compares checkpoints within a job **without fooling you with non-comparable
sample sets**. It is pure post-processing over `results.json` — no face
models load, so it is safe at any time, including during training.

- **Grouping:** by step from the filename; `RAW_` dual-save samples form
  separate raw/EMA groups at the same step and never mix.
- **Comparability:** direct comparison uses only the intersection of
  (prompt index, seed, weights-kind) pairs present at both steps. Everything
  else is listed per pair with a reason (`missing_at_a/b` = config or seed
  change, `not_evaluated` = no face / ambiguous / failed). Prompt texts are
  snapshotted from the job config at report time; mid-run sample-config
  changes cannot be recovered from filenames (stated in the report notes).
- **Per checkpoint, per model, per reference source:** median, p10, IQR, a
  distribution strip of all evaluated samples, status counts
  (evaluated / ambiguous / no-face / failed) and the training-vs-external
  median gap (a rising gap can indicate memorization).
- **Paired comparison:** per (prompt, seed) score differences; median
  difference with a deterministic percentile-bootstrap CI (10k resamples)
  and a win count. A checkpoint is only called "higher identity" when the
  CI excludes zero; otherwise the wording is "no detectable difference".
  **There is no overall best-checkpoint verdict, by design.**
- **Prompt categories:** tag prompt indices (e.g. solo / multi /
  gate-no-trigger) in the panel; medians split per category because these
  prompt kinds behave very differently. Tags persist per job in
  `prompt_categories.json`.
- **Convergence panel:** a loss-based "would more steps help?" readout
  (250-step bucket means, late-500 change vs bucket noise, LR floor — the
  core heuristic of the workspace-level `krea2_loss_progress.py`), shown as
  a clearly separate panel when `output/<job>/loss_log.db` exists. Loss is
  never mixed into identity numbers.

The report is recomputed by the `compare` worker command whenever
`results.json` or the category tags change; the API route serves the cached
`checkpoint_report.json` otherwise. ArcFace and SFace are never averaged or
share a scale anywhere in the report.

## Identity retention graph (Phase 2c)

Compact uPlot chart at the top of the checkpoint section: median primary
score per training step over the whole evaluation, so you can see where
likeness rises, plateaus or fades across the run.

- **Two series, two scales, always:** ArcFace on its own left axis, SFace on
  its own right axis. The models' cosine scales are incomparable, so a shared
  y-axis would imply an equivalence that does not exist; there is also **no
  composite series** (Phase 2a calibration has not shipped, so no combined
  score is drawn anywhere).
- **Band:** shaded 10th–90th percentile of the sample distribution at each
  step (`distribution_stats` computes p90 for this; report version 2). Hover
  anywhere to read the step, both models' medians, n per point, the band and
  the LOO value.
- **Sparse points:** steps with fewer than 5 evaluated samples draw as hollow
  rings — the median is noise-level there.
- **LOO guide:** a dashed horizontal line per model at the reference
  self-similarity (leave-one-out) value for the selected reference source,
  labeled in the legend.
- **Filters:** reference source follows the section's training/external
  selector; a prompt-category filter (from the tags below) and, on dual-save
  runs, an EMA/raw weights selector — raw and EMA are never mixed into one
  line.
- **Click a point** to filter the Samples grid to that step; click a sample
  in the grid or a strip dot to open it full-size (`SampleImageViewer`).
- Data comes entirely from the cached checkpoint report (pure post-processing,
  no face models); the compare route rebuilds any report older than the
  current `REPORT_VERSION` so v1 caches lacking p90 are refreshed, not served.

## Identity drift warnings (Phase 2d)

An amber block between "How to read this" and the retention graph surfaces
**statistical warning signs** from the checkpoint data. Warnings, never
verdicts: the strongest wording the tool ever produces is "possible drift",
and only for a statistical signal (a bootstrap CI excluding zero, or a robust
outlier rule). Anything stronger ("confirmed by review") is exclusively
user-marked — the tool never asserts it. Every warning carries the numbers
behind it plus numbered buttons that open the linked samples at full
resolution; never judge from downscaled sheets.

All signals are computed **per model and shown per model** (the section's
ArcFace/SFace and source selectors filter the block; a muted line counts the
warnings hidden by the filter). ArcFace and SFace are never averaged, merged
or given a shared threshold — same rule as everywhere else. The loss-based
convergence panel stays separate: loss is never an identity signal and never
a drift signal.

The six signals (`toolkit/identity_eval/drift.py`, pure post-processing, no
face models — pose comes from stored landmarks):

| Kind | Fires when | Method |
|---|---|---|
| `similarity_decline` | a later checkpoint scores below the highest-median earlier checkpoint | reuses the Phase 2b paired comparison; fires only when its bootstrap CI excludes 0 |
| `variance_increase` | score spread (IQR) grows from the peak checkpoint | paired bootstrap of the IQR difference, CI excludes 0 (≥ 5 pairs) |
| `train_external_divergence` | training-ref scores rise AND the training−external gap widens | training CI excludes 0 upward plus a paired bootstrap of the per-sample gap change excluding 0 — an inconclusive external trend (CI straddling 0) alone never fires it |
| `pose_weakness` | non-frontal samples score below frontal ones at a step | pose from the 5-point landmarks (eye–nose asymmetry ratio; no model), independent bootstrap of the median difference |
| `narrow_generalization` | one prompt category scores far above another | pooled per weights kind, independent bootstrap (≥ 2 tagged categories, ≥ 6 samples each; a single checkpoint qualifies — the signal is not temporal) |
| `near_copy` | a sample's closest-reference score far exceeds its mean-reference score | `max − mean` margin above a robust cutoff (median + 3·MAD, floor 0.05, refset ≥ 4), computed **per weights kind** — RAW and EMA margins never share a cutoff; informational |

Cut-points (pose buckets frontal < 0.18 / three-quarter < 0.35 / profile on
the asymmetry ratio, the near-copy floor, category minimums) are **provisional
pending the Phase 2 validation set** (11.7); everything statistical rides on
bootstrap CIs, which are deterministic (crc32-seeded like Phase 2b).

Requirements and limits:

- **Pose signal needs results v2**: sample faces must carry per-face `kps`
  (landmarks are persisted since results version 2; older documents predate
  them). Evaluations from before that skip the pose signal and get an
  availability note — re-run the evaluation to enable it. The landmarks come
  from the detector at scoring time; the drift pass never loads a model.
- RAW_/EMA weights never mix (each signal runs within one weights kind).
- Report version 3: the drift block ships inside `checkpoint_report.json`
  under `drift` (`version`, `signals`, `notes`); the compare route rebuilds
  older cached reports.

## Multi-person identity leakage (Phase 2e)

For multi-face samples (Phase 1 status "ambiguous"), the panel's
**Multi-person samples** section lets you click the intended subject's face.
Because Phase 1 already scores *every* face, a pick is pure post-processing:
the sample immediately behaves as evaluated (its picked face joins the
summaries, sorting, overlays, and the Phase 2b stats/paired comparisons after
the report rebuilds) — no re-run of the worker is needed, and un-picking is
just as instant.

Twin/duplication levels on the **non-subject** faces, per model and per
reference source (never averaged, never a shared scale — the same rule as
everywhere else):

- **resembles subject** — the face scores within `0.10` below the model's own
  LOO band. Informational; excluded from the per-checkpoint rate and capped
  in the report's face list (stronger levels are always kept).
- **possible duplicate** — the face scores **at or above** the LOO band: as
  close to your references as they are to each other. The tool's strongest
  wording; a moderately high score alone is never called a duplicate.
- **user-marked twin** — your own mark (the "mark twin" button under a
  non-subject face). Comes exclusively from you, outranks the statistical
  levels for display, and counts toward the rate; the tool never asserts it.

Both thresholds are LOO-anchored per model and **provisional** pending the
Phase 2a calibration and the 11.7 validation set (the same convention as the
2d cut-points). Without a pick, a multi-face sample is not evaluable: nothing
is flagged, the sample keeps its ambiguous count, and the section says it
needs a pick.

The inspection view expands a sample into per-face cards: face crops (CSS
cropped from the full image — no thumbnails), the subject ring, per-model
level chips with the evidence in the tooltip (mean vs LOO band), a
**closest reference** crop with its cosine (persisted per face since
**results version 3**; older evaluations hide it — re-run to enable), and an
"Open full resolution" link — never judge duplicates from downscaled crops.

The checkpoint table gains a **leak** column: `flagged/evaluable` multi-person
samples per checkpoint (evaluable = a subject pick exists), per the selected
model and source. The rate counts possible-duplicate faces and user twin
marks; resembles-level faces never count. RAW and EMA rates are grouped by
`(step, is_raw)` and never pooled. Picked samples fold into the `ok` count
with a blue `+n` marker.

Storage and plumbing:

- Picks + twin marks live in the `sample_picks` section of
  `identity_eval/selection.json`, keyed by sample filename (version stays 1;
  the section is optional and survives reference pruning). Saved through the
  refs route POST (`samplePicks`), which sanitizes keys to bare filenames.
- The report builder (`build_checkpoint_report(..., picks=...)`) resolves
  picks **before** grouping, so stats, strips, paired comparisons and the
  drift signals all see the same resolved view; `counts.picked` records how
  many ambiguous samples a pick resolved.
- `toolkit/identity_eval/leakage.py` (pure post-processing, no face models)
  builds the `leakage` block: thresholds per model/source, the flagged-face
  list for the inspection view, per-step rates and notes. Report version 4;
  the compare route also treats `selection.json` as a freshness input, so a
  new pick invalidates the cached report.
- Wording is test-enforced: "confirmed" and "clone" never appear in the
  leakage block, and the twin level is only ever shown as user-marked.

## Subject-absent samples / trigger adherence (Phase 2f)

No-trigger control prompts (the prompt deliberately does *not* ask for your
subject) render other people — "no match" is the correct outcome, not a
likeness failure. The pick model is tri-state:

- **pending** — no pick entry (or `face_index: null`): the sample behaves as
  before ("needs pick" when multi-face, auto-subject when single-face).
- **picked** — `face_index: N`: the picked face is the subject (Phase 2e).
- **subject-absent** — `subject_absent: true`: you state that *no one in the
  picture is the subject*. Mutually exclusive with a face pick; the
  sanitizers (refs route + client) drop `face_index`/`twin_confirmed` from an
  absent entry.

An absent mark applies to any face-bearing sample (single- or multi-face);
failed/no-face samples cannot be marked. Resolution is instant
post-processing like a pick: the sample flips to the client-side
`subject_absent` status with `primary` cleared, so it leaves the likeness
medians, overlays, sorting, checkpoint stats and paired comparisons — a
stranger's low score no longer pollutes the likeness mean (previously a
single-face no-trigger sample was silently auto-counted as the subject).

What replaces it is the **trigger adherence** check, LOO-anchored per model
per source exactly like leakage: for every absent-marked sample, does any
face reach the model's own LOO band anyway?

- **leaked** — some face scored at or above the band: the subject likely
  appeared despite the prompt not asking for them (adherence failure).
- **borderline** — some face within the `0.10` resembles band below it.
- **clean** — every scored face is clearly below the band (strangers, as
  intended). A model that scored no face reports **unscored**, never clean.

Surfaces: the panel's **Trigger adherence** section (marked samples with
verdict chips + a prompt-# filter to batch-mark no-trigger prompts), the
"no one is the subject" button in the Multi-person samples section, the
summary table's `abs` bucket (`ok/amb/abs/fail`), the checkpoint table's
`absent` count, and the report's `leakage.adherence` block
(`marked` + per model/source `{scored, leaked, borderline, clean,
unscored}`). Absent multi-face samples no longer count as `unpicked_multi`;
they leave the leakage rate entirely (leakage is about non-subject faces
duplicating a picked subject — meaningless without one).

Report version 5 (v4 reports rebuild on first load after this change);
leakage block version 2. Both TS mirrors (`resolveSamplePicks`,
`absentPickFor`, `absenceVerdict` in `ui/src/utils/identityEval.ts`) and the
Python originals (`leakage.absent_pick`, `resolve_picks`, the adherence
block) are test-pinned to stay in lockstep.

## Multi-subject datasets

One dataset can hold several subjects (solo-A images, solo-B images, images
with both, images with strangers). Multi-subject mode partitions references
per subject and scores every face against every subject. It is opt-in:
single-subject jobs keep the v4 behavior byte-identical until the user
confirms a proposal.

- **Proposal** (`toolkit/identity_eval/subjects.py`, written to
  `subjects.json` by every refs discovery, best-effort): single-face images
  anchor per-model clustering (Otsu threshold on pairwise cosines,
  average-linkage agglomerative — single-linkage chains through one bridge
  pair, see the Phase 0 spike in `identity_eval_multi_subject_plan.md`).
  Every other face joins its best-matching subject; below-threshold faces,
  cross-model disagreements and same-image same-subject collisions go to a
  review queue. Subject ids stay stable across re-runs via anchor-overlap
  matching against the previous proposal. Models are never averaged. The
  clustering maintains its cross-cluster similarities incrementally, so a
  few hundred solo reference photos cost well under a second per model
  (re-averaging every pair on every merge was cubic).
- **Confirmation** (`selection.json`, version stays 1 — a bump would wipe
  selections): the panel's Subjects section shows the proposal; confirming
  writes `subjects: {confirmed: true, subjects: [{id, name}]}` and activates
  subjects mode. Corrections are per-face `face_subjects` maps on the
  ref entries (they win over the proposal at refset-build time, no re-run of
  discovery needed); only ids the proposal or the confirmation knows about
  are accepted, so no assignment can invent a subject no view can select.
  Unassigned faces stay out of the refsets. The section only appears for two
  or more proposed subjects: confirming one subject would just drop the
  unassigned faces from the reference set.
- **Scoring** (results v5, only in subjects mode): refsets are per subject
  per source with their own LOO bands; every sample face is scored against
  every subject (`scores[model][source][subject_id]`) and assigned by
  cross-model vote against the proposal thresholds. Two faces assigned to
  the same subject raise a duplication flag. `primary` keeps the legacy
  shape, taken from the assigned subject. `closest_ref` keeps the legacy
  nesting (`model -> source -> reference`) and adds which subject that
  reference belongs to. Refset `skipped` counts move to the source entry:
  exclusions, undetectable images and unassigned faces are not one subject's
  facts, so each subject's own `skipped` only reports its embedding
  failures.
- **Post-processing per subject**: `subjects.subject_view(results, id,
  picks)` transforms v5 results into the v4-shaped document for one subject
  (assignment acts as the default pick; user picks scoped via
  `sample_picks[].subject` override; unscoped picks apply unless the face
  belongs to another subject; unscoped absent marks apply to every view).
  A video keeps what the runner derived from the whole clip: the sample
  belongs to the view only when the clip's majority subject is that subject
  (or you picked it), `primary` stays the median over the frames assigned to
  it, `frame_spread` is untouched, and only the per-frame scores and
  `frame0` are cut down to the subject.
  Checkpoint reports, drift and leakage run unchanged on the view — a
  different subject's face carries its cross-subject scores, so the
  confusion signal rides the existing leakage levels. The compare worker
  takes `--subject N` and writes `checkpoint_report.subject<N>.json`, and
  refuses to build a pooled report from a v5 document (there are no pooled
  numbers to report). The compare and status routes take `?subject=N` and
  resolve it the same way: the requested id when it is a known subject, else
  the first confirmed one (then the first the results declare), so a v5
  document is never served to the v4-shaped consumers. The status route
  serves the view via the TS mirror `subjectView` in
  `ui/src/utils/identityEval.ts`.
- **UI**: the panel's Subjects section confirms the proposal and then
  switches the whole panel between confirmed subjects. The confirmation view
  shows **all** proposed assignments as face-crop grids grouped by subject
  (a lookalike false-accept auto-assigns with high confidence and would slip
  through a review-queue-only UI), with per-model confidence-margin chips
  (informative, not a filter) and a move dropdown on every face (a moved face
  can also be reset to the proposal's own assignment); the review queue keeps
  its assign dropdown and gains face crops plus an image-level exclude action,
  and every reference edit merges the entry it changes, so an exclusion or a
  face pick never drops that image's `face_subjects` overrides. Confirmed mode
  offers an "Edit subjects" flow that re-runs discovery so the proposal
  regenerates with the overrides marked confirmed; until then the panel merges
  `face_subjects` overrides client-side, the same merge the worker applies at
  refset-build time, and confirming always saves the partition the view is
  showing (a re-discovery that no longer proposes a confirmed subject asks before
  replacing the partition). An assignment is the *default* pick, not a pick: the face
  keeps its ring but cannot be un-picked — "mark Alice absent" is that
  statement — while a face you picked yourself can. Sample picks and absent
  marks carry the active subject's scope (shown in the pick UI, e.g. "mark
  Alice absent"), so one sample holds one decision per filename: correcting a
  sample for another subject replaces the first subject's pick or mark. Twin
  marks render on assigned samples too (they are read from the entry, not from
  a resolved pick); on video samples a pick still addresses the representative
  frame's faces — the scope selects *which subject* the pick answers for,
  not which frame, so no special video wording is needed. Sample cards carry
  a subject chip on the score overlay, the checkpoint section has a subject
  selector next to the model/source selectors, the subject choice persists
  per job like the device mode, and a banner asks for a re-run when
  confirmed subjects still show pre-confirmation (pooled) results.

Validation: Phase 0 spike on `datasets/test` (56 images, 82 faces) separated
both subjects with 100% anchor purity on both models, 68/68 assignments
correct against caption-derived ground truth, 8/9 strangers rejected (the
9th was a user-confirmed lookalike, caught by the collision rule), 73/73
cross-model agreement. See `identity_eval_multi_subject_plan.md`.

## Code map

- `toolkit/identity_eval/` — `detector.py` (SCRFD/YuNet), `arcface.py`,
  `sface.py` (incl. the SCRFD→YuNet landmark row conversion; landmark order
  verified by a real-model test), `scoring.py` (mean/max/LOO + filename
  parsing), `cache.py`, `refs.py` (discovery + selection incl. Phase 2e
  `sample_picks` and multi-subject `face_subjects`/`subjects`), `subjects.py`
  (proposal engine + `subject_view` + vote resolution), `device.py` (policy),
  `models.py` (discovery/status),
  `runner.py` (orchestration; refset membership + per-face `closest_ref`
  since results v3; video samples since v4; per-subject refsets/scoring since
  v5), `video.py` (frame targets,
  sequential decode, stills), `checkpoint_compare.py` (Phase 2b report builder +
  convergence heuristic + pick resolution, `subject_id` scope), `drift.py` (Phase 2d signals +
  pose estimate + generic bootstrap), `leakage.py` (Phase 2e levels, rates,
  flagged faces, scoped picks).
- `ui_scripts/identity_eval.py` — CLI worker (`--command refs|run|compare`,
  `compare --subject N` for per-subject reports).
- `ui/src/app/api/identity-eval/` — `refs` (GET/POST), `run`, `status`,
  `cancel`, `clear`, `compare` (GET report / POST category tags) routes;
  shared helpers in `ui/src/server/identityEval.ts`.
- UI: `IdentityEvalPanel.tsx` (side panel), `IdentityScoreOverlay.tsx`
  (card overlay), `IdentityCheckpointSection.tsx` (Phase 2b section),
  `IdentityRetentionGraph.tsx` (Phase 2c chart), `useIdentityEval.ts`
  (state/actions), pure logic in `ui/src/utils/identityEval.ts` and
  `ui/src/utils/identityCheckpoint.ts` (retention-series builder included);
  sorting + overlays integrated in `SampleImages.tsx` / `SampleImageCard.tsx`.
- Numbering: prompt numbers are shown 1-based, matching the sample grid's
  "Sample 1..N" column headers and the viewer's "Sample #" (`promptIdx + 1`).
  The stored `prompt_idx`, the `prompt_texts` / category keys and every
  comparison stay 0-based; identity labels go through `promptNumber` /
  `promptLabel` (`utils/identityEval.ts`), report pair ids through
  `formatPairId` (`utils/identityCheckpoint.ts`), and the trigger-adherence
  prompt box reads 1-based numbers and subtracts 1.

## Panel layout (why it is ordered this way)

The panel is an Operate surface: it opens mid-training, often reopened, so it
leads with the subject and the primary action instead of the method.

- **Header** — the subject, not the models: job name, a reference crop, the
  reference count and the discovered dataset folder. Model availability and
  the resolved device moved into the run bar as neutral chips.
- **Run bar** — reference source, device, Evaluate/Cancel, progress, the
  device Auto→resolved line with its warnings, and errors inline next to the
  controls (with a Re-sync action) instead of one shared banner at the top.
- **Next step** — one instruction computed by `nextStepHint()`
  (`utils/identityEval.ts`): references → run → subject picks → no-trigger
  marks → report → read the graph.
- **Three collapsible groups** (jump bar above them): References · Samples &
  picks · Checkpoints & retention. The checkpoint section leads with
  `checkpointHeadline()` — highest median, latest value and whether the
  paired CI makes the difference real — then the retention graph, then the
  drift warnings, then the tables.
- **Prompt categories** — the tag list folds behind a "Prompt tags · N of M
  tagged" summary, and the medians print as one row per checkpoint with one
  column per tag (the other orientation needs a column per checkpoint and
  overlapped into unreadable numbers in this rail; step labels carry "(EMA)"/
  "(raw)" on dual-save runs). ▲ marks the highest median in each column.
- **One count vocabulary** — `sampleCountsLabel()` prints `16 ok · 6 amb · 2
  abs` in both the live per-step table and the checkpoint table; zeros are
  hidden.
- **Colour means direction, never "statistically real"**: emerald = the later
  checkpoint is ahead, amber = the earlier one, gray = tied/insufficient. Red
  is reserved for errors and leakage; a low score is neutral, and an
  uninstalled model is not an alarm.
- **Full-resolution viewer** — carries the identity strip (status, per-face
  scores with levels, subject pick, twin mark, "no one is the subject"), so
  the "judge duplicates at full resolution" instruction lands somewhere the
  numbers exist.
- **State survives a reopen** — device, checkpoint model/source, retention
  weights and the category filter persist per job (`usePersistentState`), and
  closing with unsaved prompt tags asks before discarding them.

## Tests

- Python: `testing/integration/test_identity_eval.py` (pure logic always
  runs; real-model tests skip with a reason when weights/fixtures are absent),
  `testing/integration/test_identity_checkpoint_compare.py` (pairing,
  bootstrap CIs, categories, convergence, CLI — always runs) and
  `testing/integration/test_identity_drift.py` (pose fixtures, each signal's
  fire/control cases, determinism, wording rules, per-model separation) and
  `testing/integration/test_identity_video.py` (frame targets, sequential
  decode alignment on a synthetic mp4, median/spread, majority status rule,
  frame cache reuse, pose skip for video).
- UI: `ui/testing/identity-eval.test.ts` and
  `ui/testing/identity-checkpoint.test.ts` (`npx sucrase-node
  testing/<file>.test.ts`); the latter covers the retention-series builder
  (per-model separation, hollow flags for n < 5, band arrays, raw/EMA and
  category filters) and the drift helpers (filtering, hidden counts, kind
  labels that never invent verdicts). The former covers Phase 2e pick
  resolution, level classification (margin pinned to the Python constant)
  and sample-pick sanitizing; the freshness predicate covers the
  selection.json input.
- Manual checklist: run an evaluation during an active training run and
  confirm CPU was chosen and step time / VRAM are unaffected — verified
  live, user-confirmed 2026-10-13.
