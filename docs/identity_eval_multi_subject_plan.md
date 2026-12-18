# Identity Eval: Multi-Subject Support (Plan)

Status: **Phases 0–4 implemented and verified; UI polish shipped** (face-grid
confirmation with move dropdowns, edit-after-confirm, subject-scoped picks,
subject chips/selectors, persisted subject, stale-results banner). Companion
to `docs/identity_eval.md`, which documents the shipped behavior (see its
"Multi-subject datasets" section).
This file keeps the design rationale and the Phase 0 spike evidence.

Implementation notes (what shipped vs this plan):

- Phase 1–2: `toolkit/identity_eval/subjects.py` (proposal engine,
  `subject_view`, `resolve_subject_votes`), runner integration (subjects.json
  on discovery, per-subject refsets, results v5, video support), refs.py
  schema helpers. Tests: `test_identity_subjects.py`,
  `test_identity_subjects_runner.py`.
- Phase 3: refs route serves `subjectsProposal` and accepts sanitized
  confirmations; status route serves per-subject views via `?subject=`;
  compare route takes `?subject=` with per-subject report files.
- Phase 4: `subject_view` + scoped picks (`resolve_picks`/`valid_pick`/
  `absent_pick`/`detect_leakage`/`build_checkpoint_report` gained
  `subject_id`); worker `compare --subject N`; TS mirrors in
  `ui/src/utils/identityEval.ts` (`subjectView`, scoped
  `samplePickFor`/`absentPickFor`/`resolveSamplePicks`); tests:
  `test_identity_subject_view.py`, `ui/testing/identity-subjects.test.ts`.
- Minimal UI (shipped, then polished per the UI handover doc):
  `SubjectsSection` in `IdentityEvalPanel.tsx` (confirmation with names +
  review-queue assignment dropdowns, then a subject selector that switches
  the whole panel; polish added all-assignment face grids with move
  dropdowns, an edit-after-confirm flow, scoped picks and subject chips).
  Hook: `useIdentityEval` gained subject state, `confirmSubjects`,
  `assignFaceSubject`.
- Review follow-ups (all resolved): `closest_ref` keeps the legacy
  `model -> source` nesting; the view keeps clip-level video numbers
  (`primary` median, `frame_spread`) and only cuts per-frame scores per
  subject; a v5 document is never served to v4 consumers (status/compare
  resolve a subject, `compare` refuses a pooled v5 report); clustering
  updates its affinity matrix incrementally (400 anchors: ~42s -> ~0.06s);
  the Subjects section needs two or more subjects; the review queue stays
  usable after confirmation; ids are validated against the proposal or the
  confirmation; per-subject refset `skipped` only counts its own failures;
  `clear` also removes the checkpoint reports.
- Verification: 177 Python tests + 64 UI tests pass, `tsc` clean on both
  configs, real-model E2E on `datasets/test` (discovery → proposal →
  confirm → v5 scoring → per-subject reports).
- Remaining: manual checklist (run during training, CPU policy unaffected)
  not yet re-verified for subjects mode.

## Goal

Score generated samples per subject when one dataset contains several
subjects: solo-A images, solo-B images, and images with both. The user confirms
an auto-proposed subject partition once; corrections stay possible everywhere.
Manual work is the exception, not the workflow.

## Why the current feature breaks

- `refs.py` pools every non-reg dataset image into one reference set.
- `runner.py:_build_refset` builds one embedding matrix per model per source,
  so the LOO band averages within-person (high) and cross-person (low) cosines
  into a meaningless middle value, and `mean(R @ g)` is diluted by the wrong
  subject's references.
- Multi-face references allow one `face_index` pick, so the second person in a
  two-person photo never enters the reference set.
- Sample picks (`sample_picks`) address one subject; checkpoint, drift and
  leakage statistics pool both subjects.

## Phase 0 results (spike on `datasets/test`, 2026-12-17)

Gate: **passed**, with one design correction and one expectation set.

Dataset: 56 images, 82 detected faces, 26 single-face anchors. Ground truth
derived from captions (the per-subject trigger token = A or B, plus
positional language); script and artifacts in `temp/` (gitignored):
`identity_spike.py`, `identity_spike_report.json`, `identity_spike_crops/`
(face crops grouped by proposed subject for eyeball review).

| Metric | ArcFace | SFace |
|---|---|---|
| Anchor clusters | [13, 13], 100% GT purity | [13, 13], 100% GT purity |
| Within-subject mean cosine | 0.645 | 0.665 |
| Cross-subject mean cosine | 0.052 | 0.161 |
| Assignments correct vs caption GT | 68/68 | 68/68 |
| Strangers correctly rejected to review | 8/9 | 8/9 |

Cross-model assignment agreement: 73/73, 0 disagreements.

Design correction: the first spike used single-linkage connected components
and ArcFace collapsed all 26 anchors into one cluster — one cross-subject pair
above the Otsu threshold (168/169 were below) chained everything together.
Average-linkage agglomerative clustering fixed it: a single bridge pair cannot
merge two groups when the average cross-cosine is low. The plan's clustering
step now specifies average linkage.

Expectation set: one stranger face (face 0 of a two-person photo in the test
set) scored above threshold against subject A on **both** models (0.271
ArcFace / 0.417 SFace) and was auto-assigned. The dataset owner confirmed the
two people in that photo genuinely resemble each other and that the second one
is not in the dataset. Best-effort auto-assignment will occasionally
false-accept a lookalike, so the confirmation UI must show **all** proposed
assignments, not only the low-confidence review queue. Margin between best and
runner-up does not separate this case (0.245), so confidence chips are
informative, not a filter.

Automatic safety net found in the spike: both faces of that photo were
assigned to the **same** subject, and that was the only same-image
same-subject collision in the whole dataset (both models, zero false
positives elsewhere). The proposal engine therefore sends both faces of any
same-image same-subject collision to the review queue regardless of
confidence — this rule alone would have caught the lookalike case.

## Design

### Proposal engine (new: `toolkit/identity_eval/subjects.py`)

Runs after reference discovery, cache-first. Detection and embeddings are
reused from `emb_cache`; no model reloads beyond what discovery loaded.

1. **Anchors.** Included single-face reference images (status `ok`, not
   excluded). Their faces are unambiguous.
2. **Clustering, per model.** Pairwise cosines among anchor embeddings. A
   deterministic threshold (Otsu split of the pairwise-cosine histogram)
   separates the same-person mode from the cross-person mode.
   Average-linkage agglomerative clustering, stopped at that threshold,
   produces the proposed subjects (single-linkage connected components were
   tried in the Phase 0 spike and chained through one bridge pair; see Phase
   0 results). Components with fewer than two members are uncertain and go to
   the review queue instead of becoming subjects.
3. **Assignment.** Every remaining reference face (multi-face images,
   uncertain anchors) joins the subject with the highest mean cosine to that
   subject's anchors. Confidence is the margin over the runner-up; below the
   floor it goes to the review queue. **Collision rule:** when two faces of
   the same image are assigned to the same subject, both go to the review
   queue regardless of confidence (Phase 0 spike: the only such collision in
   the dataset was a confirmed lookalike false-accept, zero false positives).
4. **Cross-model check.** ArcFace and SFace propose independently and are
   never averaged. Disagreement between them sends the face to review.
5. **Incremental.** Confirmed assignments in `selection.json` win over the
   proposal. Re-running discovery after new images were added only proposes
   for unassigned faces.

The engine emits a proposal document (per face key: proposed subject,
confidence, model agreement). It never writes confirmed state by itself.

### Confirmation and correction

The References group shows the proposed subjects as thumbnail groups with
confidence chips and a review queue. Actions: confirm all, move a face to
another subject, exclude a face, name a subject. Confirmed state lives in
`selection.json`.

Schema rules:

- `SELECTION_VERSION` stays 1. `load_selection` resets the file to defaults on
  a version mismatch, so a bump would wipe existing user selections. New
  fields are optional and additive.
- `training_refs` / `external_refs` entries gain an optional `face_subjects`
  map (`face_index -> subject id`). Entries without it behave as today.
- A new optional `subjects` section holds subject ids, optional names, and
  the confirmed flag.
- Once subjects mode is active, unassigned faces stay out of the refsets and
  are listed for review; nothing is silently pooled.

### Scoring (`runner.py`, results v4 -> v5)

- `_build_refset` runs per (source, subject). Each refset keeps its own hash,
  members and per-model LOO band.
- Every sample face is scored against every subject refset (one extra matrix
  product per subject). The face record stores per-subject scores plus the
  proposed assignment and its margin.
- Results version 5 nests the subject dimension under each source. Readers
  follow the established pattern (`kps` in v2, `closest_ref` in v3, video in
  v4): older documents lack the field and the UI hides subject features until
  re-run.
- Single-face sample: evaluated, assigned to its best-matching subject.
- Multi-face sample: each face assigned independently. Two faces assigned to
  the same subject raise a duplication flag for that subject (feeds leakage).
  Low-confidence assignments keep the sample `ambiguous` with a review entry.

### Picks and post-processing

- `sample_picks` entries gain an optional subject scope; a pick overrides the
  proposed assignment for that subject. Un-picking restores the proposal.
- `subject_absent` gains an optional subject scope (absent for one subject vs
  absent for all). Default stays "all".
- Checkpoint report, retention graph, drift signals and leakage rates run per
  subject, selected next to the existing model/source selectors. Report and
  leakage block versions bump; the compare route rebuilds stale caches as
  today.
- New signal: **cross-subject confusion**. A face assigned to subject A whose
  mean cosine against subject B's refset reaches B's own LOO band resembles
  the other subject (identity blend). Per model, LOO-anchored, provisional
  thresholds, same wording rules as Phase 2e/2f: the tool never asserts,
  "confirmed" and "clone" never appear.
- Both TS mirrors (`ui/src/utils/identityEval.ts`) and the Python originals
  stay test-pinned in lockstep, as the Phase 2f change established.

### UI surfaces

- References group: subject tabs, proposal confirmation, review queue, naming.
- Run bar: subject count chip next to the model chips.
- Sample cards and overlay: per-subject scores; inspection view shows a
  subject chip per face with an override action.
- Checkpoint section: subject selector beside model/source; retention graph
  and drift block follow it; leakage gains the confusion block.

## Phases

Each phase lands tests with it. Python: `testing/integration/test_identity_eval.py`
(pure logic always runs). UI: `ui/testing/identity-eval.test.ts` via
`npx sucrase-node`.

| Phase | Deliverable | Gate |
|---|---|---|
| 0 | Spike: offline script over a real two-subject dataset and its `emb_cache`; reports cluster separation, margins, cross-model agreement | **Done** — passed, see results above |
| 1 | `subjects.py` proposal engine, `selection.json` additive schema, refs command writes the proposal; synthetic-embedding tests | **Done** |
| 2 | Per-subject refsets and scoring in `runner.py`, results v5 | **Done** — real-model E2E verified |
| 3 | API routes (proposal GET, confirm POST) and the References confirmation UI | **Done** (minimal UI) |
| 4 | Sample assignment, pick subject scope, per-subject checkpoint/drift/leakage, confusion signal, overlays and selectors, TS mirrors | **Done** (Python + mirrors + minimal selector); confusion signal rides existing leakage levels |
| 5 | `docs/identity_eval.md` update, manual checklist (run during training, CPU policy unaffected) | **Docs done; manual checklist pending** |

## Open questions

1. Subject count: auto-detect (default) vs a user-declared expected count that
   guides merging/splitting.
2. External refs: same proposal-and-confirm flow as training refs (assumed
   yes).
3. Video samples: representative-frame faces get the same assignment
   treatment in Phase 4, or a follow-up.
4. Subject-absent scope semantics (per subject vs global) needs a UI wording
   pass before Phase 4.

## Non-goals

- Cross-model averaging or shared scales (never, same rule as everywhere).
- Changes to detector, embedders or the embedding cache format.
- Upstream submission; this remains a fork-only feature.
