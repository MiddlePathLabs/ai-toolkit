# Optimizers and adaptive learning rate

Optimizers added or changed in this fork, and per-image adaptive learning rate.

## Per-image adaptive learning rate

`per_image_adaptive_lr` tracks each dataset image's loss trend across update windows, with logging, warmup windows (`per_image_adaptive_lr_warmup_windows`), resolution-aware adjustment scaling, and an observation-only `per_image_adaptive_lr_stats_only` mode. The default `train.per_image_adaptive_lr_mode: loss` applies the advertised sample weight to the joint visual/audio objective once; the experimental `lr` mode leaves loss terms unchanged and scales the whole successful optimizer update. Audio tuning is therefore also affected by dataset mix and `train.audio_loss_multiplier`; `num_repeats` changes sampling frequency and is not a loss multiplier.

## Rose optimizer

Stateless `rose` optimizer (`toolkit/optimizers/rose.py`), usable like any other optimizer in the config.

## Muon optimizer

`train.optimizer: muon` (`toolkit/optimizers/muon.py`). Uses `torch.optim.Muon` when every parameter is 2D and a vendored copy for the rest (biases, norms, conv factors); defaults are RMS-matched to AdamW so existing learning rates carry over. Classified for adaptive-LR scaling (`group_lr` / `step`) and grad-none masking, exposed in the SimpleJob optimizer dropdown, and whitelisted for identity isolation. When every parameter is 2D the update runs as BatchedMuon — the Newton-Schulz iterations batched over same-shaped matrices (port of Fizgig #221, v9.2.0), ≈13× faster than the per-matrix loop, which cost ~0.33 s of a MOSS batch-3 step on an RTX 5090; parity with `torch.optim.Muon` is regression-tested across nesterov / weight-decay / LR-adjust variants.

## CAME optimizer

`train.optimizer: came` (`toolkit/optimizers/came.py`, vendored from the official MIT implementation). Confidence-guided Adaptive Memory Efficient optimization — Adafactor's factored second-moment state (row + column vectors instead of full matrices) plus a confidence-guided step that divides by how unsteady the update has been. It runs at the learning rate it is given — group LR drives the step exactly as in AdamW, so adaptive LR and `per_image_adaptive_lr_mode: lr` apply — but, the inverse of Muon's guarantee above, **rates do not carry over 1:1**: where the update holds steady CAME's steps grow, running larger than AdamW's at the same rate. Start from Fizgig's evidence rather than AdamW rates (port of Fizgig #416, v9.9.0: every Style preset they ship moved to CAME at a fixed 5e-5 — on 8-image style sets Muon at 5e-5 learned no style in 50 epochs where CAME had it by epoch 10–20; Z-Image Base was their one CAME failure and kept Muon). Classified for adaptive-LR scaling (`group_lr` / `step`) and grad-none masking, exposed in the SimpleJob optimizer dropdown, and **not** whitelisted for identity isolation (which admits adamw / rose / muon only). `optimizer_params.eps` may be a scalar — the factory expands it to CAME's `(eps, 1e-16)` pair — or the `(eps_sq_grad, eps_instability)` 2-tuple itself; `lr` must be > 0 and the factory rejects a non-positive rate by name.

## Automagic v5

`train.optimizer: automagic5` comes from upstream, which calls it experimental and still in development. It sets its own learning rate from how consistently the gradients agree with recent updates. It is in the UI's optimizer list; v4 can only be set in the config file.

## Automagic v4 optimizer runtime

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
Identity isolation is restricted to AdamW, Rose and Muon.
