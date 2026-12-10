"""train.background_kept (toolkit/token_thinning.py) and its Krea 2 gather (krea2/src/pipeline.py)."""
import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit.token_thinning import (  # noqa: E402
    BackgroundKeep, apply_keep_weight, keep_share, plan_background_keep, preservation_mse_kept, step_generator,
)


def _person(h=32, w=32, box=(8, 8, 16, 16)):
    m = torch.zeros(h, w)
    y0, x0, y1, x1 = box
    m[y0:y1, x0:x1] = 1.0
    return m


# ---------------------------------------------------------------- selector

def test_keep_share_values():
    assert keep_share(None) is None
    assert keep_share(1) is None
    assert keep_share(0.25) == 0.25
    with pytest.raises(ValueError):
        keep_share(0)
    with pytest.raises(ValueError):
        keep_share(-0.5)


def test_core_has_subject_and_ring():
    # latent 32x32, patch 2 -> 16x16 tokens; person latent rows 8..15 -> tokens 4..7, ring 2 -> 2..9
    plan = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(0, 1))
    core = torch.zeros(256, dtype=torch.bool)
    core[plan.core_idx] = True
    core = core.view(16, 16)
    assert core[2:10, 2:10].all()
    assert int(core.sum()) == 64
    assert plan.n_bg == 256 - 64


def test_mask_any_resolution_and_shape():
    small = _person(8, 8, (2, 2, 4, 4))               # same region at a quarter of the size
    a = plan_background_keep(_person(), (32, 32), 2, 0.5, step_generator(0, 1))
    b = plan_background_keep(small[None, None], (32, 32), 2, 0.5, step_generator(0, 1))
    assert torch.equal(a.core_idx, b.core_idx)


def test_no_person_or_no_background_runs_whole():
    assert plan_background_keep(torch.zeros(32, 32), (32, 32), 2, 0.25, step_generator(0, 1)) is None
    assert plan_background_keep(torch.ones(32, 32), (32, 32), 2, 0.25, step_generator(0, 1)) is None


def test_selection_depends_only_on_seed_and_step():
    torch.manual_seed(123)
    a = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(7, 40))
    before = torch.rand(1)
    torch.manual_seed(123)
    b = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(7, 40))
    after = torch.rand(1)
    assert torch.equal(a.order, b.order)
    assert torch.equal(before, after)                 # global RNG untouched
    c = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(7, 41))
    assert not torch.equal(a.order, c.order)


def test_select_rounds_to_fill_padding():
    plan = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(0, 1))
    keep = plan.select(text_len=10, round_to=32)
    want = 64 + round(0.25 * 192)                     # 112 -> 10 + 112 = 122 -> 128
    assert keep.numel() == 128 - 10 >= want
    assert (keep.numel() + 10) % 32 == 0
    assert torch.equal(keep, keep.sort().values)
    assert set(plan.core_idx.tolist()) <= set(keep.tolist())


def test_select_returns_none_when_rounding_keeps_all():
    plan = plan_background_keep(_person(), (32, 32), 2, 0.9, step_generator(0, 1))
    assert plan.select(text_len=20, round_to=256) is None   # 64 + 173 + 20 = 257 -> 512: past the picture
    assert plan.loss_weight() is None


def test_loss_weight_unbiased_and_plain():
    plan = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(0, 1))
    plan.select(text_len=0, round_to=1)
    w = plan.loss_weight(reweight=True)
    assert w.shape == (1, 1, 32, 32)
    tok = w[0, 0, ::2, ::2].flatten()
    core = torch.zeros(256, dtype=torch.bool)
    core[plan.core_idx] = True
    assert torch.all(tok[core] == 1.0)
    # background mass matches the whole background's: sum over kept of n_bg/n_kept == n_bg
    assert float(tok[~core].sum()) == pytest.approx(plan.n_bg)
    assert int((tok[~core] > 0).sum()) == plan.n_bg_kept == 48
    plain = plan.loss_weight(reweight=False)[0, 0, ::2, ::2].flatten()
    assert set(plain.unique().tolist()) == {0.0, 1.0}


def test_apply_keep_weight_keeps_full_denominator():
    shape = (1, 4, 4, 4)
    kw = torch.zeros(1, 1, 4, 4)
    kw[..., :2, :] = 1.0
    num, den = apply_keep_weight(None, None, kw, shape, "cpu")
    assert num.shape == shape and float(num.sum()) == 32
    assert float(den.sum()) == 64                     # whole picture
    vw = torch.full(shape, 0.5)
    num, den = apply_keep_weight(vw, None, kw, shape, "cpu")
    assert float(den.sum()) == 32 and float(num.sum()) == 16
    nw = torch.ones(shape)
    num, den = apply_keep_weight(vw, nw, kw, shape, "cpu")
    assert den is nw


def test_unbiased_reduction_matches_in_expectation():
    """Averaged over many steps, the reweighted thinned loss equals the whole picture's loss."""
    from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
    torch.manual_seed(0)
    loss = torch.rand(1, 4, 32, 32)
    full, _ = SDTrainer._per_sample_weighted_mean(loss, None, None)
    acc = 0.0
    n = 400
    for step in range(n):
        plan = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(0, step))
        plan.select(text_len=0, round_to=1)
        num, den = apply_keep_weight(None, None, plan.loss_weight(True), loss.shape, "cpu")
        v, _ = SDTrainer._per_sample_weighted_mean(loss, num, den)
        acc += float(v)
    assert acc / n == pytest.approx(float(full), rel=0.02)


# ---------------------------------------------------------------- Krea 2 gather

def _tiny_dit():
    from extensions_built_in.diffusion_models.krea2.src.mmdit import SingleMMDiTConfig, SingleStreamDiT
    cfg = SingleMMDiTConfig(features=64, tdim=16, txtdim=32, heads=2, multiplier=2, layers=2, patch=2,
                            channels=4, txtlayers=1, txtheads=2, txtkvheads=2)
    torch.manual_seed(0)
    return SingleStreamDiT(cfg).eval()


def test_krea2_gather_matches_masked_full_run():
    from extensions_built_in.diffusion_models.krea2.src.pipeline import predict_velocity, prepare
    from einops import rearrange
    dit = _tiny_dit()
    torch.manual_seed(1)
    lat = torch.randn(1, 4, 32, 32)
    t = torch.tensor([0.6])
    ctx = torch.randn(1, 7, 32)
    tmask = torch.ones(1, 7, dtype=torch.long)
    tmask[:, -2:] = 0
    plan = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(0, 3))
    with torch.no_grad():
        thin = predict_velocity(dit, lat, t, ctx, tmask, token_keep=plan)
        keep = plan.keep
        assert keep is not None and keep.numel() < 256
        # reference: the whole sequence with the dropped image tokens masked out as keys
        img, pos, mask = prepare(lat, 7, 2, tmask)
        drop = torch.ones(256, dtype=torch.bool)
        drop[keep] = False
        mask = mask.clone()
        mask[:, 7:][:, drop] = False
        ref = dit(img=img, context=ctx.reshape(1, 7, 1, 32), t=t, pos=pos, mask=mask)
    thin_tok = rearrange(thin, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)
    torch.testing.assert_close(thin_tok[:, keep], ref[:, keep], rtol=1e-4, atol=1e-5)
    assert torch.all(thin_tok[:, drop] == 0)


def test_krea2_keep_all_equals_ordinary_path():
    from extensions_built_in.diffusion_models.krea2.src.pipeline import predict_velocity
    dit = _tiny_dit()
    torch.manual_seed(2)
    lat = torch.randn(1, 4, 32, 32)
    t = torch.tensor([0.3])
    ctx = torch.randn(1, 20, 32)                      # 64 core + 173 bg + 20 text = 257 -> 512: every token
    tmask = torch.ones(1, 20, dtype=torch.long)
    plan = plan_background_keep(_person(), (32, 32), 2, 0.9, step_generator(0, 3))
    with torch.no_grad():
        a = predict_velocity(dit, lat, t, ctx, tmask)
        b = predict_velocity(dit, lat, t, ctx, tmask, token_keep=plan)
    assert plan.keep is None
    torch.testing.assert_close(a, b)


def test_krea2_gather_carries_gradient_to_kept_tokens_only():
    from extensions_built_in.diffusion_models.krea2.src.pipeline import predict_velocity
    dit = _tiny_dit()
    lat = torch.randn(1, 4, 32, 32, requires_grad=True)
    plan = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(0, 5))
    out = predict_velocity(dit, lat, torch.tensor([0.5]), torch.randn(1, 4, 32),
                           torch.ones(1, 4, dtype=torch.long), token_keep=plan)
    out.pow(2).sum().backward()
    g = lat.grad.abs().sum(1)[0, ::2, ::2].flatten()
    dropped = torch.ones(256, dtype=torch.bool)
    dropped[plan.keep] = False
    assert torch.all(g[dropped] == 0) and torch.all(g[~dropped] > 0)


def test_krea2_gather_refuses_batch_and_mismatch():
    from extensions_built_in.diffusion_models.krea2.src.pipeline import predict_velocity
    dit = _tiny_dit()
    plan = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(0, 5))
    with pytest.raises(ValueError):
        predict_velocity(dit, torch.randn(2, 4, 32, 32), torch.tensor([0.5, 0.5]), torch.randn(2, 4, 32),
                         torch.ones(2, 4, dtype=torch.long), token_keep=plan)
    with pytest.raises(ValueError):
        predict_velocity(dit, torch.randn(1, 4, 16, 16), torch.tensor([0.5]), torch.randn(1, 4, 32),
                         torch.ones(1, 4, dtype=torch.long), token_keep=plan)


# ---------------------------------------------------------------- bind (allowlist)

def _fake_trainer(**over):
    from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
    tc = SimpleNamespace(background_kept=0.25, background_kept_reweight=True, batch_size=1, do_cfg=False,
                         match_noise_norm=False, correct_pred_norm=False, train_turbo=False,
                         inverted_mask_prior=False, loss_type="mse", timestep_type="sigmoid",
                         diffusion_feature_extractor_path=None)
    for k, v in over.pop("train", {}).items():
        setattr(tc, k, v)
    t = SimpleNamespace(
        train_config=tc, model_config=SimpleNamespace(arch=over.pop("arch", "krea2")),
        sd=SimpleNamespace(is_edit=False, dopsd_settings=over.pop("dopsd", SimpleNamespace(enabled=False))), dfe=None, do_guided_loss=False,
        isolation_config=None, subject_mask_config=SimpleNamespace(enabled=over.pop("sm", True)),
        datasets=over.pop("datasets", []),
        _depth_loss_active=lambda: False, _normal_loss_active=lambda: False,
        _body_proportion_loss_active=lambda: False, _face_identity_loss_active=over.pop("face", lambda: False),
        _body_shape_loss_active=lambda: False, _vae_anchor_loss_active=lambda: False,
    )
    return t, SDTrainer._bind_background_keep


def test_bind_accepts_krea2_with_subject_mask():
    t, bind = _fake_trainer()
    bind(t)
    assert t._background_keep_stats["steps"] == 0


@pytest.mark.parametrize("over, needle", [
    (dict(arch="moss_image"), "Krea 2 only"),
    (dict(train=dict(batch_size=2)), "batch_size"),
    (dict(train=dict(match_noise_norm=True)), "match_noise_norm"),
    (dict(face=lambda: True), "face_identity"),
    (dict(sm=False), "no masks"),
    (dict(dopsd=SimpleNamespace(enabled=True)), "D-OPSD"),
])
def test_bind_refuses(over, needle):
    t, bind = _fake_trainer(**over)
    with pytest.raises(ValueError, match=needle):
        bind(t)


def test_bind_accepts_dataset_masks_without_subject_mask():
    t, bind = _fake_trainer(sm=False, datasets=[SimpleNamespace(mask_path="x", alpha_mask=False)])
    bind(t)


def test_bind_off_is_noop():
    t, bind = _fake_trainer(train=dict(background_kept=None), arch="sdxl")
    bind(t)
    assert not hasattr(t, "_background_keep_stats")


# ---------------------------------------------------------------- one plan per step, preservation loss

def test_first_select_fixes_the_set_for_every_pass():
    plan = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(0, 1))
    a = plan.select(text_len=3, round_to=32)          # prior pass: blank prompt
    b = plan.select(text_len=27, round_to=32)         # primary: a longer caption
    assert b is a
    none_plan = plan_background_keep(_person(), (32, 32), 2, 0.9, step_generator(0, 1))
    assert none_plan.select(text_len=20, round_to=256) is None
    assert none_plan.select(text_len=0, round_to=1) is None   # stays whole for the step


def test_preservation_mse_kept_unbiased():
    torch.manual_seed(4)
    s, r = torch.randn(1, 4, 32, 32), torch.randn(1, 4, 32, 32)
    full = torch.nn.functional.mse_loss(s, r)
    acc, n = 0.0, 400
    for step in range(n):
        plan = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(1, step))
        keep = plan.select(text_len=0, round_to=1)
        drop = torch.ones(256, dtype=torch.bool)
        drop[keep] = False
        dm = drop.view(1, 1, 16, 16).repeat_interleave(2, 2).repeat_interleave(2, 3)
        # what the thinned passes return: zeros on dropped rows in both
        acc += float(preservation_mse_kept(s.masked_fill(dm, 0), r.masked_fill(dm, 0), plan.loss_weight(True)))
    assert acc / n == pytest.approx(float(full), rel=0.03)


def test_krea2_prior_and_primary_share_tokens_across_text_lengths():
    from extensions_built_in.diffusion_models.krea2.src.pipeline import predict_velocity
    dit = _tiny_dit()
    lat = torch.randn(1, 4, 32, 32)
    plan = plan_background_keep(_person(), (32, 32), 2, 0.25, step_generator(0, 9))
    with torch.no_grad():
        blank = predict_velocity(dit, lat, torch.tensor([0.5]), torch.randn(1, 2, 32),
                                 torch.ones(1, 2, dtype=torch.long), token_keep=plan)
        cap = predict_velocity(dit, lat, torch.tensor([0.5]), torch.randn(1, 30, 32),
                               torch.ones(1, 30, dtype=torch.long), token_keep=plan)
    zb = (blank.abs().sum(1) == 0)
    zc = (cap.abs().sum(1) == 0)
    assert torch.equal(zb, zc) and bool(zb.any())
