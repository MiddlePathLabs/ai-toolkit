import pytest
import torch

from toolkit.optimizer import get_optimizer
from toolkit.optimizers.came import CAME
from toolkit.optimizer_runtime import OptimizerRuntimeAdapter


def test_factory_builds_came_with_given_lr():
    model = torch.nn.Linear(4, 4)  # 2D weight + 1D bias: factored + unfactored paths
    opt = get_optimizer(model.parameters(), 'came', 5e-5, {})
    assert type(opt) is CAME
    assert opt.param_groups[0]['lr'] == pytest.approx(5e-5)
    assert opt.param_groups[0]['betas'] == (0.9, 0.999, 0.9999)


def test_factory_passes_param_groups_through_came():
    # krea2/H3 style: param-group dicts with per-group learning rates.
    w1 = torch.nn.Parameter(torch.randn(4, 4))
    w2 = torch.nn.Parameter(torch.randn(8))
    groups = [
        {'params': [w1], 'lr': 5e-5},
        {'params': [w2], 'lr': 1e-4},
    ]
    opt = get_optimizer(groups, 'came', 5e-5, {})
    assert [g['lr'] for g in opt.param_groups] == pytest.approx([5e-5, 1e-4])


def test_came_steps_factored_and_unfactored_params():
    torch.manual_seed(0)
    linear = torch.nn.Linear(4, 4)     # 2D weight -> factored state
    conv = torch.nn.Conv2d(3, 4, 3)    # 4D weight + 1D bias -> factored / unfactored
    params = list(linear.parameters()) + list(conv.parameters())
    before = [p.detach().clone() for p in params]
    opt = get_optimizer(params, 'came', 1e-3, {})
    x = torch.randn(2, 4)
    y = torch.randn(2, 4)
    z = torch.randn(2, 3, 8, 8)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        (torch.nn.functional.mse_loss(linear(x), y) + conv(z).sum()).backward()
        opt.step()

    changed = any(not torch.equal(b, p) for b, p in zip(before, params))
    finite = all(torch.isfinite(p).all() for p in params)
    assert changed, "CAME step did not change any parameter"
    assert finite, "CAME step produced non-finite parameters"
    # Factored (>=2D) params carry the row/col factored state; 1D params the
    # unfactored exp_avg_sq.
    for p in params:
        state = opt.state[p]
        assert 'exp_avg' in state
        if p.ndim >= 2:
            assert 'exp_avg_sq_row' in state and 'exp_avg_sq_col' in state
            assert 'exp_avg_res_row' in state and 'exp_avg_res_col' in state
        else:
            assert 'exp_avg_sq' in state


def test_came_factored_state_is_smaller_than_exp_avg_sq():
    # The memory-efficient point of CAME: a 2D param's second-moment state is
    # row + col vectors, not the full matrix AdamW/Adafactor-unfactored keeps.
    p = torch.nn.Parameter(torch.randn(64, 32))
    opt = CAME([p], lr=1e-4)
    p.grad = torch.randn(64, 32)
    opt.step()
    state = opt.state[p]
    factored = sum(state[k].numel() for k in
                   ('exp_avg_sq_row', 'exp_avg_sq_col', 'exp_avg_res_row', 'exp_avg_res_col'))
    assert factored == 2 * (64 + 32)
    assert factored < p.numel()


def test_came_runs_at_the_rate_it_is_given():
    # The constructor asserts lr > 0, so a zero rate is written the way
    # adaptive LR / a scheduler would write it: into the group after build.
    p = torch.nn.Parameter(torch.zeros(8, 4))
    opt = CAME([p], lr=1e-4)
    opt.param_groups[0]['lr'] = 0.0
    p.grad = torch.ones(8, 4)
    opt.step()
    assert torch.equal(p.detach(), torch.zeros(8, 4)), "lr=0 group moved the parameter"

    opt.param_groups[0]['lr'] = 2e-4
    before = p.detach().clone()
    p.grad = torch.ones(8, 4)
    opt.step()
    assert not torch.equal(p.detach(), before), "lr=2e-4 group did not move the parameter"
    # Sign guard: with a positive gradient the applied update is positive, so
    # the parameter must decrease (an inverted add_ would pass every check above).
    assert (p.detach() < before).all(), "positive gradient must decrease the parameter"


def test_came_accepts_bf16_grads():
    # Upstream casts fp16/bf16 grads to float before its state maths; a pure
    # bf16 LoRA training run must not break on state initialization.
    p = torch.nn.Parameter(torch.randn(8, 4, dtype=torch.bfloat16))
    opt = CAME([p], lr=1e-4)
    before = p.detach().clone()
    p.grad = torch.randn(8, 4, dtype=torch.bfloat16)
    opt.step()
    assert not torch.equal(p.detach(), before)
    assert torch.isfinite(p).all()


def test_factory_rejects_non_positive_lr_with_a_message():
    # The vendored constructor only asserts lr > 0 (bare, and gone under
    # python -O); the factory is the boundary users hit, so it owns the
    # contract: a named ValueError, not a message-less AssertionError.
    p = torch.nn.Parameter(torch.zeros(4, 4))
    for bad in (0.0, -1e-4):
        with pytest.raises(ValueError, match="lr > 0"):
            get_optimizer([p], 'came', bad, {})


def test_factory_expands_scalar_eps_and_validates_shape():
    # Every sibling branch takes a scalar eps, so {eps: 1e-6} is what a
    # hand-written config naturally carries; it must build AND step rather
    # than die on group["eps"][0] with a TypeError.
    p = torch.nn.Parameter(torch.zeros(8, 4))
    opt = get_optimizer([p], 'came', 1e-4, {'eps': 1e-6})
    assert opt.param_groups[0]['eps'] == (1e-6, 1e-16)
    p.grad = torch.randn(8, 4)
    opt.step()
    assert torch.isfinite(p).all()

    opt = get_optimizer([p], 'came', 1e-4, {'eps': (1e-30, 1e-16)})
    assert opt.param_groups[0]['eps'] == (1e-30, 1e-16)

    with pytest.raises(ValueError, match=r"\(eps_sq_grad, eps_instability\) pair"):
        get_optimizer([p], 'came', 1e-4, {'eps': (1e-30, 1e-16, 1e-5)})
    with pytest.raises(ValueError, match=r"\(eps_sq_grad, eps_instability\) pair"):
        get_optimizer([p], 'came', 1e-4, {'eps': 'nope'})


def test_came_rejects_sparse_grads():
    p = torch.nn.Parameter(torch.zeros(4, 4))
    opt = CAME([p], lr=1e-4)
    i = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    p.grad = torch.sparse_coo_tensor(i, torch.ones(4), (4, 4))
    with pytest.raises(RuntimeError, match="sparse"):
        opt.step()


def test_came_group_lr_window_scales_update_and_restores_lr():
    # With weight decay off, CAME's applied update is exactly proportional to
    # group lr (update.mul_(group["lr"]); the update path is lr-independent),
    # so a 0.5 step scale must halve the parameter delta and restore the lr.
    def run(scale):
        torch.manual_seed(7)
        model = torch.nn.Linear(8, 8, bias=False)
        opt = get_optimizer(model.parameters(), 'came', 1e-3, {'weight_decay': 0.0})
        adapter = OptimizerRuntimeAdapter.inspect(opt, optimizer_type='came')
        x = torch.randn(4, 8)
        y = torch.randn(4, 8)
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(model(x), y).backward()
        before = model.weight.detach().clone()
        adapter.begin_window(opt, scale)
        assert opt.param_groups[0]['lr'] == pytest.approx(1e-3 * scale)
        opt.step()
        adapter.end_window(opt)
        assert opt.param_groups[0]['lr'] == pytest.approx(1e-3)
        return model.weight.detach() - before

    full = run(1.0)
    half = run(0.5)
    assert torch.allclose(half * 2.0, full, atol=1e-7), \
        "CAME group-lr window did not scale the update faithfully"


def test_came_grad_none_mask_skips_inactive_params():
    torch.manual_seed(3)
    w1 = torch.nn.Parameter(torch.randn(4, 4))
    w2 = torch.nn.Parameter(torch.randn(4))
    before1 = w1.detach().clone()
    before2 = w2.detach().clone()
    opt = get_optimizer([w1, w2], 'came', 1e-2, {'weight_decay': 0.0})
    adapter = OptimizerRuntimeAdapter.inspect(opt, optimizer_type='came')

    w1.grad = torch.randn(4, 4)
    w2.grad = torch.randn(4)
    adapter.begin_window(opt, 1.0, active_params=[w2])
    opt.step()
    adapter.end_window(opt)

    assert torch.equal(w1.detach(), before1), "inactive param moved under grad_none mask"
    assert not torch.equal(w2.detach(), before2), "active param did not move"


def test_admission_and_fused_backward_know_came():
    from toolkit.admission import _known_step_scale_support
    from toolkit.optimizer_runtime import known_fused_backward_from_config
    assert _known_step_scale_support({'optimizer': 'came'}) is True
    assert known_fused_backward_from_config('came') is False
