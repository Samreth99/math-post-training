"""Chunked, checkpointed losses must equal their direct PyTorch definitions in value and gradient."""

import math

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from math_post_training import losses  # noqa: E402
from math_post_training.constants import ENDOFTEXT_ID, IM_END_ID  # noqa: E402


@pytest.fixture
def logits():
    torch.manual_seed(0)
    # 700 positions -> three chunks of 256, the last one partial
    return torch.randn(700, 300) * 3, torch.randn(700, 300) * 3


def test_reverse_kl_matches_definition(logits):
    s0, t = logits
    s = s0.clone().requires_grad_(True)
    loss = losses.reverse_kl_sum(s, t)
    loss.backward()
    s2 = s0.clone().requires_grad_(True)
    ls, lt = s2.log_softmax(-1), t.log_softmax(-1)
    ref = (ls.exp() * (ls - lt)).sum()
    ref.backward()
    assert torch.allclose(loss, ref, rtol=1e-5)
    assert torch.allclose(s.grad, s2.grad, rtol=1e-4, atol=1e-7)


def test_reverse_kl_is_zero_for_identical_distributions(logits):
    s, _ = logits
    assert losses.reverse_kl_sum(s, s.clone()).item() == pytest.approx(0.0, abs=1e-3)
    assert losses.reverse_kl_sum(s, torch.zeros_like(s)).item() > 0


@pytest.mark.parametrize("tau", [None, math.inf, 0.05, 1e-6])
def test_clipped_forward_kl_matches_kl_div(logits, tau):
    s0, t = logits
    s = s0.clone().requires_grad_(True)
    loss, raw, n_clip = losses.clipped_forward_kl_sum(s, t, tau)
    loss.backward()
    s2 = s0.clone().requires_grad_(True)
    kl = F.kl_div(s2.log_softmax(-1), t.log_softmax(-1), reduction="none", log_target=True)
    bound = math.inf if tau is None else tau
    ref = kl.clamp(max=bound).sum()
    ref.backward()
    assert torch.allclose(loss, ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(raw, kl.sum().detach(), rtol=1e-5)
    assert n_clip.item() == (kl.detach() > bound).sum().item()
    assert torch.allclose(s.grad, s2.grad, rtol=1e-4, atol=1e-7)
    assert not raw.requires_grad and not n_clip.requires_grad


def test_tiny_clip_reverses_the_gradient(logits):
    """With tau -> 0 only negative entries (student more confident than teacher) keep a gradient:
    the clipped loss can be negative and descent no longer moves the student toward the teacher."""
    s0, t = logits
    loss, raw, _ = losses.clipped_forward_kl_sum(s0, t, 1e-6)
    assert raw.item() > 0 and loss.item() < 0


def test_cross_entropy_matches_definition(logits):
    s0, _ = logits
    y = torch.randint(0, s0.shape[1], (s0.shape[0],))
    s = s0.clone().requires_grad_(True)
    loss = losses.cross_entropy_sum(s, y.tolist())
    loss.backward()
    s2 = s0.clone().requires_grad_(True)
    ref = F.cross_entropy(s2, y, reduction="sum")
    ref.backward()
    assert torch.allclose(loss, ref, rtol=1e-5)
    assert torch.allclose(s.grad, s2.grad, rtol=1e-4, atol=1e-7)


def test_bf16_inputs_are_computed_in_fp32(logits):
    s, t = logits
    out = losses.reverse_kl_sum(s.bfloat16(), t.bfloat16())
    assert out.dtype == torch.float32


def test_eos_swap_index():
    col = losses.eos_swap_index(151_669)
    assert col[ENDOFTEXT_ID] == IM_END_ID and col[IM_END_ID] == ENDOFTEXT_ID
    assert col[0] == 0 and col[-1] == 151_668
    small = losses.eos_swap_index(6, student_eos=1, teacher_eos=4)
    assert small.tolist() == [0, 4, 2, 3, 1, 5]
    t = torch.arange(6.0)[None]
    assert t[:, small].tolist() == [[0.0, 4.0, 2.0, 3.0, 1.0, 5.0]]
