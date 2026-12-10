"""DTO must survive copy.deepcopy: LazyFileList.get_for_load deep-copies pinned
file items, and an in-memory latent cache (cache_latents without
cache_latents_to_disk) pins items that hold DTO latents."""
import copy

import torch

from toolkit.dto import DTO


def test_deepcopy_keeps_type_values_and_extras():
    audio = torch.randn(3, 4)
    d = DTO(torch.randn(2, 5), audio=audio, num_frames=7, names=["a"])
    c = copy.deepcopy(d)
    assert isinstance(c, DTO)
    assert torch.equal(c.tensor, d.tensor)
    assert torch.equal(c.audio, audio)
    assert c.num_frames == 7 and c.names == ["a"]


def test_deepcopy_is_independent():
    d = DTO(torch.zeros(2, 2), audio=torch.zeros(3))
    c = copy.deepcopy(d)
    c.tensor.add_(1)
    c.audio.add_(1)
    c.names = None
    c.set("num_frames", 9)
    assert torch.count_nonzero(d.tensor) == 0
    assert torch.count_nonzero(d.audio) == 0
    assert d.get("num_frames") is None


def test_deepcopy_preserves_shared_references():
    shared = torch.ones(2)
    d = DTO(torch.zeros(2), a=shared, b=shared)
    holder = {"x": d, "y": d}
    c = copy.deepcopy(holder)
    assert c["x"] is c["y"]
    assert c["x"].a is c["x"].b


def test_deepcopy_inside_object():
    class Item:
        def __init__(self):
            self._encoded_latent = DTO(torch.randn(4, 8, 8), audio=torch.randn(2))

    it = Item()
    c = copy.deepcopy(it)
    assert isinstance(c._encoded_latent, DTO)
    assert torch.equal(c._encoded_latent.tensor, it._encoded_latent.tensor)


def test_deepcopy_keeps_requires_grad_and_dtype():
    d = DTO(torch.randn(3, dtype=torch.bfloat16).requires_grad_(), extra=torch.zeros(1, dtype=torch.int64))
    c = copy.deepcopy(d)
    assert c.dtype == torch.bfloat16 and c.requires_grad
    assert c.extra.dtype == torch.int64




def test_deepcopy_of_grad_dto_is_detached_from_the_source_graph():
    base = torch.randn(3, requires_grad=True)
    c = copy.deepcopy(DTO(base * 2, k=1))
    assert c.requires_grad and c.k == 1
    c.tensor.sum().backward()
    assert base.grad is None  # gradients never flow back into the original


def test_deepcopy_handles_extras_that_refer_back():
    d = DTO(torch.zeros(2))
    d.set("parts", [d])
    c = copy.deepcopy(d)
    assert c is not d
    assert c.parts[0] is c
