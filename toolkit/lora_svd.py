"""Weight-only LoRA linear algebra: exact SVD of each module's weight change,
without the base model and without forming the dense out x in matrix for plain
LoRA pairs.

For a LoRA pair the change is dW = scale * B @ A with rank <= r, so its SVD
follows from two thin QR factorisations and an r x r SVD. LoKR and LoHa changes
are full rank in general, so they are built densely and SVD'd.

Used by scripts/lora_resize.py (rank reduction) and scripts/lora_profile.py
(per-block size and rank usage). Method ported from Fizgig's
families/extract.py and families/block_profile.py (Apache-2.0, Copyright 2026
Peter Neill; see docs/licenses/Fizgig-NOTICE.txt); the key handling here is format-agnostic instead of per-model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

# down/up suffix pairs, in the naming styles a file can use
_PAIR_STYLES = {
    "lora_down": "lora_up",   # kohya / LyCORIS LoCon
    "lora_A": "lora_B",       # diffusers / ai-toolkit (raw PEFT state dicts add .default; not read)
}
_DOWN_RE = re.compile(r"^(.*)\.(lora_down|lora_A)\.weight$")
_LOKR_RE = re.compile(r"^(.*)\.lokr_(w1|w1_a|w2|w2_a)$")
_LOHA_RE = re.compile(r"^(.*)\.hada_w1_a$")
_HASH_KEYS = ("sshs_model_hash", "sshs_legacy_hash", "modelspec.hash_sha256")


@dataclass
class AdapterModule:
    stem: str
    kind: str                      # "lora" | "lokr" | "loha"
    style: Optional[str] = None    # "lora_down" | "lora_A" for kind == "lora"
    keys: List[str] = field(default_factory=list)   # every key of the module
    note: Optional[str] = None     # why it can't be handled, if it can't


def _is_module_part(rest: str) -> bool:
    """Whether a key remainder after '<stem>.' is one of an adapter module's own tensors."""
    head = rest.split(".")[0]
    return (
        rest in ("alpha", "dora_scale", "magnitude", "lora_magnitude_vector")
        or head in ("lora_down", "lora_up", "lora_A", "lora_B", "lora_mid")
        or head.startswith(("lokr_", "hada_"))
    )


def find_modules(keys) -> List[AdapterModule]:
    """Every adapter module in a state dict's keys, sorted by stem."""
    keys = set(keys)
    by_stem: Dict[str, AdapterModule] = {}
    for k in keys:
        m = _DOWN_RE.match(k)
        if m:
            stem, down = m.group(1), m.group(2)
            if f"{stem}.{_PAIR_STYLES[down]}.weight" in keys:
                by_stem[stem] = AdapterModule(stem, "lora", style=down)
            continue
        m = _LOKR_RE.match(k)
        if m and m.group(1) not in by_stem:
            by_stem[m.group(1)] = AdapterModule(m.group(1), "lokr")
            continue
        m = _LOHA_RE.match(k)
        if m and m.group(1) not in by_stem:
            by_stem[m.group(1)] = AdapterModule(m.group(1), "loha")
    for k in keys:
        for stem in (k.rsplit(".", 2)[0], k.rsplit(".", 1)[0]):
            mod = by_stem.get(stem)
            if mod is not None and _is_module_part(k[len(stem) + 1:]):
                mod.keys.append(k)
                break
    for mod in by_stem.values():
        mod.keys.sort()
        if mod.kind == "lokr" and f"{mod.stem}.lokr_t2" in keys:
            mod.note = "LoKR with a CP (Tucker) core is not supported"
        if mod.kind == "loha" and any(f"{mod.stem}.hada_t{i}" in keys for i in (1, 2)):
            mod.note = "LoHa with a CP (Tucker) core is not supported"
        if mod.kind == "lora" and f"{mod.stem}.lora_mid.weight" in keys:
            mod.note = "LoCon with a Tucker mid weight is not supported"
    return [by_stem[s] for s in sorted(by_stem)]


def _alpha(get, stem: str) -> Optional[float]:
    t = get(f"{stem}.alpha")
    return None if t is None else float(t.float().item())


def lora_factors(get, mod: AdapterModule) -> Tuple[torch.Tensor, torch.Tensor, float, tuple, tuple]:
    """(A [r, in], B [out, r], scale, down shape, up shape) of a LoRA pair, flattened
    to 2-D for conv layers; scale = alpha / r (1 when the file stores no alpha)."""
    down = get(f"{mod.stem}.{mod.style}.weight")
    up = get(f"{mod.stem}.{_PAIR_STYLES[mod.style]}.weight")
    r = down.shape[0]
    alpha = _alpha(get, mod.stem)
    scale = 1.0 if alpha is None else alpha / r
    return down.reshape(r, -1), up.reshape(up.shape[0], -1), scale, tuple(down.shape), tuple(up.shape)


def _lyco_scale(get, stem: str, low_rank: Optional[int]) -> float:
    """LyCORIS scale: alpha / dim for a decomposed factor, 1 when both factors are full."""
    alpha = _alpha(get, stem)
    if low_rank is None or alpha is None or alpha == 0:
        return 1.0
    return alpha / low_rank


def dense_delta(get, mod: AdapterModule) -> torch.Tensor:
    """The whole weight change (out, in) of a LoKR or LoHa module, float32."""
    s = mod.stem
    if mod.kind == "lokr":
        w1 = get(f"{s}.lokr_w1")
        low = None
        if w1 is None:
            a, b = get(f"{s}.lokr_w1_a").float(), get(f"{s}.lokr_w1_b").float()
            w1, low = a @ b, b.shape[0]
        w2 = get(f"{s}.lokr_w2")
        if w2 is None:
            a, b = get(f"{s}.lokr_w2_a").float(), get(f"{s}.lokr_w2_b").float()
            w2, low = a @ b, b.shape[0]
        w1, w2 = w1.float(), w2.float()
        if w2.dim() > 2:
            w2 = w2.reshape(w2.shape[0], -1)
        return torch.kron(w1, w2) * _lyco_scale(get, s, low)
    if mod.kind == "loha":
        b1 = get(f"{s}.hada_w1_b").float()
        w1 = get(f"{s}.hada_w1_a").float() @ b1
        w2 = get(f"{s}.hada_w2_a").float() @ get(f"{s}.hada_w2_b").float()
        return (w1 * w2).reshape(w1.shape[0], -1) * _lyco_scale(get, s, b1.shape[0])
    raise ValueError(f"not a dense adapter kind: {mod.kind}")


@torch.no_grad()
def pair_svd(A: torch.Tensor, B: torch.Tensor, scale: float):
    """Exact SVD of scale * B @ A from thin QRs: returns (U [out, r], S [r], Vh [r, in])."""
    A, B = A.float(), B.float() * scale
    qb, rb = torch.linalg.qr(B)          # B = qb rb
    qa, ra = torch.linalg.qr(A.T)        # A^T = qa ra  ->  B A = qb (rb ra^T) qa^T
    u, s, vh = torch.linalg.svd(rb @ ra.T)
    return qb @ u, s, vh @ qa.T


@torch.no_grad()
def module_svd(get, mod: AdapterModule, device="cpu"):
    """(U, S, Vh, shapes) of a module's weight change. shapes = (down shape, up shape)
    for a LoRA pair (to rebuild conv factors), else None."""
    if mod.kind == "lora":
        A, B, scale, ds, us = lora_factors(get, mod)
        U, S, Vh = pair_svd(A.to(device), B.to(device), scale)
        return U, S, Vh, (ds, us)
    dW = dense_delta(get, mod).to(device)
    U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
    return U, S, Vh, None


@torch.no_grad()
def module_singular_values(get, mod: AdapterModule, device="cpu") -> torch.Tensor:
    """Descending singular values of a module's weight change. For LoKR they are
    the products of the two Kronecker factors' singular values, so the dense
    matrix is never built."""
    if mod.kind == "lora":
        A, B, scale, _ds, _us = lora_factors(get, mod)
        return pair_svd(A.to(device), B.to(device), scale)[1].cpu()
    if mod.kind == "lokr":
        s = mod.stem
        w1 = get(f"{s}.lokr_w1")
        low = None
        if w1 is None:
            b = get(f"{s}.lokr_w1_b").float()
            w1, low = get(f"{s}.lokr_w1_a").float() @ b, b.shape[0]
        w2 = get(f"{s}.lokr_w2")
        if w2 is None:
            b = get(f"{s}.lokr_w2_b").float()
            w2, low = get(f"{s}.lokr_w2_a").float() @ b, b.shape[0]
        w1, w2 = w1.float().to(device), w2.float().reshape(w2.shape[0], -1).to(device)
        sv = torch.outer(torch.linalg.svdvals(w1), torch.linalg.svdvals(w2)).flatten()
        return (torch.sort(sv, descending=True).values * _lyco_scale(get, s, low)).cpu()
    return torch.linalg.svdvals(dense_delta(get, mod).to(device)).cpu()


def truncate(U, S, Vh, rank: int, multiplier: float = 1.0):
    """(down [k, in], up [out, k], kept energy fraction) for the top `rank`
    components, the singular values split evenly between the factors, with
    `multiplier` folded in (alpha = k, scale 1)."""
    k = min(int(rank), S.numel())
    s = S[:k] * abs(multiplier)
    root = s.sqrt()
    up = U[:, :k] * root
    if multiplier < 0:
        up = -up
    down = root[:, None] * Vh[:k]
    total = (S ** 2).sum().clamp_min(1e-30)
    return down, up, float((S[:k] ** 2).sum() / total)


def energy_at(S: torch.Tensor, ranks) -> Dict[int, float]:
    """Share of the module's squared Frobenius norm kept by the top-k components."""
    e = (S.double() ** 2)
    total = float(e.sum()) or 1e-30
    c = torch.cumsum(e, 0)
    return {int(k): float(c[min(k, S.numel()) - 1]) / total for k in ranks if S.numel()}


def effective_rank(S: torch.Tensor) -> float:
    """Entropy effective rank (Roy & Vetterli 2007) of the singular values."""
    s = S.double()
    s = s[s > 0]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    return float(torch.exp(-(p * p.log()).sum()))


_BLOCK_PATTERNS = [
    re.compile(r"(single_transformer_blocks|transformer_blocks|single_blocks|double_blocks|"
               r"double_stream_blocks|single_stream_blocks|joint_blocks|layers|blocks)[._](\d+)"),
]


def block_id(stem: str) -> str:
    """A readable block id for a module stem ('blocks.12', 'single_blocks.3'),
    or 'other' for modules outside a numbered block list."""
    for pat in _BLOCK_PATTERNS:
        found = list(pat.finditer(stem))
        if found:
            m = found[-1]
            return f"{m.group(1)}.{m.group(2)}"
    return "other"


def module_leaf(stem: str) -> str:
    """The module's own path inside its block ('attn.q_proj'), for grouping by type."""
    for pat in _BLOCK_PATTERNS:
        found = list(pat.finditer(stem))
        if found:
            rest = stem[found[-1].end():].lstrip("._")
            return rest or stem
    return stem.split(".")[-1]


def clean_metadata(meta: Optional[dict]) -> dict:
    meta = dict(meta or {})
    for k in _HASH_KEYS:
        meta.pop(k, None)
    return meta
