"""Reduce a finished LoRA's rank from its weights alone (no base model, CPU is fine).

Each module's weight change is factored exactly (toolkit/lora_svd.py) and its
top-k components are kept, split evenly between the new down and up weights,
with alpha = k (scale 1). LoKR and LoHa inputs are converted to plain LoRA.
Output keys keep the input's naming style (lora_A/lora_B or lora_down/lora_up).

Ranks can differ per module (--rank-for, --min-energy, or a layer narrower than
the rank); ss_network_dim records the target rank only. Use the result for
inference, merging and A/B renders, not as a training resume checkpoint. Kept
energy is a weight-space figure (share of the squared norm), not a render check.

Examples:
  python scripts/lora_resize.py in.safetensors out.safetensors --rank 16
  # keep blocks 20-29 at rank 64, everything else at 16
  python scripts/lora_resize.py in.safetensors out.safetensors --rank 16 \\
      --rank-for "blocks\\.2[0-9]\\.=64"
  # drop the adaLN projections, halve the last block
  python scripts/lora_resize.py in.safetensors out.safetensors --rank 16 \\
      --drop adaln --scale "blocks\\.49\\.=0.5"

Method from Fizgig's families/extract.py (Apache-2.0).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from toolkit.lora_svd import (  # noqa: E402
    clean_metadata,
    find_modules,
    module_svd,
    truncate,
)

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _pattern_values(items, kind):
    out = []
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--{kind} expects REGEX=VALUE, got {item!r}")
        pat, val = item.rsplit("=", 1)
        out.append((re.compile(pat), float(val) if kind == "scale" else int(val)))
    return out


def _first_match(rules, stem, default):
    for pat, val in rules:
        if pat.search(stem):
            return val
    return default


# LyCORIS-only keys in ss_network_args; meaningless once every module is a LoRA pair.
_LYCO_ARGS = ("algo", "factor", "use_tucker", "use_cp", "decompose_both", "full_matrix",
              "use_scalar", "bypass_mode", "rank_dropout_scale", "unbalanced_factorization")


def _relabel_as_lora(meta: dict) -> None:
    """Point the network metadata at plain LoRA after LoKR/LoHa modules were
    rewritten as lora down/up pairs, so loaders that honour it pick the right class."""
    if "ss_network_module" in meta:
        meta["ss_network_module"] = "networks.lora"
    raw = meta.get("ss_network_args")
    if raw is not None:
        try:
            args = json.loads(raw)
        except ValueError:
            args = None
        if isinstance(args, dict):
            for k in _LYCO_ARGS:
                args.pop(k, None)
            if args:
                meta["ss_network_args"] = json.dumps(args)
            else:
                meta.pop("ss_network_args")
        else:
            meta.pop("ss_network_args")
    arch = meta.get("modelspec.architecture")
    if arch and "/" in arch:
        base, adapter = arch.rsplit("/", 1)
        if adapter.lower() in ("lycoris", "lokr", "loha", "locon"):
            meta["modelspec.architecture"] = f"{base}/lora"


def resize(source, output, rank, rank_for=(), scale=(), drop=(), dtype=None,
           device="cpu", min_energy=None, log=print):
    """Write `output`; returns a summary dict."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.time()
    rank_rules = _pattern_values(rank_for, "rank-for")
    scale_rules = _pattern_values(scale, "scale")
    drop_res = [re.compile(p) for p in drop or []]

    with safe_open(source, "pt") as f:
        keys = list(f.keys())
        meta = clean_metadata(f.metadata())
        key_set = set(keys)

        def get(k):
            return f.get_tensor(k) if k in key_set else None

        mods = find_modules(keys)
        if not mods:
            raise SystemExit(f"No LoRA / LoKR / LoHa modules found in {source}")
        had_alpha = any(k.endswith(".alpha") for k in keys)
        styles = {m.style for m in mods if m.kind == "lora"}
        # the naming style for converted LoKR/LoHa modules
        default_style = (
            next(iter(styles)) if len(styles) == 1
            else "lora_A" if any("." in m.stem for m in mods) and not had_alpha
            else "lora_down"
        )
        if dtype is None:
            first = f.get_tensor(mods[0].keys[0])
            dtype = first.dtype if first.is_floating_point() else torch.bfloat16

        sd, energies, worst = {}, [], (1.0, None)
        skipped, dropped, extra_copied, converted = [], 0, 0, 0
        params_in = sum(torch.Size(f.get_slice(k).get_shape()).numel() for k in keys)
        for i, mod in enumerate(mods):
            if mod.note:
                # can't be factored here: copied through unchanged
                for k in mod.keys:
                    sd[k] = f.get_tensor(k)
                skipped.append((mod.stem, mod.note))
                continue
            if any(p.search(mod.stem) for p in drop_res):
                dropped += 1
                continue
            mult = _first_match(scale_rules, mod.stem, 1.0)
            if mult == 0:
                dropped += 1
                continue
            r = _first_match(rank_rules, mod.stem, rank)
            U, S, Vh, shapes = module_svd(get, mod, device=device)
            if min_energy is not None:
                # smallest k (<= r) that keeps min_energy of this module
                e = torch.cumsum(S.double() ** 2, 0) / (S.double() ** 2).sum().clamp_min(1e-30)
                k_e = int((e < min_energy).sum().item()) + 1
                r = max(1, min(r, k_e))
            down, up, kept = truncate(U, S, Vh, r, mult)
            k = down.shape[0]
            style = mod.style or default_style
            up_name = {"lora_down": "lora_up", "lora_A": "lora_B"}[style]
            if shapes is not None:
                ds, us = shapes
                down = down.reshape((k,) + tuple(ds[1:]))
                up = up.reshape((us[0], k) + tuple(us[2:]))
            sd[f"{mod.stem}.{style}.weight"] = down.to("cpu", dtype).contiguous()
            sd[f"{mod.stem}.{up_name}.weight"] = up.to("cpu", dtype).contiguous()
            if had_alpha or style == "lora_down":
                sd[f"{mod.stem}.alpha"] = torch.tensor(float(k))
            # DoRA magnitudes and other per-module extras ride along unchanged
            for extra in mod.keys:
                rest = extra[len(mod.stem) + 1:]
                if rest in ("dora_scale", "magnitude", "lora_magnitude_vector"):
                    sd[extra] = f.get_tensor(extra)
                    extra_copied += 1
            if mod.kind != "lora":
                converted += 1
            energies.append(kept)
            if kept < worst[0]:
                worst = (kept, mod.stem)
            del U, S, Vh

        # keys that belong to no adapter module (e.g. trained embeddings) are kept
        owned = {k for m in mods for k in m.keys}
        for k in keys:
            if k not in owned:
                sd[k] = f.get_tensor(k)

    if not energies:
        raise SystemExit("Nothing left to write (every module dropped or skipped).")
    params_out = sum(t.numel() for t in sd.values())
    if converted:
        _relabel_as_lora(meta)
        if any(m.note and m.kind != "lora" for m in mods):
            log("warning: output mixes converted LoRA modules with LyCORIS modules copied "
                "through unchanged; loaders that read ss_network_module will see plain LoRA")
    meta.update({
        "ss_network_dim": str(rank),
        "ss_network_alpha": str(float(rank)),
        "aitk_resize": json.dumps({
            "source": os.path.basename(source),
            "rank": rank,
            "rank_for": list(rank_for or []),
            "scale": list(scale or []),
            "drop": list(drop or []),
            "min_energy": min_energy,
            "method": "weight-only exact SVD (toolkit/lora_svd.py)",
        }),
    })
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    save_file(sd, output, metadata=meta)
    summary = {
        "output": output,
        "modules": len(energies),
        "dropped": dropped,
        "skipped": skipped,
        "dora_extras_copied": extra_copied,
        "mean_energy": sum(energies) / len(energies),
        "min_energy": worst[0],
        "min_energy_module": worst[1],
        "params_in": params_in,
        "params_out": params_out,
        "seconds": time.time() - t0,
    }
    log(
        f"Wrote {output}: {summary['modules']} modules, kept energy mean "
        f"{summary['mean_energy']:.4f} (lowest {summary['min_energy']:.4f} at "
        f"{summary['min_energy_module']}), {params_in:,} -> {params_out:,} params, "
        f"{summary['seconds']:.1f}s"
    )
    if dropped:
        log(f"  dropped {dropped} module(s)")
    if skipped:
        log(f"  copied {len(skipped)} unsupported module(s) unchanged, e.g. {skipped[0][0]}: {skipped[0][1]}")
    if extra_copied:
        log(f"  {extra_copied} DoRA magnitude tensor(s) copied unchanged: the result approximates the source")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source")
    p.add_argument("output")
    p.add_argument("--rank", type=int, required=True, help="target rank for every module")
    p.add_argument("--rank-for", action="append", metavar="REGEX=RANK",
                   help="per-module rank override; first matching rule wins (repeatable)")
    p.add_argument("--scale", action="append", metavar="REGEX=MULT",
                   help="bake a strength multiplier into matching modules; 0 drops them (repeatable)")
    p.add_argument("--drop", action="append", metavar="REGEX", help="leave matching modules out (repeatable)")
    p.add_argument("--min-energy", type=float, default=None,
                   help="per module, use the smallest rank (up to the target) that keeps this share "
                        "of the squared norm, e.g. 0.95")
    p.add_argument("--dtype", choices=sorted(_DTYPES), default=None, help="output dtype (default: source's)")
    p.add_argument("--device", default="cpu", help="device for the SVDs (cuda speeds up LoKR/LoHa)")
    p.add_argument("--force", action="store_true", help="overwrite the output file if it exists")
    a = p.parse_args(argv)
    if a.rank < 1:
        p.error("--rank must be >= 1")
    if a.min_energy is not None and not 0 < a.min_energy <= 1:
        p.error("--min-energy must be in (0, 1]")
    if os.path.abspath(a.source) == os.path.abspath(a.output):
        p.error("output must differ from source")
    if os.path.exists(a.output) and not a.force:
        p.error(f"{a.output} exists; pass --force to overwrite it")
    return resize(a.source, a.output, a.rank, a.rank_for, a.scale, a.drop,
                  _DTYPES.get(a.dtype), a.device, a.min_energy)


if __name__ == "__main__":
    main()
