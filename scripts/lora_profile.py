"""Profile a LoRA from its weights alone: where its change lives and how much
rank it really uses. No model is loaded; a rank-32 LoRA of a large DiT takes
seconds on the CPU.

For every module the exact singular values of its weight change are computed
(toolkit/lora_svd.py). From them:
  - per block: size of the change (Frobenius norm), its share of the whole
    LoRA, and the share an extract to rank 1/2/4/8/... would keep
  - per module type (attn.q, mlp.fc2, ...): share of the whole LoRA
  - the rank a resize needs to keep 90/95/99% (scripts/lora_resize.py)
  - the largest single modules

Writes <out>.json and <out>.html (default: next to the LoRA) and prints a
summary. Pass two or more LoRAs to compare them side by side in one report
(e.g. epochs of one run).

  python scripts/lora_profile.py output/run/run.safetensors
  python scripts/lora_profile.py output/run/run_000001000.safetensors output/run/run_000002000.safetensors --out cmp

Idea from Fizgig's families/block_profile.py weight_stats (Apache-2.0).
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from toolkit.lora_svd import (  # noqa: E402
    block_id,
    effective_rank,
    find_modules,
    module_leaf,
    module_singular_values,
)

KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
THRESHOLDS = (0.9, 0.95, 0.99)


def _block_sort_key(b):
    m = re.match(r"(.*)\.(\d+)$", b)
    return (1, "", 0) if b == "other" else (0, m.group(1), int(m.group(2))) if m else (0, b, 0)


def profile(path, device="cpu"):
    """{"file", "modules", "max_rank", "total_norm", "rank_for", "retained",
    "blocks": {id: {...}}, "types": {leaf: share}, "top_modules": [...], "skipped": [...]}"""
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        keys = list(f.keys())
        key_set = set(keys)

        def get(k):
            return f.get_tensor(k) if k in key_set else None

        rows, skipped = [], []
        for mod in find_modules(keys):
            if mod.note:
                skipped.append({"module": mod.stem, "why": mod.note})
                continue
            s = module_singular_values(get, mod, device=device).double()
            nz = s[s > (s[0] * 1e-6 if s.numel() else 0)]
            rows.append({
                "stem": mod.stem,
                "kind": mod.kind,
                "block": block_id(mod.stem),
                "leaf": module_leaf(mod.stem),
                "s2": s ** 2,
                "rank": int(nz.numel()),
                "eff_rank": effective_rank(s),
            })
    if not rows:
        raise SystemExit(f"No LoRA / LoKR / LoHa modules found in {path}")

    max_rank = max(r["rank"] for r in rows)
    ks = [k for k in KS if k < max_rank] + [max_rank]
    total = sum(float(r["s2"].sum()) for r in rows) or 1e-30

    def kept(sel):
        # kept[k - 1] = energy of the top k components of every module in sel (a module of
        # rank < k keeps all of its own)
        out = torch.zeros(max_rank, dtype=torch.float64)
        for r in sel:
            c = torch.cumsum(r["s2"].double(), 0)
            m = min(len(c), max_rank)
            out[:m] += c[:m]
            if 0 < m < max_rank:
                out[m:] += c[-1]
        return out

    def curve(sel):
        tot = sum(float(r["s2"].sum()) for r in sel) or 1e-30
        k_sums = kept(sel)
        return {k: float(k_sums[k - 1]) / tot for k in ks}

    share = kept(rows) / total
    rank_for = {}
    for t in THRESHOLDS:
        # first k whose share reaches t (searchsorted on the non-decreasing curve)
        k = int(torch.searchsorted(share, torch.tensor(float(t), dtype=torch.float64)).item()) + 1
        rank_for[str(t)] = min(k, max_rank)

    # per module: the smallest rank that keeps t of that module (the whole-LoRA
    # figure above is weighted toward the largest modules)
    def _k_for(s2, t):
        c = torch.cumsum(s2, 0) / s2.sum().clamp_min(1e-30)
        return int((c < t).sum().item()) + 1

    module_rank_for = {}
    for t in THRESHOLDS:
        ks_t = sorted(_k_for(r["s2"], t) for r in rows)
        module_rank_for[str(t)] = {
            "median": ks_t[len(ks_t) // 2],
            "p90": ks_t[min(len(ks_t) - 1, int(0.9 * len(ks_t)))],
            "max": ks_t[-1],
        }

    blocks = OrderedDict()
    for b in sorted({r["block"] for r in rows}, key=_block_sort_key):
        sel = [r for r in rows if r["block"] == b]
        e = sum(float(r["s2"].sum()) for r in sel)
        blocks[b] = {
            "norm": e ** 0.5,
            "share": e / total,
            "modules": len(sel),
            "mean_eff_rank": sum(r["eff_rank"] for r in sel) / len(sel),
            "retained": curve(sel),
        }

    types = {}
    for r in rows:
        types[r["leaf"]] = types.get(r["leaf"], 0.0) + float(r["s2"].sum()) / total
    types = dict(sorted(types.items(), key=lambda kv: -kv[1]))

    top = sorted(rows, key=lambda r: -float(r["s2"].sum()))[:15]
    return {
        "file": os.path.abspath(path),
        "modules": len(rows),
        "kinds": sorted({r["kind"] for r in rows}),
        "max_rank": max_rank,
        "total_norm": total ** 0.5,
        "rank_for": rank_for,
        "module_rank_for": module_rank_for,
        "retained": curve(rows),
        "blocks": blocks,
        "types": types,
        "top_modules": [
            {"module": r["stem"], "share": float(r["s2"].sum()) / total,
             "rank": r["rank"], "eff_rank": r["eff_rank"]}
            for r in top
        ],
        "skipped": skipped,
    }


# ---- report ----------------------------------------------------------------------------------------------------
def _bar(x, color="#4a7bd0", width=160):
    w = max(0, min(1, x)) * width
    return (f'<span class="bar"><span style="width:{w:.0f}px;background:{color}"></span></span>')


def _pct(x):
    return f"{100 * x:.1f}%"


def render_html(profiles):
    esc = html.escape
    names = [os.path.basename(p["file"]) for p in profiles]
    out = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>LoRA profile</title><style>",
           "body{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#1b1f24;max-width:1200px}",
           "table{border-collapse:collapse;margin:8px 0 24px}td,th{padding:3px 10px;border-bottom:1px solid #e4e7eb;"
           "text-align:right;white-space:nowrap}th{background:#f5f7f9}td:first-child,th:first-child{text-align:left}",
           ".bar{display:inline-block;width:160px;height:10px;background:#eef1f4;vertical-align:middle}",
           ".bar span{display:block;height:10px}h2{margin-top:28px}code{font-size:12px}",
           ".muted{color:#68707a}</style></head><body>",
           "<h1>LoRA profile</h1>",
           "<p class='muted'>Weight-only: exact singular values of each module's change. "
           "<b>Share</b> is the block's part of the LoRA's squared norm. <b>Kept at k</b> is what a "
           "resize to rank k keeps of that block (scripts/lora_resize.py).</p>"]

    out.append("<h2>Summary</h2><table><tr><th></th>"
               + "".join(f"<th>{esc(n)}</th>" for n in names) + "</tr>")
    rows = [
        ("modules", lambda p: str(p["modules"])),
        ("types", lambda p: ", ".join(p["kinds"])),
        ("max rank", lambda p: str(p["max_rank"])),
        ("total norm", lambda p: f"{p['total_norm']:.3f}"),
    ] + [(f"rank for {int(float(t) * 100)}% (whole LoRA)", (lambda t: lambda p: str(p["rank_for"][t]))(t))
         for t in map(str, THRESHOLDS)
    ] + [(f"rank for {int(float(t) * 100)}% per module (median / p90 / max)",
          (lambda t: lambda p: "{median} / {p90} / {max}".format(**p["module_rank_for"][t]))(t))
         for t in map(str, THRESHOLDS)]
    for label, fn in rows:
        out.append(f"<tr><td>{label}</td>" + "".join(f"<td>{fn(p)}</td>" for p in profiles) + "</tr>")
    out.append("</table>")

    for p, name in zip(profiles, names):
        ks = list(p["retained"].keys())
        out.append(f"<h2>{esc(name)}</h2><p class='muted'><code>{esc(p['file'])}</code></p>")
        out.append("<table><tr><th>block</th><th>share</th><th></th><th>norm</th><th>eff. rank</th>"
                   + "".join(f"<th>kept at {k}</th>" for k in ks) + "</tr>")
        top_share = max(b["share"] for b in p["blocks"].values()) or 1
        for b, st in p["blocks"].items():
            out.append(
                f"<tr><td>{esc(b)}</td><td>{_pct(st['share'])}</td><td>{_bar(st['share'] / top_share)}</td>"
                f"<td>{st['norm']:.3f}</td><td>{st['mean_eff_rank']:.1f}</td>"
                + "".join(f"<td>{_pct(st['retained'][k])}</td>" for k in ks) + "</tr>")
        out.append("<tr><th>whole LoRA</th><th></th><th></th><th></th><th></th>"
                   + "".join(f"<th>{_pct(p['retained'][k])}</th>" for k in ks) + "</tr></table>")
        out.append("<h3>By module type</h3><table><tr><th>module</th><th>share</th><th></th></tr>")
        top_t = max(p["types"].values()) or 1
        for leaf, sh in p["types"].items():
            out.append(f"<tr><td>{esc(leaf)}</td><td>{_pct(sh)}</td><td>{_bar(sh / top_t, '#3a9a6a')}</td></tr>")
        out.append("</table><h3>Largest modules</h3><table><tr><th>module</th><th>share</th>"
                   "<th>rank</th><th>eff. rank</th></tr>")
        for m in p["top_modules"]:
            out.append(f"<tr><td>{esc(m['module'])}</td><td>{_pct(m['share'])}</td>"
                       f"<td>{m['rank']}</td><td>{m['eff_rank']:.1f}</td></tr>")
        out.append("</table>")
        if p["skipped"]:
            out.append(f"<p class='muted'>Skipped {len(p['skipped'])} unsupported module(s): "
                       f"{esc(p['skipped'][0]['module'])} ({esc(p['skipped'][0]['why'])})…</p>")
    out.append("</body></html>")
    return "\n".join(out)


def _summary_lines(p):
    name = os.path.basename(p["file"])
    rf = p["rank_for"]
    mr = p["module_rank_for"]["0.95"]
    lines = [f"{name}: {p['modules']} modules, max rank {p['max_rank']}, whole-LoRA rank for 90/95/99%: "
             f"{rf['0.9']}/{rf['0.95']}/{rf['0.99']}; per-module rank for 95%: median {mr['median']}, "
             f"p90 {mr['p90']}, max {mr['max']}"]
    top_blocks = sorted(p["blocks"].items(), key=lambda kv: -kv[1]["share"])[:5]
    lines.append("  largest blocks: " + ", ".join(f"{b} {_pct(st['share'])}" for b, st in top_blocks))
    top_types = list(p["types"].items())[:5]
    lines.append("  largest module types: " + ", ".join(f"{t} {_pct(s)}" for t, s in top_types))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("loras", nargs="+")
    ap.add_argument("--out", default=None,
                    help="output path without extension (default: next to the first LoRA, <name>_profile)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)

    profiles = [profile(p, a.device) for p in a.loras]
    base = a.out or os.path.splitext(a.loras[0])[0] + "_profile"
    os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(profiles if len(profiles) > 1 else profiles[0], fh, indent=1)
    with open(base + ".html", "w", encoding="utf-8") as fh:
        fh.write(render_html(profiles))
    for p in profiles:
        for line in _summary_lines(p):
            print(line)
    print(f"Wrote {base}.html and {base}.json")
    return profiles


if __name__ == "__main__":
    main()
