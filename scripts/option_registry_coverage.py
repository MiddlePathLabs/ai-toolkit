"""List config keys that have no entry in toolkit/option_registry.json.

Usage: python scripts/option_registry_coverage.py <folder or file> [...]

Reads every .json / .yaml / .yml job config given (folders are searched one
level deep), flattens config.process[0] into dotted paths (datasets[*] folds
into datasets.*), and prints the keys without a registry entry, most-used
first. Local helper only: nothing in the test suite runs it.
"""
import argparse
import json
from pathlib import Path

import yaml

REGISTRY = Path(__file__).resolve().parents[1] / "toolkit" / "option_registry.json"


def _flatten(node, prefix, out):
    if isinstance(node, dict):
        for k, v in node.items():
            _flatten(v, f"{prefix}.{k}" if prefix else k, out)
    elif isinstance(node, list) and prefix == "datasets":
        for item in node:
            _flatten(item, prefix, out)
    else:
        out.add(prefix)


def _config_files(paths):
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for ext in ("*.json", "*.yaml", "*.yml"):
                yield from sorted(p.glob(ext))
        elif p.is_file():
            yield p


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", help="config files or folders")
    args = parser.parse_args()

    with open(REGISTRY, encoding="utf-8") as f:
        covered = {o["path"] for o in json.load(f)["options"]}
    used, read = {}, 0
    for path in _config_files(args.paths):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f) if path.suffix == ".json" else yaml.safe_load(f)
            process = data["config"]["process"][0]
        except (OSError, ValueError, KeyError, IndexError, TypeError, yaml.YAMLError):
            continue
        read += 1
        keys = set()
        _flatten(process, "", keys)
        for k in keys:
            used[k] = used.get(k, 0) + 1
    missing = sorted((k for k in used if k not in covered), key=lambda k: (-used[k], k))
    print(f"{read} configs read; {len(missing)} keys have no registry entry (count = configs that set it):")
    for k in missing:
        print(f"  {used[k]:4d}  {k}")


if __name__ == "__main__":
    main()
