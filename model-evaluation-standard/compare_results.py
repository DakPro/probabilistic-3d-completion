"""
Compare two eval.py results files object by object.

For each metric, only objects scored by both files are used (matched by model_id, undefined values
skipped). Reports how many of those objects A beats B on, ties, and the mean paired difference.

Usage:
    python model-evaluation-standard/compare_results.py results_cvae_k10.json results_superflex_k1.json
"""
import argparse
import json

import numpy as np

# metrics where a smaller value is better; every other metric is higher-is-better
LOWER_IS_BETTER = ("_cd_", "cd_l1", "ucd", "energy_score", "ause", "far_", "time_")


def lower_is_better(metric: str) -> bool:
    return any(s in metric for s in LOWER_IS_BETTER)


def per_object(path: str) -> tuple[str, dict]:
    with open(path) as f:
        d = json.load(f)
    if "per_object" not in d:
        raise SystemExit(f"{path} has no per_object rows; re-run it with the current eval.py")
    name = f"{d.get('model', path)} K={d.get('K', '?')}"
    return name, {r["model_id"]: r for r in d["per_object"]}


def compare(a: dict, b: dict, tol: float = 1e-9) -> dict:
    ids = sorted(set(a) & set(b))
    metrics = list(dict.fromkeys(k for i in ids for k in a[i] if k != "model_id" and k in b[i]))
    out = {}
    for m in metrics:
        pairs = [(a[i][m], b[i][m]) for i in ids if a[i].get(m) is not None and b[i].get(m) is not None]
        if not pairs:
            continue
        va, vb = np.array(pairs, dtype=float).T
        diff = va - vb
        better = -diff if lower_is_better(m) else diff  # > 0 means A is better
        out[m] = {"n": len(pairs), "a_wins": int((better > tol).sum()), "ties": int((abs(diff) <= tol).sum()),
                  "b_wins": int((better < -tol).sum()), "mean_diff": float(diff.mean()),
                  "lower_is_better": lower_is_better(m)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json", help="also write the comparison here")
    args = ap.parse_args(argv)

    name_a, a = per_object(args.a)
    name_b, b = per_object(args.b)
    res = compare(a, b)
    print(f"A = {name_a}\nB = {name_b}\n{len(set(a) & set(b))} objects in both files\n")
    print(f"{'metric':24s} {'n':>5s} {'A better':>14s} {'ties':>6s} {'B better':>14s} {'mean A-B':>10s}")
    for m, r in res.items():
        arrow = "(lower better)" if r["lower_is_better"] else ""
        print(f"{m:24s} {r['n']:5d} {r['a_wins']:6d} ({r['a_wins'] / r['n']:5.1%}) {r['ties']:6d} "
              f"{r['b_wins']:6d} ({r['b_wins'] / r['n']:5.1%}) {r['mean_diff']:+10.4f} {arrow}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"a": name_a, "b": name_b, "metrics": res}, f, indent=2)
    return res


if __name__ == "__main__":
    main()
