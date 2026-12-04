"""Merge per-category pseudo-GT outputs into the layout the training config expects:

  data/output_npz/exp3/iou_tb/{train,val}.npz
  data/output_npz/exp3/iou_tb/{train,val}_metrics.csv      (next to the npz: the dataloader finds it
                                                            with npz_path.replace('.npz', '_metrics.csv'))

Inputs (from run_pseudo_gt.sh, one folder per shard k):
  data/output_npz/<prefix>_<cat>_<split>_s<k>/optim/shapenet_<split>.npz
  data/output_npz/<prefix>_<cat>_<split>_s<k>/optim/results/shapenet_<split>_metrics.csv
Refuses to merge unless every object in data/ShapeNet/<cat>/<split>.lst is present.

The training dataloader loads EVERY key of the npz into RAM, so by default only these are kept:
names, scale, exponents, translation, rotation, exist, tapering, bending.  --full also keeps pc and
assign_matrix.  Prints mean IoU and the share of objects kept by the IoU >= threshold filter.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

CATEGORIES = {"02958343": "car", "03001627": "chair", "04379243": "table"}
KEYS = ["names", "scale", "exponents", "translation", "rotation", "exist", "tapering", "bending"]
FULL_KEYS = KEYS + ["pc", "assign_matrix"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", default="pgt")
    ap.add_argument("--cats", nargs="+", default=["03001627", "04379243", "02958343"])
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--out", default="data/output_npz/exp3/iou_tb")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--full", action="store_true", help="also keep point clouds and assignment matrices")
    args = ap.parse_args()

    keys = FULL_KEYS if args.full else KEYS
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for split in args.splits:
        parts, dfs = {k: [] for k in keys}, []
        offset = 0
        for cat in args.cats:
            with open(os.path.join("data", "ShapeNet", cat, f"{split}.lst")) as f:
                expected = [l.strip() for l in f if l.strip()]
            shard_dirs = sorted(glob.glob(os.path.join("data", "output_npz", f"{args.prefix}_{cat}_{split}_s*")),
                                key=lambda p: int(p.rsplit("_s", 1)[1]))
            cat_dfs, cat_names = [], []
            for sd in shard_dirs:
                base = os.path.join(sd, "optim")
                npz_path = os.path.join(base, f"shapenet_{split}.npz")
                csv_path = os.path.join(base, "results", f"shapenet_{split}_metrics.csv")
                if not (os.path.exists(npz_path) and os.path.exists(csv_path)):
                    raise SystemExit(f"{sd} is not finished (missing optimised npz or metrics csv); "
                                     f"finish the run before merging")
                d = np.load(npz_path, allow_pickle=True)
                missing = [k for k in keys if k not in d.files]
                if missing:
                    raise SystemExit(f"{npz_path} lacks keys {missing} (has {d.files})")
                names = np.asarray(d["names"]).astype(str)
                df = pd.read_csv(csv_path, dtype={"name": str})
                if set(df["name"]) != set(names) or len(df) != len(names):
                    raise SystemExit(f"{csv_path}: object names do not match {npz_path} "
                                     f"({len(df)} rows vs {len(names)} objects)")
                for k in keys:
                    parts[k].append(names if k == "names" else d[k])
                # evaluate.py's 'index' is the position in the shard npz; make it global.
                df["index"] = df["index"].astype(int) + offset
                df.insert(2, "category", cat)
                cat_dfs.append(df)
                cat_names += list(names)
                offset += len(names)
            if sorted(cat_names) != sorted(expected):
                raise SystemExit(f"{cat} {split}: merged {len(cat_names)} objects from {len(shard_dirs)} shards, "
                                 f"but {split}.lst lists {len(expected)}; some shards are missing or incomplete")
            df = pd.concat(cat_dfs, ignore_index=True)
            dfs.append(df)
            iou = df["iou"].astype(float)
            rows.append(dict(split=split, category=f"{CATEGORIES.get(cat, cat)} ({cat})", objects=len(df),
                             mean_iou=iou.mean(), median_iou=iou.median(),
                             kept=int((iou >= args.threshold).sum()),
                             kept_pct=100 * (iou >= args.threshold).mean(),
                             mean_prims=df["num_primitives"].mean()))

        merged = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
        dup = pd.Series(merged["names"]).duplicated(keep=False)
        if dup.any():
            print(f"WARNING [{split}]: {dup.sum()} object names occur in more than one category "
                  f"(the dataloader maps GT by name, so these collide): {sorted(set(merged['names'][dup]))[:10]}")
        out_npz = os.path.join(args.out, f"{split}.npz")
        out_csv = out_npz.replace(".npz", "_metrics.csv")
        tmp = out_npz + ".tmp.npz"
        np.savez_compressed(tmp, **merged)
        os.replace(tmp, out_npz)
        pd.concat(dfs, ignore_index=True).to_csv(out_csv, index=False)
        print(f"wrote {out_npz} ({os.path.getsize(out_npz) / 1e6:.1f} MB, {len(merged['names'])} objects, "
              f"keys {list(merged)})")
        print(f"wrote {out_csv} ({os.path.getsize(out_csv) / 1e6:.1f} MB)")

    t = pd.DataFrame(rows)
    for split in args.splits:  # totals per split
        s = t[t.split == split]
        n = s.objects.sum()
        rows.append(dict(split=split, category="ALL", objects=n,
                         mean_iou=(s.mean_iou * s.objects).sum() / n, median_iou=float("nan"),
                         kept=s.kept.sum(), kept_pct=100 * s.kept.sum() / n,
                         mean_prims=(s.mean_prims * s.objects).sum() / n))
    t = pd.DataFrame(rows).sort_values(["split", "category"], kind="stable")
    t["mean_iou"] = t["mean_iou"].round(3)
    t["median_iou"] = t["median_iou"].round(3)
    t["kept_pct"] = t["kept_pct"].round(1)
    t["mean_prims"] = t["mean_prims"].round(1)
    t = t.rename(columns={"kept": f"kept (IoU>={args.threshold})", "kept_pct": "kept %"})
    print("\n" + t.to_string(index=False))
    md = os.path.join(args.out, "summary.md")
    with open(md, "w") as f:
        try:
            f.write(t.to_markdown(index=False))  # needs the optional 'tabulate' package
        except ImportError:
            f.write(t.to_string(index=False))
        f.write("\n")
    print(f"\nsummary table also written to {md}")
    low = t[(t.category != "ALL") & ((t.mean_iou < 0.8) | (t["kept %"] < 50))]
    if len(low):
        print("\nFLAG: these categories look weak (mean IoU < 0.8 or < 50% kept):")
        print(low.to_string(index=False))


if __name__ == "__main__":
    main()
