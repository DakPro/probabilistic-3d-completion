"""Time SuperQOptimization steps and peak GPU memory for several batch sizes, on real data.

Uses the to_npz output of a timing run, e.g.
  python bench_optimize.py --source timing_02958343 --split val --cat 02958343 --bs 4 8 16
Each batch size runs in a fresh subprocess so peak memory is measured cleanly.
"""
import argparse
import json
import subprocess
import sys
import time


def run_one(a):
    import numpy as np
    import torch
    from hydra import compose, initialize
    from superflex.optimization import SuperQOptimization
    from superflex.utils.evaluation import build_dataloader
    from superflex.utils.predictions_handler import PredictionHandler

    with initialize(version_base=None, config_path="configs/evaluate"):
        cfg = compose("optimize", overrides=[f"shapenet.split={a.split}", f'shapenet.categories=["{a.cat}"]',
                                             f"dataloader.batch_size={a.bs}", "dataloader.num_workers=2"])
    ph = PredictionHandler.from_npz(f"data/output_npz/{a.source}/shapenet_{a.split}.npz")
    batch = next(iter(build_dataloader(cfg)))
    ext = {k: batch[k].to("cuda") for k in ("points", "normals", "points_iou", "occupancies")}
    sq = SuperQOptimization(pred_handler=ph, indices=batch["idx"], device="cuda", external_data=ext,
                            cfg=cfg.optimization)
    opt = torch.optim.Adam(sq.get_param_groups())
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(a.steps):
        torch.cuda.synchronize(); t = time.time()
        opt.zero_grad()
        loss, _ = sq.compute_losses(sq.forward())
        loss.mean().backward()
        opt.step()
        _ = [loss[b].item() for b in range(len(batch["idx"]))]  # optimize.py does this every step
        torch.cuda.synchronize(); times.append(time.time() - t)
    steady = float(np.median(times[3:])) if len(times) > 4 else float(np.median(times))
    print(json.dumps(dict(bs=a.bs, sec_per_step=steady, first_step=times[0],
                          peak_alloc_gb=torch.cuda.max_memory_allocated() / 2**30,
                          peak_reserved_gb=torch.cuda.max_memory_reserved() / 2**30,
                          pts_iou=int(ext["points_iou"].shape[1]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="timing_02958343")
    ap.add_argument("--split", default="val")
    ap.add_argument("--cat", default="02958343")
    ap.add_argument("--bs", type=int, nargs="+", default=[4, 8, 16])
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        a.bs = a.bs[0]
        return run_one(a)
    for bs in a.bs:
        cmd = [sys.executable, __file__, "--one", "--source", a.source, "--split", a.split, "--cat", a.cat,
               "--bs", str(bs), "--steps", str(a.steps)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        line = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if line:
            d = json.loads(line[-1])
            print(f"bs={bs:>3}: {d['sec_per_step']:.3f} s/step ({d['sec_per_step'] / bs * 1000:.1f} ms/object/step), "
                  f"peak {d['peak_alloc_gb']:.2f} GB alloc / {d['peak_reserved_gb']:.2f} GB reserved, "
                  f"first step {d['first_step']:.1f}s, {d['pts_iou']} IoU pts/object", flush=True)
        else:
            print(f"bs={bs:>3}: FAILED\n{r.stderr[-1500:]}", flush=True)
            break


if __name__ == "__main__":
    main()
