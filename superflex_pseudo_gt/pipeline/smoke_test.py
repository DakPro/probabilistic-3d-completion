"""Smoke test for SuperFlex on this machine (written for ROCm / RX 9070 XT, works on CUDA too).

Sections:
  1. GPU visible to PyTorch
  2. JIT-compile the PVCNN kernels (vox.cu, trilinear_devox.cu; hipified automatically on ROCm)
  3. Kernel correctness (forward + backward) against pure-PyTorch references
  4. Pretrained SuperFlex forward pass on examples/chair.glb
  5. torch.compile (Triton) on SuperQOptimization: compiled vs eager loss, then a few optimisation steps

Run from the repo root:  python smoke_test.py
"""
import os
import sys
import time
import traceback

import numpy as np
import torch

RESULTS = []


def section(name):
    def deco(fn):
        def run(*a, **k):
            print(f"\n=== {name} ===", flush=True)
            t = time.time()
            try:
                out = fn(*a, **k)
                RESULTS.append((name, True, f"{time.time() - t:.1f}s"))
                print(f"[PASS] {name} ({time.time() - t:.1f}s)", flush=True)
                return out
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
                print(f"[FAIL] {name}: {type(e).__name__}: {e}", flush=True)
                return None
        return run
    return deco


@section("1. GPU")
def check_gpu():
    print("torch", torch.__version__, "| hip", torch.version.hip, "| cuda", torch.version.cuda)
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name} | arch: {getattr(p, 'gcnArchName', 'n/a')} | {p.total_memory / 2**30:.1f} GB")
    x = torch.randn(1024, 1024, device="cuda")
    assert torch.allclose((x @ x).cpu(), x.cpu() @ x.cpu(), atol=1e-2, rtol=1e-3)


@section("2. Kernel compilation")
def compile_kernels():
    from superflex.functional.backend import _backend  # triggers torch.utils.cpp_extension.load
    print("backend:", _backend.__file__ if hasattr(_backend, "__file__") else _backend)
    return _backend


def ref_avg_voxelize(features, coords, r):
    """features [B,C,N] float, coords [B,3,N] int -> [B,C,r,r,r] (mean of features per voxel)."""
    B, C, N = features.shape
    idx = (coords[:, 0] * r * r + coords[:, 1] * r + coords[:, 2]).long()  # [B,N]
    out = features.new_zeros(B, C, r ** 3)
    out = out.scatter_add(2, idx[:, None, :].expand(B, C, N), features)
    cnt = features.new_zeros(B, r ** 3).scatter_add(1, idx, torch.ones_like(idx, dtype=features.dtype))
    out = out / cnt.clamp(min=1)[:, None, :]
    return out.view(B, C, r, r, r)


def ref_trilinear_devoxelize(features, coords, r):
    """features [B,C,r,r,r], coords [B,3,N] float in [0, r-1] -> [B,C,N]."""
    B, C = features.shape[:2]
    f = features.reshape(B, C, -1)
    lo = coords.floor()
    d1 = coords - lo
    d0 = 1 - d1
    lo = lo.long()
    hi = (lo + 1).clamp(max=r - 1)  # weight of hi is exactly 0 when d1 == 0, matching the kernel
    out = 0
    for ix, wx in ((lo[:, 0], d0[:, 0]), (hi[:, 0], d1[:, 0])):
        for iy, wy in ((lo[:, 1], d0[:, 1]), (hi[:, 1], d1[:, 1])):
            for iz, wz in ((lo[:, 2], d0[:, 2]), (hi[:, 2], d1[:, 2])):
                idx = ix * r * r + iy * r + iz  # [B,N]
                g = torch.gather(f, 2, idx[:, None, :].expand(B, C, idx.shape[1]))
                out = out + g * (wx * wy * wz)[:, None, :]
    return out


@section("3. Kernel correctness")
def check_kernels():
    import superflex.functional as F
    torch.manual_seed(0)
    worst = {}
    for (B, C, N, r) in [(2, 3, 4096, 32), (4, 64, 4096, 16), (3, 128, 2048, 16)]:
        # --- avg_voxelize (coords as produced by the model's Voxelization module) ---
        feats = torch.randn(B, C, N, device="cuda", requires_grad=True)
        pts = torch.rand(B, 3, N, device="cuda") * (r - 1)
        coords = torch.round(pts).to(torch.int32)
        out = F.avg_voxelize(feats, coords, r)
        feats_ref = feats.detach().clone().requires_grad_(True)
        out_ref = ref_avg_voxelize(feats_ref, coords, r)
        g = torch.randn_like(out)
        (out * g).sum().backward()
        (out_ref * g).sum().backward()
        e_f = (out - out_ref).abs().max().item()
        e_b = (feats.grad - feats_ref.grad).abs().max().item()

        # --- trilinear_devoxelize (training mode, so backward is exercised) ---
        vf = torch.randn(B, C, r, r, r, device="cuda", requires_grad=True)
        pts = torch.rand(B, 3, N, device="cuda") * (r - 1)
        pts[:, :, :16] = pts[:, :, :16].round()  # include points exactly on grid nodes / the r-1 border
        o = F.trilinear_devoxelize(vf, pts, r, True)
        vf_ref = vf.detach().clone().requires_grad_(True)
        o_ref = ref_trilinear_devoxelize(vf_ref, pts, r)
        g2 = torch.randn_like(o)
        (o * g2).sum().backward()
        (o_ref * g2).sum().backward()
        e_tf = (o - o_ref).abs().max().item()
        e_tb = (vf.grad - vf_ref.grad).abs().max().item()
        # eval mode path (is_training=False) must match too
        with torch.no_grad():
            e_te = (F.trilinear_devoxelize(vf.detach(), pts, r, False) - o_ref.detach()).abs().max().item()

        print(f"B={B} C={C} N={N} r={r}: vox fwd {e_f:.2e} bwd {e_b:.2e} | "
              f"devox fwd {e_tf:.2e} bwd {e_tb:.2e} eval {e_te:.2e}")
        for k, v in dict(vox_fwd=e_f, vox_bwd=e_b, devox_fwd=e_tf, devox_bwd=e_tb, devox_eval=e_te).items():
            worst[k] = max(worst.get(k, 0), v)
    bad = {k: v for k, v in worst.items() if v > 1e-4}
    assert not bad, f"kernel mismatch vs reference: {bad}"


@section("4. Pretrained model")
def check_model():
    sys.path.insert(0, os.getcwd())
    import demo_optimization
    from demo_optimization import extract_points_from_mesh, run_predictions

    # torch_geometric's fps needs torch_cluster / pyg-lib (no ROCm build): use fpsample instead.
    def _fps(x, ratio, **_):
        import fpsample
        k = int(np.ceil(ratio * x.shape[0]))
        idx = fpsample.bucket_fps_kdline_sampling(x.cpu().numpy().astype(np.float32), k, h=7)
        return torch.from_numpy(np.asarray(idx, dtype=np.int64))
    demo_optimization.fps = _fps
    points_4096, points_iou, occupancies = extract_points_from_mesh("examples/chair.glb")
    print(f"surface pts {points_4096.shape}, volume pts {points_iou.shape}, occupied {occupancies.mean():.3f}")
    pred_handler, translation, scale = run_predictions(
        points_4096, checkpoint_folder="checkpoints/superflex", checkpoint_file="ckpt.pt",
        device="cuda", normalize=True, z_up=False, object_name="chair")
    for k in ("scale", "exponents", "translation", "rotation", "exist"):
        v = np.asarray(getattr(pred_handler, k))
        assert np.isfinite(v).all(), f"non-finite values in {k}"
    n_exist = int((np.asarray(pred_handler.exist) > 0.5).sum())
    print(f"primitives with exist>0.5: {n_exist} / {np.asarray(pred_handler.exist).size}")
    assert 1 <= n_exist <= 16, "implausible number of existing primitives"
    return pred_handler, points_4096, points_iou, occupancies


@section("5. torch.compile (Triton)")
def check_compile(state):
    assert state is not None, "needs section 4"
    from superflex.optimization import SuperQOptimization
    pred_handler, points_4096, points_iou, occupancies = state
    if os.environ.get("TORCHDYNAMO_DISABLE") == "1":
        print("NOTE: TORCHDYNAMO_DISABLE=1 is set, so this only tests the eager path")

    def make():
        ext = {
            "points_iou": [torch.tensor(points_iou, dtype=torch.float32, device="cuda")],
            "occupancies": [torch.tensor(occupancies, dtype=torch.bool, device="cuda")],
            "points": [torch.tensor(points_4096, dtype=torch.float32, device="cuda")],
        }
        return SuperQOptimization(pred_handler=pred_handler, indices=[0], ply_paths=None,
                                  external_data=ext, device="cuda")

    torch.manual_seed(0)
    t = time.time()
    sq = make()
    loss_c, _ = sq.compute_losses(sq.forward())
    loss_c = loss_c[0].item()
    print(f"compiled loss {loss_c:.6f} (first call incl. compilation: {time.time() - t:.1f}s)")
    with torch.compiler.set_stance("force_eager"):
        torch.manual_seed(0)
        sq_e = make()
        loss_e, _ = sq_e.compute_losses(sq_e.forward())
        loss_e = loss_e[0].item()
    print(f"eager    loss {loss_e:.6f}")
    assert np.isfinite(loss_c) and abs(loss_c - loss_e) <= 1e-3 * max(1.0, abs(loss_e)), \
        "compiled and eager losses differ"

    opt = torch.optim.Adam(sq.get_param_groups())
    losses = []
    for i in range(60):
        if i == 10:
            torch.cuda.synchronize(); t = time.time()
        opt.zero_grad()
        loss, _ = sq.compute_losses(sq.forward())
        loss = loss[0]
        assert torch.isfinite(loss), f"non-finite loss at step {i}"
        loss.backward()
        opt.step()
        losses.append(loss.item())
    torch.cuda.synchronize()
    print(f"loss step0 {losses[0]:.5f} -> step59 {losses[-1]:.5f} | "
          f"{(time.time() - t) / 50 * 1000:.1f} ms/step (batch of 1 object)")
    assert losses[-1] < losses[0], "optimisation did not reduce the loss"
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    check_gpu()
    if compile_kernels() is not None:
        check_kernels()
    state = check_model()
    check_compile(state)
    print("\n=== Summary ===")
    for name, ok, info in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {info if not ok else ''}")
    sys.exit(0 if all(ok for _, ok, _ in RESULTS) and len(RESULTS) == 5 else 1)
