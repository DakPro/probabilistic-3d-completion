"""Faster Chamfer matrices for the `prior` stage of compare_std_flex.py (1-NNA / COV / MMD).

Installed at runtime (see `installed`) in place of `std_diffusion.metrics.pairwise_cd` and
`flex_diffusion.metrics.cd_matrix`, the two kernels each folder's `mmd_cov_1nna` looks up as a module global. No file
in std-diffusion/ or flex-diffusion/ changes; the plan is PRIOR_SPEEDUP_PLAN.md.

What is faster, with the same numbers:
  * kernel: one batched matmul of augmented points, A' = [-2a, |a|^2, 1], B' = [b, 1, |b|^2], gives the squared
    distances D = |a|^2 + |b|^2 - 2ab (the formula torch.cdist uses in matmul mode, without its sqrt and the square
    back). min over each axis, then clamp_min(0) on the (N,) minima (clamp and sqrt are monotonic, so they commute
    with min). The result stays on the device and is copied to the CPU once per matrix. TF32 is off during the call.
  * symmetric matrices (S-S, R-R): only the blocks with j >= i are computed, then mirrored.
  * cache: key = sha1 of the cloud set's bytes (+ shape, dtype) for A and for B, plus kind. In memory for the
    process (shared by all `installed` blocks), and optionally on disk (<cache_dir>/<keyA>_<keyB>_<kind>.pt, written
    atomically) so a disconnected run resumes per matrix. (B, A) is served from the transpose of (A, B).

Benchmark:  python diffusion-approaches/diffusion-comparison/fast_cd.py --bench [--n 128] [--points 2048] [--device cuda]
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import sys
import time
import weakref
from pathlib import Path

import torch

VERSION = 1
HERE = Path(__file__).resolve().parent
APPROACHES = HERE.parent                  # diffusion-approaches/, next to std-diffusion/ and flex-diffusion/
GPU_BLOCK_BYTES = 1.5e9          # max size of one (pairs, P, Q) distance block on the GPU
CPU_BLOCK_PAIRS = 8              # pairs per block on the CPU (as std's pairwise_cd)


# ============================================================================ kernel
def _device(device=None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _dtype(X: torch.Tensor) -> torch.dtype:
    return torch.float64 if X.dtype == torch.float64 else torch.float32


def _augment(X: torch.Tensor):
    """X (N, P, 3) -> left (N, P, 5) = [-2x, |x|^2, 1] and right (N, P, 5) = [x, 1, |x|^2]."""
    sq = (X * X).sum(-1, keepdim=True)
    one = torch.ones_like(sq)
    return torch.cat([-2.0 * X, sq, one], -1), torch.cat([X, one, sq], -1)


def _block_pairs(device: torch.device, P: int, Q: int, itemsize: int, block_pairs=None) -> int:
    if block_pairs:
        return max(1, int(block_pairs))
    if device.type != "cuda":
        return CPU_BLOCK_PAIRS
    budget = GPU_BLOCK_BYTES
    try:
        budget = min(budget, 0.6 * torch.cuda.mem_get_info(device)[0])
    except Exception:
        pass
    return max(1, int(budget // (P * Q * itemsize)))


@contextlib.contextmanager
def no_tf32():
    """TF32 off for the matmul (its 10-bit mantissa destroys small distances in |a|^2 + |b|^2 - 2ab); flags restored."""
    prec = torch.get_float32_matmul_precision()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(prec)
        if torch.backends.cuda.matmul.allow_tf32 != tf32:
            torch.backends.cuda.matmul.allow_tf32 = tf32


@torch.no_grad()
def chamfer_matrix(A: torch.Tensor, B: torch.Tensor, kind: str = "l2", device=None, symmetric=None,
                   block_pairs=None) -> torch.Tensor:
    """(|A|, |B|) Chamfer matrix, CPU tensor in the compute dtype (float64 if A or B is float64, else float32).
    A (Na, P, 3), B (Nb, Q, 3). kind 'l2': mean_a min_b |a-b|^2 + mean_b min_a |a-b|^2 (PointFlow / LION);
    'l1': 0.5 (mean_a min_b |a-b| + mean_b min_a |a-b|). symmetric=None: decided by content (A equal to B);
    symmetric matrices compute only the j >= i blocks and mirror them (diagonal: its computed value, ~0)."""
    if kind not in ("l2", "l1"):
        raise ValueError(kind)
    dev = _device(device)
    dt = torch.float64 if torch.float64 in (A.dtype, B.dtype) else torch.float32
    if symmetric is None:
        symmetric = A is B or (A.shape == B.shape and A.device == B.device and A.dtype == B.dtype
                                 and torch.equal(A, B))
    Na, Nb = A.shape[0], B.shape[0]
    if symmetric and Na != Nb:
        raise ValueError("symmetric needs |A| == |B|")
    Al, _ = _augment(A.to(dev, dt))
    _, Br = _augment((A if symmetric else B).to(dev, dt))
    Br = Br.transpose(1, 2)                                           # (Nb, 5, Q)
    P, Q = A.shape[1], B.shape[1]
    pairs = _block_pairs(dev, P, Q, torch.finfo(dt).bits // 8, block_pairs)
    cb = min(Nb, pairs)
    ra = max(1, pairs // max(cb, 1))
    out = torch.zeros(Na, Nb, dtype=dt, device=dev)
    with no_tf32():
        for i in range(0, Na, ra):
            a = Al[i:i + ra].unsqueeze(1)                             # (ra, 1, P, 5)
            for j in range(i if symmetric else 0, Nb, cb):
                D = torch.matmul(a, Br[j:j + cb].unsqueeze(0))        # (ra, cb, P, Q) squared distances
                da = D.amin(3).clamp_min_(0)                          # (ra, cb, P)
                db = D.amin(2).clamp_min_(0)                          # (ra, cb, Q)
                del D
                if kind == "l2":
                    v = da.mean(2) + db.mean(2)
                else:
                    v = 0.5 * (da.sqrt_().mean(2) + db.sqrt_().mean(2))
                out[i:i + a.shape[0], j:j + v.shape[1]] = v
    if symmetric:
        out = torch.triu(out) + torch.triu(out, 1).transpose(0, 1)
    return out.cpu()


# ============================================================================ cache
_HASH_MEMO: dict = {}
_PROCESS_MEM: dict = {}          # default in-memory store: shared by every CDCache of this process (keys are content)


def content_key(X: torch.Tensor) -> str:
    """sha1 of the contiguous CPU bytes (float32, or float64 for float64 input) + shape + dtype. Memoised per tensor
    object (weakref, data_ptr, _version), so each input is hashed once."""
    memo = _HASH_MEMO.get(id(X))
    sig = (tuple(X.shape), X.data_ptr(), X._version, X.dtype, X.device)
    if memo is not None and memo[0]() is X and memo[1] == sig:
        return memo[2]
    dt = _dtype(X)
    h = hashlib.sha1(f"{tuple(X.shape)}|{dt}|".encode())
    h.update(X.detach().to("cpu", dt).contiguous().numpy().tobytes())
    key = h.hexdigest()[:24]
    try:
        ref = weakref.ref(X, lambda _r, i=id(X): _HASH_MEMO.pop(i, None))
        _HASH_MEMO[id(X)] = (ref, sig, key)
    except TypeError:
        pass
    return key


class CDCache:
    """Chamfer matrices by (keyA, keyB, kind). mode 'mem' (this process), 'disk' (+ files in cache_dir), 'off'.
    mem=None: the process-wide store, so matrices are shared across run_prior calls (references gt and fits share
    the sample-sample matrices); pass a dict for a private store."""

    def __init__(self, mode: str = "mem", cache_dir=None, mem=None):
        if mode not in ("mem", "disk", "off"):
            raise ValueError(mode)
        if mode == "disk" and cache_dir is None:
            raise ValueError("cache mode 'disk' needs cache_dir")
        self.mode, self.dir = mode, (Path(cache_dir) if cache_dir is not None else None)
        self.mem: dict = _PROCESS_MEM if mem is None else mem
        if self.mode == "disk":
            self.dir.mkdir(parents=True, exist_ok=True)

    def _file(self, ka, kb, kind) -> Path:
        return self.dir / f"{ka}_{kb}_{kind}.pt"

    def _load(self, ka, kb, kind, shape):
        if (ka, kb, kind) in self.mem:
            return self.mem[(ka, kb, kind)], "mem"
        if self.mode == "disk":
            f = self._file(ka, kb, kind)
            if f.exists():
                try:
                    M = torch.load(f, map_location="cpu", weights_only=True)
                except Exception:
                    M = None
                if isinstance(M, torch.Tensor) and tuple(M.shape) == tuple(shape):
                    self.mem[(ka, kb, kind)] = M
                    return M, "disk"
        return None, None

    def get(self, ka, kb, kind, shape):
        """-> (matrix or None, source) with source in {'mem', 'disk', 'transpose (mem)', 'transpose (disk)'}."""
        if self.mode == "off":
            return None, None
        M, src = self._load(ka, kb, kind, shape)
        if M is not None:
            return M, src
        if ka != kb:
            M, src = self._load(kb, ka, kind, shape[::-1])
            if M is not None:
                return M.t().contiguous(), f"transpose ({src})"
        return None, None

    def put(self, ka, kb, kind, M):
        if self.mode == "off":
            return
        self.mem[(ka, kb, kind)] = M
        if self.mode == "disk":
            f = self._file(ka, kb, kind)
            tmp = f.with_name(f.name + f".{os.getpid()}.tmp")
            torch.save(M, tmp)
            os.replace(tmp, f)


# ============================================================================ adapters + install
class FastCD:
    """Cached chamfer_matrix plus the two adapters (same signatures and return types as the originals)."""

    def __init__(self, cache: CDCache, log=None, block_pairs=None):
        self.cache, self.log, self.block_pairs = cache, log, block_pairs
        self.n_calls = self.n_hits = 0
        self.seconds = 0.0

    def matrix(self, A, B, kind="l2", device=None) -> torch.Tensor:
        self.n_calls += 1
        ka = content_key(A)
        kb = ka if B is A else content_key(B)
        sym = ka == kb and A.shape == B.shape
        role = "self" if sym else "cross"
        shape = (A.shape[0], B.shape[0])
        M, src = self.cache.get(ka, kb, kind, shape)
        if M is not None:
            self.n_hits += 1
            if self.log:
                self.log(f"[cd #{self.n_calls}] {shape[0]}x{shape[1]} {kind} {role} (cache hit: {src}) "
                         f"[{self.n_hits} hits, {self.seconds:.1f} s computing so far]")
            return M
        t0 = time.time()
        M = chamfer_matrix(A, B, kind, device, symmetric=sym, block_pairs=self.block_pairs)
        dt = time.time() - t0
        self.seconds += dt
        self.cache.put(ka, kb, kind, M)
        if self.log:
            self.log(f"[cd #{self.n_calls}] {shape[0]}x{shape[1]} {kind} {role} sym={'yes' if sym else 'no'} "
                     f"{dt:.1f} s (cache miss) [{self.n_hits} hits, {self.seconds:.1f} s computing so far]")
        return M

    def std_pairwise_cd(self, S, R, batch=None, device=None, kind: str = "l2") -> torch.Tensor:
        """std_diffusion.metrics.pairwise_cd: float32 inputs, float32 CPU result. `batch` is ignored."""
        return self.matrix(S.float(), R.float(), kind, device).float().clone()   # callers never share the cached copy

    def flex_cd_matrix(self, A, B, kind: str = "l2", batch: int = 32, device=None) -> torch.Tensor:
        """flex_diffusion.metrics.cd_matrix: computed in the input dtype, float64 CPU result. `batch` is ignored."""
        return self.matrix(A, B, kind, device).double()


def _patch_targets(fc: FastCD) -> list:
    """(module, attribute, replacement) for every module that imports. std's `cd_matrix` is an import-time alias of
    pairwise_cd (unused by std's own code) and is patched too; flex's `pairwise_cd` calls `cd_matrix` by name."""
    out = []
    try:
        import std_diffusion.metrics as SM
        out += [(SM, "pairwise_cd", fc.std_pairwise_cd), (SM, "cd_matrix", fc.std_pairwise_cd)]
    except ImportError:
        pass
    try:
        import flex_diffusion.metrics as FM
        out += [(FM, "cd_matrix", fc.flex_cd_matrix)]
    except ImportError:
        pass
    return out


@contextlib.contextmanager
def installed(cache_dir=None, log=None, mode: str = "disk", block_pairs=None, mem=None):
    """Patch the fast kernels into std_diffusion.metrics / flex_diffusion.metrics for the duration of the block;
    always restored (also on an exception). Yields the FastCD instance (its cache and counters)."""
    fc = FastCD(CDCache(mode, cache_dir, mem), log, block_pairs)
    targets = _patch_targets(fc)
    old = [(m, n, getattr(m, n)) for m, n, _ in targets]
    try:
        for m, n, v in targets:
            setattr(m, n, v)
        yield fc
    finally:
        for m, n, v in old:
            setattr(m, n, v)


# ============================================================================ benchmark
def _setup_paths():
    for p in (APPROACHES / "std-diffusion", APPROACHES / "flex-diffusion"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def bench(n: int = 128, points: int = 2048, device=None, seed: int = 0, old_cols=None):
    """Old (std_diffusion.metrics.pairwise_cd, unpatched) against new chamfer_matrix: S-R and S-S, n x n clouds."""
    _setup_paths()
    from std_diffusion.metrics import pairwise_cd as old_pairwise_cd
    dev = _device(device)
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(n, 1, 3, generator=g)
    S = (base + 0.3 * torch.randn(n, points, 3, generator=g)).float()
    R = (base + 0.3 * torch.randn(n, points, 3, generator=g)).float()
    print(f"[bench] device={dev} ({torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}), "
          f"threads={torch.get_num_threads()}, n={n}, points={points}, fp32")
    rows = []
    for name, X, Y in (("S-R", S, R), ("S-S", S, S)):
        Yo = Y if old_cols is None else Y[:old_cols]
        _sync(dev)
        t0 = time.time()
        Mo = old_pairwise_cd(X, Yo, device=str(dev))
        _sync(dev)
        t_old = (time.time() - t0) * (Y.shape[0] / Yo.shape[0])
        t0 = time.time()
        Mn = chamfer_matrix(X, Y, "l2", dev)
        _sync(dev)
        t_new = time.time() - t0
        Mc = Mn[:, :Yo.shape[0]]
        off = ~torch.eye(*Mc.shape, dtype=torch.bool) if name == "S-S" else torch.ones_like(Mc, dtype=torch.bool)
        rel = ((Mc - Mo).abs() / Mo.abs().clamp_min(1e-12))[off].max().item()
        Mo_, Mc_ = Mo.clone(), Mc.clone()
        if name == "S-S":
            Mo_[~off], Mc_[~off] = float("inf"), float("inf")
        same = bool((Mo_.argmin(1) == Mc_.argmin(1)).all()) and (
            name == "S-S" or bool((Mo_.argmin(0) == Mc_.argmin(0)).all()))
        rows.append((name, t_old, t_new))
        est = " (extrapolated from %d columns)" % Yo.shape[0] if old_cols else ""
        print(f"[bench] {name}: old {t_old:.2f} s{est} | new {t_new:.2f} s | speedup {t_old / t_new:.2f}x | "
              f"max rel err {rel:.2e} | argmins identical: {same}")
    to, tn = sum(r[1] for r in rows), sum(r[2] for r in rows)
    print(f"[bench] total (S-R + S-S): old {to:.2f} s | new {tn:.2f} s | speedup {to / tn:.2f}x")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", action="store_true", help="old vs new Chamfer matrix: time and max error")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--points", type=int, default=2048)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--old_cols", type=int, default=None, help="time the old kernel on the first k columns only and "
                                                               "extrapolate (slow CPUs)")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.bench:
        bench(a.n, a.points, a.device, old_cols=a.old_cols)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
