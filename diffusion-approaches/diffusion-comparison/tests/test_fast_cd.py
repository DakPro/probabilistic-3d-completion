"""CPU tests for diffusion-comparison/fast_cd.py against the original kernels of std-diffusion and flex-diffusion
(PRIOR_SPEEDUP_PLAN.md, section 4.1). Run: python -m pytest -q diffusion-approaches/diffusion-comparison/tests"""
import os
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
COMP = HERE.parent
APPROACHES = COMP.parent
for p in (COMP, APPROACHES / "std-diffusion", APPROACHES / "flex-diffusion"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("SUPERFLEX_PVCNN", "torch")

import fast_cd  # noqa: E402
import flex_diffusion.metrics as FM  # noqa: E402
import std_diffusion.metrics as SM  # noqa: E402

# the originals, captured before anything is patched
STD_PAIRWISE, STD_CD_MATRIX, FLEX_CD_MATRIX, FLEX_PAIRWISE = SM.pairwise_cd, SM.cd_matrix, FM.cd_matrix, FM.pairwise_cd
RTOL = 1e-5


def _sets(kind_of_set: str, ns=40, nr=30, P=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    if kind_of_set == "random":
        S, R = torch.rand(ns, P, 3, generator=g), torch.rand(nr, P, 3, generator=g)
    elif kind_of_set == "clustered":           # 5 base shapes, small per-cloud deformations: many close CDs
        base = torch.rand(5, P, 3, generator=g)
        S = base[torch.arange(ns) % 5] + 0.02 * torch.randn(ns, P, 3, generator=g)
        R = base[torch.arange(nr) % 5] + 0.02 * torch.randn(nr, P, 3, generator=g)
    elif kind_of_set == "near_dup":            # R and part of S are near-copies of each other (close ties)
        S = torch.rand(ns, P, 3, generator=g)
        S[ns // 2:] = S[: ns - ns // 2] + 1e-3 * torch.randn(ns - ns // 2, P, 3, generator=g)
        R = S[torch.randperm(ns, generator=g)[:nr]] + 1e-3 * torch.randn(nr, P, 3, generator=g)
    else:
        raise ValueError(kind_of_set)
    return S.float().contiguous(), R.float().contiguous()


SETS = ("random", "clustered", "near_dup")


def _rel(a, b, mask=None):
    r = (a.double() - b.double()).abs() / b.double().abs().clamp_min(1e-12)
    return float((r if mask is None else r[mask]).max())


def _offdiag(n):
    return ~torch.eye(n, dtype=torch.bool)


@pytest.mark.parametrize("kind", ["l2", "l1"])
@pytest.mark.parametrize("which", SETS)
def test_kernel_matches_std_and_flex(kind, which):
    S, R = _sets(which)
    new = fast_cd.chamfer_matrix(S, R, kind, "cpu")
    for orig in (STD_PAIRWISE(S, R, device="cpu", kind=kind), FLEX_CD_MATRIX(S, R, kind, 8, "cpu")):
        assert _rel(new, orig) <= RTOL
        assert torch.equal(new.argmin(1), orig.argmin(1))
        assert torch.equal(new.argmin(0), orig.argmin(0))


@pytest.mark.parametrize("kind", ["l2", "l1"])
@pytest.mark.parametrize("which", SETS)
def test_symmetric_path(kind, which):
    S, _ = _sets(which)
    full = fast_cd.chamfer_matrix(S, S, kind, "cpu", symmetric=False)
    sym = fast_cd.chamfer_matrix(S, S, kind, "cpu", symmetric=True)
    auto = fast_cd.chamfer_matrix(S, S.clone(), kind, "cpu")          # symmetric=None: decided by content
    off = _offdiag(S.shape[0])
    assert torch.equal(sym, sym.t()) and torch.equal(auto, sym)
    orig = STD_PAIRWISE(S, S, device="cpu", kind=kind)
    # float32 floor: for near-duplicate clouds (CD ~ 5e-6) the cancellation in |a|^2 + |b|^2 - 2ab makes CD(x, y) and
    # CD(y, x) differ by up to ~2e-4 relative in the ORIGINAL kernel too (orig vs orig.T). The mirrored half may
    # differ from the full computation by at most that much; everywhere else (all entries of the random and
    # clustered sets) the plan's 1e-5 holds.
    for ref in (full, orig):
        err = (sym.double() - ref.double()).abs()
        floor = torch.maximum(RTOL * ref.double().abs(), (ref.double() - ref.double().t()).abs())
        assert bool((err <= floor)[off].all())
        if which != "near_dup":
            assert _rel(sym, ref, off) <= RTOL
    truth = FLEX_CD_MATRIX(S.double(), S.double(), kind, 8, "cpu")       # float64: no worse than the original
    assert (sym.double() - truth).abs()[off].max() <= 1.05 * (orig.double() - truth).abs()[off].max()
    inf = torch.diag(torch.full((S.shape[0],), float("inf")))
    assert torch.equal((sym + inf).argmin(1), (orig + inf).argmin(1))


@pytest.mark.parametrize("block_pairs", [1, 3, 7, 64, 10_000])
def test_blocking_invariant(block_pairs):
    S, R = _sets("clustered", ns=13, nr=11, P=64)
    ref = STD_PAIRWISE(S, R, device="cpu")
    assert _rel(fast_cd.chamfer_matrix(S, R, "l2", "cpu", block_pairs=block_pairs), ref) <= RTOL
    refss = STD_PAIRWISE(S, S, device="cpu")
    sym = fast_cd.chamfer_matrix(S, S, "l2", "cpu", symmetric=True, block_pairs=block_pairs)
    assert _rel(sym, refss, _offdiag(13)) <= RTOL


def test_float64_inputs_computed_in_float64():
    S, R = _sets("random", ns=6, nr=5, P=64)
    M = fast_cd.chamfer_matrix(S.double(), R.double(), "l2", "cpu")
    assert M.dtype == torch.float64
    ref = FLEX_CD_MATRIX(S.double(), R.double(), "l2", 8, "cpu")
    assert _rel(M, ref) <= 1e-10


@pytest.mark.parametrize("which", SETS)
def test_mmd_cov_1nna_patched_vs_unpatched(which):
    S, R = _sets(which)
    frames = {"raw": (S, R), "lion": (FM.normalize_lion(S), FM.normalize_lion(R))}
    for fr, (s, r) in frames.items():
        std0 = SM.mmd_cov_1nna(s, r)
        flex0 = FM.mmd_cov_1nna(s, r, "l2", batch=8, device="cpu")
        with fast_cd.installed(mode="mem", mem={}) as fc:
            std1 = SM.mmd_cov_1nna(s, r)
            flex1 = FM.mmd_cov_1nna(s, r, "l2", batch=8, device="cpu")
        assert fc.n_calls == 6                                        # the patched names were looked up at call time
        assert fc.n_hits == 3                                         # flex reuses the 3 matrices std computed
        for a, b, mmd, keys in ((std0, std1, "MMD-CD", ("COV-CD", "1-NNA-CD")),
                                (flex0, flex1, "mmd", ("cov", "1nna", "1nna_s", "1nna_r", "COV-CD", "1-NNA-CD"))):
            assert abs(b[mmd] - a[mmd]) <= 1e-6 * abs(a[mmd]), (fr, which, a[mmd], b[mmd])
            for k in keys:
                assert b[k] == a[k], (fr, which, k, a[k], b[k])


def test_cache_mem_disk_transpose_kind(tmp_path):
    S, R = _sets("random", ns=7, nr=5, P=64)
    logs = []
    fc = fast_cd.FastCD(fast_cd.CDCache("disk", tmp_path, mem={}), log=logs.append)
    M = fc.matrix(S, R, "l2", "cpu")
    assert fc.n_hits == 0 and "cache miss" in logs[-1]
    assert len(list(tmp_path.glob("*_l2.pt"))) == 1 and not list(tmp_path.glob("*.tmp"))
    assert torch.equal(fc.matrix(S.clone(), R.clone(), "l2", "cpu"), M)            # memory hit, by content
    assert fc.n_hits == 1 and "cache hit: mem" in logs[-1]
    MT = fc.matrix(R, S, "l2", "cpu")                                               # transpose hit
    assert fc.n_hits == 2 and "transpose" in logs[-1] and torch.equal(MT, M.t())
    fc.matrix(S, R, "l1", "cpu")                                                    # other kind: miss
    assert fc.n_hits == 2 and "cache miss" in logs[-1]
    fc2 = fast_cd.FastCD(fast_cd.CDCache("disk", tmp_path, mem={}), log=logs.append)  # new process: from disk
    assert torch.equal(fc2.matrix(S, R, "l2", "cpu"), M) and "cache hit: disk" in logs[-1]
    assert torch.equal(fc2.matrix(R, S, "l1", "cpu"), fc.matrix(S, R, "l1", "cpu").t())
    assert "transpose (disk)" in logs[-2]
    S2 = S.clone()
    S2[0, 0, 0] += 0.1                                                               # other content: miss
    fc2.matrix(S2, R, "l2", "cpu")
    assert "cache miss" in logs[-1]
    off = fast_cd.FastCD(fast_cd.CDCache("off"))
    off.matrix(S, R, "l2", "cpu")
    off.matrix(S, R, "l2", "cpu")
    assert off.n_hits == 0 and not off.cache.mem


def test_process_wide_memory_store():
    S, R = _sets("random", ns=4, nr=3, P=32, seed=123)
    with fast_cd.installed(mode="mem") as a:
        SM.pairwise_cd(S, R)
    with fast_cd.installed(mode="mem") as b:          # a later block (e.g. the next reference) reuses the matrix
        FM.cd_matrix(S, R)
    assert a.n_hits == 0 and b.n_hits == 1


def test_content_key_tracks_inplace_changes():
    S, _ = _sets("random", ns=4, nr=1, P=32)
    k = fast_cd.content_key(S)
    assert fast_cd.content_key(S.clone()) == k
    S[0, 0, 0] += 1.0
    assert fast_cd.content_key(S) != k
    assert fast_cd.content_key(S.double()) != fast_cd.content_key(S)


def test_adapters_dtypes_and_unpatch():
    S, R = _sets("random", ns=5, nr=4, P=32)
    with fast_cd.installed(mode="mem"):
        assert SM.pairwise_cd is not STD_PAIRWISE and FM.cd_matrix is not FLEX_CD_MATRIX
        a = SM.pairwise_cd(S, R, None, None, "l2")
        b = FM.cd_matrix(S, R, "l2", 32, None)
        c = FM.pairwise_cd(S, R)                       # flex's wrapper calls cd_matrix by name
        d = SM.cd_matrix(S, R)                         # std's import-time alias, patched too
        assert a.dtype == torch.float32 and a.device.type == "cpu"
        assert b.dtype == torch.float64 and b.device.type == "cpu"
        assert c.dtype == torch.float64 and d.dtype == torch.float32
        a[0, 0] = -1.0                                 # a caller writing into its result must not touch the cache
        assert SM.pairwise_cd(S, R)[0, 0] > 0
    assert SM.pairwise_cd is STD_PAIRWISE and SM.cd_matrix is STD_CD_MATRIX
    assert FM.cd_matrix is FLEX_CD_MATRIX and FM.pairwise_cd is FLEX_PAIRWISE
    with pytest.raises(RuntimeError):
        with fast_cd.installed(mode="mem"):
            raise RuntimeError("boom")
    assert SM.pairwise_cd is STD_PAIRWISE and SM.cd_matrix is STD_CD_MATRIX and FM.cd_matrix is FLEX_CD_MATRIX


def test_tf32_flag_restored():
    S, R = _sets("random", ns=3, nr=2, P=16)
    old_flag, old_prec = torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision()
    try:
        for flag in (True, False):
            torch.backends.cuda.matmul.allow_tf32 = flag
            prec = torch.get_float32_matmul_precision()
            with fast_cd.no_tf32():
                assert torch.backends.cuda.matmul.allow_tf32 is False
            fast_cd.chamfer_matrix(S, R, "l2", "cpu")
            assert torch.backends.cuda.matmul.allow_tf32 is flag
            assert torch.get_float32_matmul_precision() == prec
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError):
            with fast_cd.no_tf32():
                raise RuntimeError("boom")
        assert torch.backends.cuda.matmul.allow_tf32 is True
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_flag
        torch.set_float32_matmul_precision(old_prec)


def test_cli_flags():
    import compare_std_flex as C
    a = C.parse_args(["--std_ckpt", "x", "--flex_ckpt", "y"])
    assert a.no_fast_cd is False and a.cd_cache == "disk"
    a = C.parse_args(["--std_ckpt", "x", "--flex_ckpt", "y", "--no_fast_cd", "--cd_cache", "mem"])
    assert a.no_fast_cd is True and a.cd_cache == "mem"
