import importlib
import importlib.util
import math
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

PARENT_DIR = Path(__file__).resolve().parent.parent


def load_class_from_repo(repo_folder: str, module_path: str, class_name: str):
    """Import `class_name` from a specific sibling repo even if multiple repos share `superflex`."""
    repo_dir = str(PARENT_DIR / repo_folder)
    if repo_dir in sys.path:
        sys.path.remove(repo_dir)
    sys.path.insert(0, repo_dir)

    # Clear cached `superflex` modules so Python resolves from `repo_dir`
    for mod_name in list(sys.modules):
        if mod_name == "superflex" or mod_name.startswith("superflex."):
            del sys.modules[mod_name]

    mod = importlib.import_module(module_path)
    return getattr(mod, class_name)


class Sampler:
    def __init__(self, ckpt_path: str, cfg_path: str, device: str):
        raise NotImplementedError

    @torch.no_grad()
    def sample_superquadrics(self, x_in: torch.Tensor, K: int) -> dict:
        """Given x_in (N_in, 3), return a batched superquadric outdict with batch size K."""
        raise NotImplementedError

    def native_best_idx(self, out_k: dict) -> int | None:
        """Optional index in [0, K) representing the model's built-in single best guess."""
        return None

    def vote_only_idx(self, out_k: dict) -> list[int]:
        """Indices in [0, K) that only vote in the uncertainty map (p, u: B2, B3) and are left out of
        every metric that grades completions individually (A1 medoid, A2, A3, B1)."""
        return []


# --------------------------------------------------------------------------- #
# Add model-specific samplers below
# --------------------------------------------------------------------------- #
class HeadLatentSampler(Sampler):
    def __init__(self, ckpt_path: str, cfg_path: str, device: str, mean_first: bool = True,  temperature: float = 1.0):
        SuperFlex = load_class_from_repo("latent-variable-superflex", "superflex.superflex", "SuperFlex")
        self.reductor = load_class_from_repo("latent-variable-superflex", "superflex.models.cvae", "reductor")
        self.sample_z = load_class_from_repo("latent-variable-superflex", "superflex.models.cvae", "sample_z")

        cfg = OmegaConf.load(cfg_path)
        self.model = SuperFlex(cfg.superflex).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        self.model.eval()
        self.mean_first = mean_first
        self.temperature = temperature

    @torch.no_grad()
    def sample_superquadrics(self, x_in: torch.Tensor, K: int) -> dict:
        pf = self.model.point_encoder(x_in.unsqueeze(0))
        mu_p, lv_p = self.model.prior(self.reductor(pf)).chunk(2, dim=-1)

        z = self.sample_z(mu_p.expand(K, -1), lv_p.expand(K, -1) + 2 * math.log(self.temperature))
        if self.mean_first and K > 0:
            z[0] = mu_p[0]

        q_list, _ = self.model.layers(self.model.init_queries, pf.expand(K, -1, -1))
        q_prim = q_list[-1][:, :-1, ...]
        return self.model.heads(torch.cat([q_prim, z.unsqueeze(1).expand(-1, q_prim.size(1), -1)], dim=-1))

    def native_best_idx(self, out_k: dict) -> int | None:
        return 0 if self.mean_first else None


class DeterministicSampler(Sampler):
    """Baseline deterministic SuperFlex (pass --K 1)."""
    def __init__(self, ckpt_path: str, cfg_path: str, device: str):
        SuperFlex = load_class_from_repo("latent-variable-superflex", "superflex.superflex", "SuperFlex")
        cfg = OmegaConf.load(cfg_path)
        self.model = SuperFlex(cfg.superflex).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        # strict: every layer must get its weights from the file, or this raises (a non-strict load
        # would leave unmatched layers at random values and still produce numbers)
        self.model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        self.model.eval()

    @torch.no_grad()
    def sample_superquadrics(self, x_in: torch.Tensor, K: int) -> dict:
        out = self.model(x_in.unsqueeze(0))
        return {k: v.expand(K, *v.shape[1:]) for k, v in out.items() if torch.is_tensor(v)}

    def native_best_idx(self, out_k: dict) -> int | None:
        return 0


def use_multihead_superflex():
    """Make `import superflex` resolve to multi-head-superflex/ (Ben's models and Alex's resampling
    run on it). eval.py has already imported latent-variable-superflex's copy; the functions it
    bound keep working, and the two copies' loss/sampler code is identical."""
    for mod_name in list(sys.modules):
        if mod_name == "superflex" or mod_name.startswith("superflex."):
            del sys.modules[mod_name]
    for sub in ("multi-head-superflex/scripts", "multi-head-superflex"):
        path = str(PARENT_DIR / sub)
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


def _rows(out: dict, K: int) -> dict:
    """The per-completion tensors of a model output (batch dim = K), contiguous (eval.py hands them
    to the C++ surface sampler as numpy arrays)."""
    return {k: v.contiguous() for k, v in out.items() if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == K}


class MultiHeadSampler(Sampler):
    """Multi-hypothesis SuperFlex (multi-head-superflex/, Ben, approach A). Its K comes from the
    checkpoint, so pass the same --K (3 for the final model). The native best guess is the
    hypothesis with the highest score.

    Also takes any K=1 checkpoint trained in multi-head-superflex/ (the robust SuperFlex, or the
    K=1 model fine-tuned the same way as the multi-head one), like DeterministicSampler does."""
    def __init__(self, ckpt_path: str, cfg_path: str, device: str):
        use_multihead_superflex()
        from uncertainty_eval import load_model
        self.model = load_model(ckpt_path, None, cfg_path, device)  # K inferred from the weights
        self.K = self.model.K

    @torch.no_grad()
    def sample_superquadrics(self, x_in: torch.Tensor, K: int) -> dict:
        out = self.model(x_in.unsqueeze(0))
        logits = out.get("score_logits")
        self.scores = logits[0] if logits is not None else torch.zeros(self.K, device=x_in.device)
        rows = _rows(out, self.K)
        if self.K == 1:
            return {k: v.expand(K, *v.shape[1:]).contiguous() for k, v in rows.items()}
        assert K == self.K, f"this checkpoint has K={self.K} hypotheses: pass --K {self.K}"
        return rows

    def native_best_idx(self, out_k: dict) -> int | None:
        return int(self.scores.argmax())


class LatentSampler(Sampler):
    """Latent-variable SuperFlex with a learned prior (ben-latent-variable/, Ben, approach B):
    K codes from the prior p(z | x), decoded. --sampler_args '{"temperature": 3, "mean_first": true}'
    is the recommended setting: completion 0 is the prior mean (the native best guess) and the
    other K-1 are drawn with the prior's standard deviation scaled by 3.
    --config may point at a config.yaml, or be left as the checkpoint's own (pass the same path)."""
    def __init__(self, ckpt_path: str, cfg_path: str, device: str,
                 temperature: float = 1.0, mean_first: bool = True):
        use_multihead_superflex()
        spec = importlib.util.spec_from_file_location(
            "ben_latent_evaluate", PARENT_DIR / "ben-latent-variable" / "evaluate.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # puts ben-latent-variable/ and multi-head-superflex/ on sys.path
        self.model, _ = mod.load(ckpt_path, cfg_path, device)
        self.PriorSampler, self.temperature, self.mean_first = mod.PriorSampler, temperature, mean_first

    @torch.no_grad()
    def sample_superquadrics(self, x_in: torch.Tensor, K: int) -> dict:
        # the prior noise comes from the global RNG, which eval.py seeds per object, so every object
        # gets the same samples whether or not the run was resumed
        seed = int(torch.randint(0, 2 ** 62, (1,)))
        sampler = self.PriorSampler(self.model, K, seed=seed, temperature=self.temperature,
                                    mean_first=self.mean_first)
        return _rows(sampler(x_in.unsqueeze(0)), K)

    def native_best_idx(self, out_k: dict) -> int | None:
        return 0 if self.mean_first else None


class ResamplingGpisSampler(Sampler):
    """Training-free GPIS resampling around robust SuperFlex (resampling-superflex/, Alex).
    --ckpt / --config: the robust K=1 SuperFlex checkpoint. Completion 0 is the plain SuperFlex
    prediction (it votes in p(x) / u(x) but is not graded, see vote_only_idx; there is no native
    best guess); completions 1..K-1 are SuperFlex run on GP samples of the
    scan's implicit surface (see resampling-superflex/resample/gpis_ensemble.py).

    Ablations go through eval.py --sampler_args as one flat JSON dict; each key is routed to the
    GP kernel config (GpisConfig: sigma_s, ell_s, sigma_l, ell_l, noise, eps, n_scan, d_short,
    d_long, ...) or the ensemble config (GpisEnsembleConfig: exist, input_mode, renormalise, res,
    fit_kernel, unseen_dist, n_points, ...). Unknown keys raise an error."""
    def __init__(self, ckpt_path: str, cfg_path: str, device: str, seed: int = 0, **opts):
        # resampling-superflex runs on multi-head-superflex's `superflex` package
        use_multihead_superflex()
        repo = str(PARENT_DIR / "resampling-superflex")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from dataclasses import fields, replace
        from resample import GpisEnsemble, GpisEnsembleConfig  # puts multi-head-superflex first on sys.path
        from resample.gpis_ensemble import default_gpis_config
        from uncertainty_eval import load_model
        gp_keys = {f.name for f in fields(default_gpis_config())}
        ens_keys = {f.name for f in fields(GpisEnsembleConfig)} - {"gpis"}
        unknown = set(opts) - gp_keys - ens_keys
        if unknown:
            raise ValueError(f"unknown resampling-gpis options {sorted(unknown)}; "
                             f"GP kernel: {sorted(gp_keys)}; ensemble: {sorted(ens_keys)}")
        gp_cfg = replace(default_gpis_config(), **{k: v for k, v in opts.items() if k in gp_keys})
        cfg = GpisEnsembleConfig(gpis=gp_cfg, **{k: v for k, v in opts.items() if k in ens_keys})
        self.model = load_model(ckpt_path, 1, cfg_path, device)
        self.ensemble = lambda K: GpisEnsemble(self.model, K, cfg, seed=seed).eval()

    @torch.no_grad()
    def sample_superquadrics(self, x_in: torch.Tensor, K: int) -> dict:
        self._K = K
        out = self.model(x_in.unsqueeze(0)) if K == 1 else self.ensemble(K)(x_in.unsqueeze(0))
        return {k: v for k, v in out.items() if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == K}

    def native_best_idx(self, out_k: dict) -> int | None:
        # completion 0 is plain SuperFlex, not something this method produced: no native best guess
        return 0 if self._K == 1 else None

    def vote_only_idx(self, out_k: dict) -> list[int]:
        # plain SuperFlex votes in p(x) / u(x), but is not graded as one of this method's completions
        return [] if self._K == 1 else [0]


class DiffusionSampler(Sampler):
    """Point-cloud-conditioned diffusion over superquadrics (diffusion-approaches/pointcloud-conditioned-diffusion/,
    Dan, approach D). The final model is R2 (U-Net with resampler conditioning), 20 epochs:
        --ckpt   .../mvp-cache/pccd/runs/chair_20ep_bs16_resampler_b32/ema_4160.pt
        --config .../mvp-cache/pccd/runs/chair_20ep_bs16_resampler_b32/config.yaml
    The defaults are R2's best setting from the e20 sweep: CFG guidance 1.5, SDEdit from robust SuperFlex at
    t0 = 0.3 (A1 medoid IoU 0.155, B2 AUROC 0.611 on val_chair_occluded). Pass --sampler_args '{"t0": null}' to
    sample from pure noise instead. steps / eta / obs_guidance left as None come from the config's `sample:` block.
    The native best guess is the sample with the lowest UCD from the scan to the prediction."""
    def __init__(self, ckpt_path: str, cfg_path: str, device: str, guidance: float = 1.5, t0: float | None = 0.3,
                 steps: int | None = None, eta: float | None = None, obs_guidance=None):
        # the package loads latent-variable-superflex's `superflex` (PVCNN encoder, robust SuperFlex for SDEdit):
        # drop any other copy a previous sampler put first (use_multihead_superflex)
        for mod_name in list(sys.modules):
            if mod_name == "superflex" or mod_name.startswith("superflex."):
                del sys.modules[mod_name]
        for sub in ("latent-variable-superflex", "diffusion-approaches/pointcloud-conditioned-diffusion"):
            path = str(PARENT_DIR / sub)
            if path in sys.path:
                sys.path.remove(path)
            sys.path.insert(0, path)
        from pc_cond_diffusion import use_superflex
        from pc_cond_diffusion.sample import Completer
        use_superflex()  # pure-torch PVCNN, no CUDA build needed
        self.c = Completer(ckpt_path, cfg_path, device)
        self.kw = dict(guidance=guidance, init="noise" if t0 is None else "superflex", t0=t0, steps=steps, eta=eta,
                       obs_guidance=obs_guidance)
        self._x = None

    @torch.no_grad()
    def sample_superquadrics(self, x_in: torch.Tensor, K: int) -> dict:
        # the noise comes from the global RNG, which eval.py seeds per object
        self._x = x_in
        return self.c.sample(x_in, K, **self.kw)

    def native_best_idx(self, out_k: dict) -> int | None:
        return None if self._x is None else self.c.best_idx(out_k, self._x)


string_to_sampler = {
    "head-latent": HeadLatentSampler,
    "deterministic": DeterministicSampler,
    "resampling-gpis": ResamplingGpisSampler,
    "multi-head": MultiHeadSampler,
    "latent": LatentSampler,
    "diffusion": DiffusionSampler,
}