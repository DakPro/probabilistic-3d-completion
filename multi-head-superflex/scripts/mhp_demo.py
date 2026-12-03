"""Run a packaged multi-hypothesis SuperFlex model (approach A) or latent-variable SuperFlex model
(approach B, ben-latent-variable/) on one point cloud.

For a latent model the K hypotheses are K codes from the prior p(z|x), decoded: hypothesis 0 is
the prior mean (the best guess), the others are samples with the prior's std scaled by
--temperature (default 3, as evaluated). They get equal probabilities. --samples sets K (default
from the model's meta.json, 10).

Writes to --out:
  hypothesis_<k>.ply   superquadric mesh of hypothesis k (one colour per primitive)
  input.ply            the (subsampled) input points
  summary.json         probabilities, pairwise IoU between hypotheses, disagreement
  hypotheses.png       input | hypotheses (by probability) | disagreement (two views)

--tto refines every hypothesis on the input points first (superflex/tto.py; the final pipeline,
prior 0.1, 200 steps): it tightens the fit to what is visible and leaves the unobserved part,
and so the disagreement there, largely to the network. The probabilities stay the score head's.

  python scripts/mhp_demo.py --model ../results/models/mhp_e20_chair \\
      --input ../results/models/mhp_e20_chair/examples/val_chair_topcut_b467cd6b.ply --out demo_out
  python scripts/mhp_demo.py --model ../results/models/latent_e20_chair --samples 4 \\
      --input ../results/models/latent_e20_chair/examples/val_chair_topcut_b467cd6b.ply --out demo_latent
Inputs: .ply/.obj/.off/.glb (vertices are used), .npy/.npz (N x 3), or a cached val set via
--cache FILE --id MODEL_ID_PREFIX. Points are expected in the ShapeNet normalised frame (y up);
pass --normalize to centre and scale an arbitrary point cloud first, --z-up if it is z-up.
Works on CPU (it installs the CPU shim when CUDA is missing).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def load_points(a):
    if a.cache:
        from superflex.data.cache import CachedShapeNet
        ds = CachedShapeNet(a.cache)
        hits = [i for i, m in enumerate(ds.model_ids) if str(m).startswith(a.id)]
        if not hits:
            raise SystemExit(f'{a.id} not found in {a.cache}')
        return ds[hits[0]]['points'].numpy(), str(ds.model_ids[hits[0]])
    ext = os.path.splitext(a.input)[1].lower()
    if ext == '.npy':
        pts = np.load(a.input)
    elif ext == '.npz':
        z = np.load(a.input)
        pts = z['points'] if 'points' in z else z[z.files[0]]
    else:
        import trimesh
        g = trimesh.load(a.input)
        pts = np.asarray(g.vertices if hasattr(g, 'vertices') else
                         np.concatenate([m.vertices for m in g.geometry.values()]))
    return np.asarray(pts, dtype=np.float32)[:, :3], os.path.splitext(os.path.basename(a.input))[0]


def load_latent(a, meta, cfg_path, device):
    """A latent-variable SuperFlex model wrapped so it returns K hypotheses: the prior mean, then
    K-1 samples (ben-latent-variable/evaluate.py's PriorSampler, as in the team evaluation)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'ben_latent_evaluate', os.path.join(os.path.dirname(ROOT), 'ben-latent-variable', 'evaluate.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model, _ = mod.load(os.path.join(a.model, 'ckpt.pt'), cfg_path, device)
    K = int(a.samples or meta.get('k', 10))
    T = float(a.temperature if a.temperature is not None else meta.get('temperature', 3.0))
    return mod.PriorSampler(model, K, seed=a.seed, temperature=T, mean_first=True).eval(), K


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, help='folder with ckpt.pt + config.yaml (scripts/export_mhp_model.py)')
    p.add_argument('--input', default=None)
    p.add_argument('--cache', default=None)
    p.add_argument('--id', default=None)
    p.add_argument('--normalize', action='store_true')
    p.add_argument('--z-up', action='store_true')
    p.add_argument('--n-points', type=int, default=4096)
    p.add_argument('--resolution', type=int, default=40, help='mesh resolution per primitive')
    p.add_argument('--no-png', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--tto', action='store_true', help='test-time refinement of each hypothesis on the input')
    p.add_argument('--tto-steps', type=int, default=200)
    p.add_argument('--tto-prior', type=float, default=0.1)
    p.add_argument('--samples', type=int, default=None, help='latent model: number of prior samples K')
    p.add_argument('--temperature', type=float, default=None, help='latent model: prior std scale (default 3)')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if not a.input and not (a.cache and a.id):
        p.error('give --input FILE or --cache FILE --id PREFIX')
    if not torch.cuda.is_available():
        sys.path.insert(0, os.path.join(ROOT, 'tests'))
        import cpu_shim
        cpu_shim.install()
    from omegaconf import OmegaConf
    from uncertainty_eval import load_model
    from superflex.utils.hypotheses import select_hypothesis
    from superflex.utils.uncertainty import hypothesis_occupancy, pairwise_disagreement, iou
    from superflex.utils.predictions_handler import PredictionHandler
    from superflex.data.dataloader import normalize_points
    from plot_hypotheses import surface_meshes, render_object

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(os.path.join(a.model, 'ckpt.pt'), map_location='cpu', weights_only=False)
    cfg_path = os.path.join(a.model, 'config.yaml')
    meta = ck.get('meta', {})
    if 'latent' in OmegaConf.load(cfg_path):  # approach B: K prior samples as the hypotheses
        model, K = load_latent(a, meta, cfg_path, device)
    else:
        K = int(meta.get('k') or OmegaConf.load(cfg_path).superflex.decoder.n_hypotheses)
        model = load_model(os.path.join(a.model, 'ckpt.pt'), K, cfg_path, device)

    pts, name = load_points(a)
    if a.z_up:
        pts = pts[:, [0, 2, 1]] * np.array([1, 1, -1], dtype=np.float32)
    if a.normalize:
        pts, _, _ = normalize_points(pts)
    rng = np.random.default_rng(a.seed)
    if len(pts) != a.n_points:
        pts = pts[rng.choice(len(pts), a.n_points, replace=len(pts) < a.n_points)]
    x = torch.from_numpy(np.ascontiguousarray(pts, dtype=np.float32))[None].to(device)

    with torch.no_grad():
        out = model(x)
        info = None
        if a.tto:
            from superflex.tto import PartialRefiner
            out, info = PartialRefiner(steps=a.tto_steps, w_prior=a.tto_prior)(out, x, K)
        probs = torch.softmax(out['score_logits'][0].float(), 0).cpu().numpy()
        q = (torch.rand(1, 16384, 3, generator=torch.Generator().manual_seed(a.seed)) - 0.5).to(device) * 1.1
        occ = hypothesis_occupancy(out, K, q)
        dis = float(pairwise_disagreement(occ)[0])
        pair = [[float(iou(occ[:, i], occ[:, j])[0]) for j in range(K)] for i in range(K)]
        pocc = (torch.from_numpy(probs).to(device)[:, None] * occ[0].float()).sum(0)
        um = (pocc > 0) & (pocc < 1)

    os.makedirs(a.out, exist_ok=True)
    from export_mhp_model import write_ply
    write_ply(os.path.join(a.out, 'input.ply'), pts)
    hyps = []
    for k in range(K):
        o = {kk: (v.cpu() if torch.is_tensor(v) else v) for kk, v in select_hypothesis(out, k, K).items()}
        hyps.append(surface_meshes(o['trans'][0], o['rotate'][0], o['scale'][0], o['shape'][0], o['tapering'][0],
                                   o['bending_k'][0], o['bending_a'][0], o['exist'][0, :, 0]))
        try:
            mesh = PredictionHandler.from_outdict(o, x.cpu(), [name]).get_meshes(resolution=a.resolution)[0]
            mesh.export(os.path.join(a.out, f'hypothesis_{k}.ply'))
        except Exception as err:  # meshes are a convenience; the PNG + summary still get written
            print(f'mesh export for hypothesis {k} failed: {err}', file=sys.stderr)
    summary = {'input': name, 'probabilities': probs.tolist(), 'disagreement': dis, 'pairwise_iou': pair,
               'order_by_probability': np.argsort(-probs).tolist()}
    if info is not None:
        summary['tto'] = {'steps': a.tto_steps, 'prior': a.tto_prior,
                          'residual_before': info['residual_before'][0].tolist(),
                          'residual_after': info['residual_after'][0].tolist()}
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    if not a.no_png:
        render_object(os.path.join(a.out, 'hypotheses.png'), pts, hyps, probs, None,
                      q[0][um].cpu().numpy(), pocc[um].cpu().numpy(), [], name,
                      views=((20, -60), (15, 30)), dpi=130, title=f'{name}: disagreement {dis:.2f}')
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == '__main__':
    main()
