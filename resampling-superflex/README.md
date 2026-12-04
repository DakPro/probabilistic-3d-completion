# resampling-superflex (Approach E)

Training-free probabilistic completion. We fit a Gaussian process implicit surface (GPIS) to the
partial scan, using SuperFlex's own completion as the prior mean, draw K samples from it, and run
SuperFlex again on each sample. Where the scan has data the samples agree, and where it doesn't
they differ, so the K completions show where the model is unsure. See the report for details.

It needs the `superflex` package from `multi-head-superflex/` next to this folder (found
automatically) and a K = 1 SuperFlex checkpoint.

    from resample import GpisEnsemble, GpisEnsembleConfig
    from uncertainty_eval import load_model   # from multi-head-superflex/scripts
    model = load_model('ckpt.pt', 1, 'config.yaml', 'cuda')
    ens = GpisEnsemble(model, 10, GpisEnsembleConfig()).eval()
    out = ens(scan)   # scan: (1, N, 3) tensor, out: 10 sets of superquadrics

Completion 0 is plain SuperFlex, the other K - 1 come from the GP samples.

Files
- resample/gpis.py: the GP, and the per-sample mean shapes (ExistGpis)
- resample/gpis_ensemble.py: scan -> GP samples -> SuperFlex -> K completions
- resample/sdf.py: signed distance to a SuperFlex completion (the GP's prior mean)
- resample/perturb.py, perturb_ensemble.py: our first attempt, randomly occluding the scan
- scripts/gpis_uncertainty_map.py: the uncertainty map figures in the report
- scripts/wsl/run_gpis_eval.sh: how the final numbers were run (team eval script, K = 10)
- notebooks/timing_t4_colab.ipynb: time per chair on a Colab T4, next to the K = 1 baseline

The last three use the team's evaluation code in model-evaluation-standard/. The notebook clones our
development repo (github.com/Selucus/Probabilistic3DCompletion), which is where it was run.

On AMD GPUs `_rocm_backend.py` builds SuperFlex's extension for ROCm. It does nothing on CUDA or CPU.
