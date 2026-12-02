"""Check that direct ridge and full-batch L-BFGS solve the same residual objective.

The reported 22-endpoint solver comparison used train+validation OOF targets
from the released 20-epoch GCN. Build that cache with --with-oof to recreate
this particular control. Use --residual-source is for the default IS targets.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from recap.data.datasets import parse_datasets, parse_seeds
from recap.data.loaders import load_features, load_gnn_cache, load_labels, load_split, metric_and_task
from recap.paths import RESULTS_ROOT
from recap.preprocess.manual import preprocess_manual


def fit_linear_control(x, target, alpha=3000.):
    """Torch float64 LBFGS versus Ridge: sum SSE + alpha ||w||²."""
    import torch
    torch.set_num_threads(1)
    x, target = np.asarray(x,dtype=np.float64), np.asarray(target,dtype=np.float64)
    started = time.perf_counter()
    ridge = Ridge(alpha=alpha, solver='cholesky').fit(x,target)
    reference = ridge.predict(x)
    ridge_seconds = time.perf_counter()-started
    xt, yt = torch.from_numpy(x), torch.from_numpy(target)
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.tensor(float(target.mean()), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([w,b], lr=1., max_iter=5000, max_eval=10000,
                                tolerance_grad=1e-8, tolerance_change=1e-15, line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        loss = ((xt@w+b-yt)**2).sum() + alpha*(w*w).sum()
        loss.backward()
        return loss
    started = time.perf_counter()
    optimizer.step(closure)
    loss = float(closure().detach())
    gradient = max(float(w.grad.abs().max()),float(b.grad.abs()))
    seconds = time.perf_counter()-started
    pred = (xt@w+b).detach().numpy()
    reference_loss = float(np.sum((reference-target)**2)+alpha*np.sum(ridge.coef_**2))
    error = float(np.max(np.abs(pred-reference)))
    tolerance = 1e-6 * max(1.,float(np.max(np.abs(reference))))
    converged = bool(error <= tolerance and abs(loss-reference_loss) <= 1e-8*max(1.,reference_loss)
                     and gradient <= 1e-5*max(1.,len(target)))
    meta = dict(objective=loss, ridge_objective=reference_loss, gradient_inf=gradient,
                gradient_tolerance=1e-5*max(1.,len(target)),
                iterations=int(optimizer.state[w]['n_iter']),
                function_evaluations=int(optimizer.state[w]['func_evals']),
                max_prediction_error=error, prediction_tolerance=tolerance, converged=converged,
                torch_seconds=seconds, ridge_seconds=ridge_seconds, alpha=alpha,
                objective_definition='sum SSE + alpha ||w||^2; unpenalized intercept', dtype='float64')
    if not converged:
        raise RuntimeError(f'Linear equivalence failed: {meta}')
    return w.detach().numpy(), float(b.detach()), ridge, meta


def compare(dataset, seed, cache_version, residual_source):
    split = load_split(dataset, seed)
    fit = split["split"].isin(["train", "valid"]).to_numpy()
    test = split["split"].eq("test").to_numpy()
    y = load_labels(dataset, split).astype(np.float64)
    _, oof, p = load_gnn_cache(cache_version, dataset, seed, split,
                               require_oof=residual_source=="oof", fit_on="trainval")
    scores = (oof if residual_source=="oof" else p).astype(np.float64)
    if metric_and_task(dataset)[1] == "classification":
        scores = np.clip(scores, 1e-6, 1-1e-6)
    x = preprocess_manual(load_features("all", dataset, split)[0], fit).astype(np.float64)
    w, b, ridge, metrics = fit_linear_control(x[fit], (y-scores)[fit])
    error = np.max(np.abs(x[test]@w + b - ridge.predict(x[test])))
    metrics["test_correction_max_error"] = float(error)
    metrics["relative_objective_difference"] = abs(metrics["objective"] - metrics["ridge_objective"]) / max(1., abs(metrics["ridge_objective"]))
    return dict(dataset=dataset, seed=seed, residual_source=residual_source, **metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--seeds", default="1:6")
    parser.add_argument("--cache-version", default="gcn_tv")
    parser.add_argument("--residual-source", choices=["oof", "is"], default="oof",
                        help="The published solver control used OOF targets.")
    parser.add_argument("--output", type=Path, default=RESULTS_ROOT/"revision_solver.csv")
    args = parser.parse_args()
    results = [compare(d, s, args.cache_version, args.residual_source)
               for d in parse_datasets(args.datasets) for s in parse_seeds(args.seeds)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output, index=False)
