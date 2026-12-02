"""Fixed-noise SingleTaskGP fit + posterior predict.

Problem.features, when set, become extra GP inputs: an input transform
inside the model appends them to the knobs, so every caller -- predict,
the pickers, the acquisition optimizer -- keeps working in knob space.

float64 on CPU throughout: histories are small (hundreds of rows), CPU
beats GPU including transfer, and float64 keeps optimizer paths
deterministic. The library never touches torch's global default dtype.
"""
from __future__ import annotations

import logging

import torch

from .problem import NotEnoughData, Problem

log = logging.getLogger("surrokit")

DEVICE = torch.device("cpu")

# Multi-start hyperparameter fit. The default start (the prior mode) can
# land in a local optimum of the marginal likelihood: a GP confidently
# wrong about a region the loop then never samples again. botorch fits
# from FIT_STARTS starts (the default, then draws from the hyperparameter
# priors) and keeps the best. FIT_SEED seeds those draws in a forked RNG,
# so fit is deterministic and never touches the caller's torch stream.
FIT_STARTS = 5
FIT_SEED = 0


def to_f64(a) -> torch.Tensor:
    return torch.as_tensor(a, dtype=torch.float64, device=DEVICE)


def bounds_tensor(problem: Problem) -> torch.Tensor:
    lo = torch.tensor(problem.bounds_lo, dtype=torch.float64, device=DEVICE)
    hi = torch.tensor(problem.bounds_hi, dtype=torch.float64, device=DEVICE)
    return torch.stack([lo, hi], dim=0)


def fit(problem: Problem, X, Y, Ysigma=None):
    """Fit a SingleTaskGP on (X, Y). Validates shapes against the Problem;
    raises NotEnoughData below 2 rows, ValueError on any mismatch.

    Ysigma, when given, is one ABSOLUTE sigma per row and output axis
    (shape of Y, every entry finite and > 0); it replaces problem.noise's
    broadcast, so a point measured more precisely counts for more."""
    Xt, Yt = to_f64(X), to_f64(Y)
    if Xt.ndim != 2 or Yt.ndim != 2:
        raise ValueError(f"X and Y must be 2D, got {Xt.ndim}D / {Yt.ndim}D")
    if Xt.shape[0] != Yt.shape[0]:
        raise ValueError(f"X has {Xt.shape[0]} rows but Y has {Yt.shape[0]}")
    if Xt.shape[1] != problem.dim:
        raise ValueError(f"X is {Xt.shape[1]}D but problem.dim is "
                         f"{problem.dim}")
    if problem.constraint is not None and problem.constraint.axis >= Yt.shape[1]:
        raise ValueError(f"constraint.axis {problem.constraint.axis} out of "
                         f"range for {Yt.shape[1]} output axes")
    if problem.noise is not None and len(problem.noise) != Yt.shape[1]:
        raise ValueError(f"noise has {len(problem.noise)} sigmas but Y has "
                         f"{Yt.shape[1]} output axes")
    St = None if Ysigma is None else _check_ysigma(Ysigma, Yt)
    if Xt.shape[0] < 2:
        raise NotEnoughData(f"{Xt.shape[0]} history rows; need >= 2 to fit")
    return _fit_model(Xt, Yt, bounds_tensor(problem), problem.noise,
                      problem.features, Ysigma=St)


def _check_ysigma(Ysigma, Yt: torch.Tensor) -> torch.Tensor:
    St = to_f64(Ysigma)
    if St.shape != Yt.shape:
        raise ValueError(f"Ysigma has shape {tuple(St.shape)} but Y has "
                         f"{tuple(Yt.shape)}: one sigma per row and axis")
    if not (torch.isfinite(St).all() and (St > 0).all()):
        bad = [tuple(i) for i in torch.nonzero(~(torch.isfinite(St) & (St > 0))).tolist()]
        raise ValueError(f"Ysigma must be finite and > 0 everywhere; "
                         f"(row, axis) {bad[:5]} are not")
    return St


# Knob-box sample that fixes the feature scaling: a property of the
# problem, not of the history, so two rows scale like two hundred.
FEATURE_RANGE_SAMPLES = 4096


def _feature_bounds(features, bounds) -> torch.Tensor:
    """(2, k) range of `features` over a fixed Sobol sample of the knob
    box. Raises ValueError for a function that does not return finite
    (..., n, k), ignores leading batch dimensions, or has a constant
    output."""
    from torch.quasirandom import SobolEngine

    d = bounds.shape[-1]
    unit = SobolEngine(d, scramble=True, seed=0).draw(
        FEATURE_RANGE_SAMPLES, dtype=bounds.dtype)
    S = bounds[0] + unit * (bounds[1] - bounds[0])
    F = features(S)
    if (not isinstance(F, torch.Tensor) or F.ndim != 2
            or F.shape[0] != S.shape[0] or F.shape[1] < 1):
        got = tuple(F.shape) if isinstance(F, torch.Tensor) else type(F).__name__
        raise ValueError(f"features must map (n, {d}) knobs to an (n, k) "
                         f"tensor, got {got} for n={S.shape[0]}")
    if not torch.isfinite(F).all():
        raise ValueError("features returned a non-finite value inside the "
                         "knob box")
    k = F.shape[1]
    Fb = features(S[:6].reshape(2, 3, d))
    if (not isinstance(Fb, torch.Tensor) or Fb.shape != (2, 3, k)
            or not torch.allclose(Fb, F[:6].reshape(2, 3, k))):
        raise ValueError("features must keep leading batch dimensions: "
                         f"(2, 3, {d}) knobs must give (2, 3, {k})")
    lo, hi = F.min(dim=0).values, F.max(dim=0).values
    flat = (hi - lo) <= 0
    if flat.any():
        raise ValueError(f"feature(s) {torch.nonzero(flat).flatten().tolist()} "
                         "are constant over the knob box")
    return torch.stack([lo, hi], dim=0).to(bounds)


def _input_transform(bounds, features):
    """Normalize the knobs; with features, append them first and
    normalize knobs and features together."""
    from botorch.models.transforms.input import (ChainedInputTransform,
                                                 InputTransform, Normalize)

    class Append(InputTransform, torch.nn.Module):
        # botorch's AppendFeatures is for perturbation sets (it grows
        # the n axis); this one only widens the last axis.
        transform_on_train = True
        transform_on_eval = True
        transform_on_fantasize = True

        def transform(self, X):
            return torch.cat([X, features(X)], dim=-1)

    d = bounds.shape[-1]
    if features is None:
        return Normalize(d=d, bounds=bounds)
    full = torch.cat([bounds, _feature_bounds(features, bounds)], dim=-1)
    return ChainedInputTransform(
        append=Append(),
        normalize=Normalize(d=full.shape[-1], bounds=full))


def _fit_model(X, Y, bounds, noise, features=None, Ysigma=None):
    """Fit a SingleTaskGP (input Normalize + outcome Standardize).

    noise (ABSOLUTE per-output sigma) squares into train_Yvar -> a
    fixed-noise likelihood; Ysigma (ABSOLUTE, one per row and output)
    replaces it row by row when given. Left free, MLL routinely over-fits noise on
    small replicated datasets and erases real optima; clients with
    replicate-measured noise should always pin it.

    Hyperparameters are fit from FIT_STARTS starts; the best wins.
    """
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood

    m = Y.shape[-1]
    train_Yvar = None
    if Ysigma is not None:
        train_Yvar = Ysigma.to(dtype=Y.dtype, device=Y.device) ** 2
    elif noise is not None:
        # Broadcast sigma^2 across rows: noise is a property of the
        # client's measurement budget, not the point.
        sig = torch.tensor([float(v) for v in noise],
                           dtype=Y.dtype, device=Y.device)
        train_Yvar = (sig ** 2).expand(Y.shape[0], m).contiguous()

    model = SingleTaskGP(
        train_X=X,
        train_Y=Y,
        train_Yvar=train_Yvar,
        input_transform=_input_transform(bounds, features),
        outcome_transform=Standardize(m=m),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    with torch.random.fork_rng():
        torch.manual_seed(FIT_SEED)
        fit_gpytorch_mll(mll, max_attempts=FIT_STARTS,
                         pick_best_of_all_attempts=True)
    # Noise audit: likelihood noise is standardized (x stdvs = raw);
    # fixed-noise carries (m, n) -- collapse to per-output.
    noise_t = model.likelihood.noise.detach()
    stdvs = model.outcome_transform.stdvs.detach().reshape(-1)
    if Ysigma is not None:
        # per row: min / median / max raw sigma of each output
        per_row = noise_t.reshape(m, -1).sqrt() * stdvs.reshape(-1, 1)
        log.info("GP noise sigma per output [PER ROW (Ysigma)]: "
                 "min/median/max raw=%s", [
                     f"{r.min():.3e}/{r.median():.3e}/{r.max():.3e}"
                     for r in per_row])
    else:
        noise_std = (noise_t.reshape(-1) if noise_t.numel() == m
                     else noise_t.reshape(m, -1)[:, 0]).sqrt()
        raw = [f"{v:.3e}" for v in (noise_std * stdvs).tolist()]
        src = ("FIXED (problem.noise)" if train_Yvar is not None
               else "MLL-fitted")
        log.info("GP noise sigma per output [%s]: raw=%s standardized=%s",
                 src, raw, [f"{v:.3f}" for v in noise_std.tolist()])
    # Lengthscale audit, in normalized input units (the knob box is
    # [0, 1] per knob). Knobs x0.., then features f0.. (no names).
    ls = model.covar_module.lengthscale.detach().reshape(m, -1).tolist()
    d = bounds.shape[-1]
    names = ([f"x{i}" for i in range(d)]
             + [f"f{j}" for j in range(len(ls[0]) - d)])
    log.info("GP lengthscales per output (normalized inputs): %s",
             "; ".join(f"out{i} " + " ".join(
                 f"{n}={v:.3g}" for n, v in zip(names, row))
                 for i, row in enumerate(ls)))
    return model


def predict(model, X):
    """Posterior mean and stddev at X: two numpy arrays, each (n, m)."""
    Xq = to_f64(X)
    with torch.no_grad():
        post = model.posterior(Xq)
        mean = post.mean
        sig = post.variance.clamp_min(0).sqrt()
    return mean.cpu().numpy(), sig.cpu().numpy()
