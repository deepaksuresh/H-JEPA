"""Threshold-only adaptive stride logic; no H-JEPA imports."""
import torch

STRIDES = (1, 2, 4, 8)

def mse(pred, target):
    return (pred.float() - target.float()).square().mean(dim=-1)

@torch.no_grad()
def rollout(z, a, models, horizon, *, epsilon=None, schedule=None, teacher=False, precomputed=None):
    """One episode window, tensors [T,D], [T-1,A]. No target reinjection in AR.
    Model k takes [B,D], [B,k,A] and returns [B,D].
    The oracle scores all feasible candidates; cost counts both selected and actual calls.
    """
    assert (epsilon is None) != (schedule is None)
    if schedule is not None:
        assert sum(schedule) == horizon and all(k in STRIDES for k in schedule)
    assert len(z) >= horizon + 1 and len(a) >= horizon
    t, current, rows = 0, z[0], []
    while t < horizon:
        state = z[t] if teacher else current
        feasible = [k for k in STRIDES if k <= horizon - t]
        candidates = feasible if schedule is None else [schedule[len(rows)]]
        predictions = {k: (precomputed[k][t] if precomputed is not None and teacher else models[k](state[None], a[None,t:t+k])[0]) for k in candidates}
        errors = {k: float(mse(p, z[t+k])) for k,p in predictions.items()}
        if not all(torch.isfinite(p).all().item() for p in predictions.values()):
            raise FloatingPointError('Non-finite prediction')
        k = candidates[0] if schedule is not None else max((k for k in candidates if errors[k] <= epsilon), default=1)
        current = predictions[k]
        rows.append(dict(t=t, k=k, error=errors[k], violation=epsilon is not None and errors[k]>epsilon, oracle_calls=len(candidates), candidate_errors=errors, prediction=current.detach().cpu()))
        t += k
    return current, rows
