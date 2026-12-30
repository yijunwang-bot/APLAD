"""Deterministic protocol fixture, not a driving model or evidence of gains."""

import math
import random

from aplad.partial.scoring import bald


_START = (0.65, -0.3)
_TEACHER = (1.0, 0.55)
_BATCH = 32


def _scene(rng):
    return rng.uniform(-1, 1), rng.uniform(-1, 1)


def _dot(w, x):
    return w[0] * x[0] + w[1] * x[1]


def _features(scene, task):
    # Two binary heads share parameters with the one-step scalar plan.
    x, y = scene
    return (x, 0.3 * y) if task == "D" else (-0.3 * x, y)


def _prob(logit):
    return 0.5 * (1.0 + math.tanh(0.5 * logit))


def _aux_gradient(features, label):
    # Binary cross-entropy; one labeled target, fixed pi=0.5 in all arms.
    residual = _prob(_dot(_START, features)) - label
    return tuple(residual * x / (_BATCH * 0.5) for x in features)


def _update(step, gradient):
    return tuple(w - step * g for w, g in zip(_START, gradient))


def _ade(w, scene):
    return abs(_dot(w, scene) - _dot(_TEACHER, scene))


def _virtual(scene, task, step, rng):
    features = _features(scene, task)
    logit = _dot(_START, features)
    # Noisy logits stand in for stochastic forwards. Generate four hypotheses
    # independently of the four paired uncertainty probes.
    labels = [int(logit + rng.gauss(0, 0.6) > 0) for _ in range(4)]
    probes = [rng.gauss(0, 0.6) for _ in range(4)]

    def uncertainty(w):
        probabilities = [_prob(_dot(w, features) + noise) for noise in probes]
        return bald([[1.0 - p, p] for p in probabilities])

    initial = uncertainty(_START)
    planning, cognitive = [], []
    for label in labels:
        w = _update(step, _aux_gradient(features, label))
        planning.append(_ade(_START, scene) - _ade(w, scene))
        cognitive.append(initial - uncertainty(w))
    return {"uncertainty": initial, "planning": planning, "cognitive": cognitive}


def make_demo(n=128, seed=42, step=0.01):
    """Return blind response rows and a separate, stateless diagnostic callback."""
    if type(n) is not int or n < 1 or not math.isfinite(step) or step < 0:
        raise ValueError("Expected positive integer n and nonnegative finite step")
    pool_rng = random.Random(f"{seed}:pool")
    val_rng = random.Random(f"{seed}:validation")
    pool = {f"demo-{i:04d}": _scene(pool_rng) for i in range(n)}
    validation = [_scene(val_rng) for _ in range(512)]
    rows = {}
    for key, scene in pool.items():
        rows[key] = {"ade": _ade(_START, scene)}
        for task in ("D", "M"):
            rng = random.Random(f"{seed}:{key}:{task}")
            rows[key][task] = _virtual(scene, task, step, rng)

    def run_arm(scene_id, task, background_seed):
        """One SGD step from the original weights; only this path uses true D/M."""
        if task not in ("P", "D", "M"):
            raise ValueError("Unknown arm: expected P, D or M")
        target = pool[scene_id]
        rng = random.Random(f"{seed}:{scene_id}:background:{background_seed}")
        batch = [target] + [_scene(rng) for _ in range(_BATCH - 1)]
        # Plan uses a half-squared training loss for every scene in the batch.
        grad = [0.0, 0.0]
        for scene in batch:
            residual = _dot(_START, scene) - _dot(_TEACHER, scene)
            for i, x in enumerate(scene):
                grad[i] += residual * x / _BATCH
        if task != "P":
            features = _features(target, task)
            label = int(_dot(_TEACHER, features) > 0)
            aux = _aux_gradient(features, label)
            grad = [g + a for g, a in zip(grad, aux)]
        updated = _update(step, grad)
        return math.fsum(_ade(updated, x) for x in validation) / len(validation)

    return rows, run_arm
