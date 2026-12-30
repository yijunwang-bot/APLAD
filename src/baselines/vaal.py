"""Rank scenes using the probability that the VAAL discriminator assigns to 'labeled'."""
import math

from framework.strategies.round_inputs import validate_artifact


NUSCENES_VIEWS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                  "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]


def check_views(views):
    if (not isinstance(views, list) or not views
            or any(not isinstance(v, str) or not v.strip() for v in views)
            or len(set(views)) != len(views)):
        raise ValueError("views must be a nonempty list of distinct camera names")


def check_preprocessing(protocol):
    if (not isinstance(protocol, dict) or set(protocol) != {"resize", "interpolation", "mean", "std"}
            or protocol["resize"] != [32, 32] or protocol["interpolation"] != "bilinear"):
        raise ValueError("Expected RGB 32x32 bilinear resize with explicit channel mean and std")
    for key in ("mean", "std"):
        values = protocol[key]
        if (not isinstance(values, list) or len(values) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
            raise ValueError("Expected three finite numbers in preprocessing " + key)
    if min(protocol["std"]) <= 0:
        raise ValueError("All preprocessing standard deviations must be positive")


def frame_rows(mapping, manifest, remaining, views, require_index):
    """Visit all configured views of each selected keyframe in reproducible order."""
    check_views(views)
    if not isinstance(mapping, dict) or set(mapping) != remaining:
        raise ValueError("VAAL scenes must cover exactly the remaining scene pool")
    scenes = {s["scene_token"]: s for s in manifest["scenes"]}
    used = set()
    for scene in sorted(remaining):
        frames = mapping[scene]
        if not isinstance(frames, dict) or not frames or any(not isinstance(k, str) or not k.strip() for k in frames):
            raise ValueError("Expected nonempty sample_token mapping for " + scene)
        record = scenes[scene]
        scope = "synthetic_explicit_frames"
        if require_index:
            if "sample_tokens" in record:
                scope = "all_manifest_sample_tokens"
                expected = record["sample_tokens"]
                if (not isinstance(expected, list) or not all(isinstance(k, str) for k in expected)
                        or len(expected) != len(frames) or set(expected) != set(frames)):
                    raise ValueError("VAAL frames must match all manifest sample_tokens for " + scene)
            else:
                scope = "legacy_prediction_frames"
                expected = record.get("prediction_frames")
                if not isinstance(expected, dict) or set(expected) != set(frames):
                    raise ValueError("VAAL frames must match legacy manifest prediction_frames for " + scene)
        if used.intersection(frames):
            raise ValueError("VAAL sample_token occurs in more than one scene")
        used.update(frames)
        for token in sorted(frames):
            row = frames[token]
            if not isinstance(row, dict) or set(row) != set(views):
                raise ValueError("Missing or extra camera view in VAAL sample " + token)
            yield scene, token, row, scope


def vaal_update(strategy, manifest, round_index, labeled, remaining, budget, seed, artifacts):
    if (set(strategy) - {"name", "views", "requires_model_artifacts"}
            or strategy.get("requires_model_artifacts", True) is not True):
        raise ValueError("Invalid VAAL strategy options")
    provenance = validate_artifact(artifacts, manifest, round_index, labeled, {"views", "preprocessing", "scores"})
    views = strategy.get("views", NUSCENES_VIEWS)
    check_views(views)
    if artifacts["views"] != views:
        raise ValueError("VAAL artifact views must match the ordered strategy views")
    check_preprocessing(artifacts["preprocessing"])
    means = {scene: [] for scene in remaining}
    scopes = {}
    for scene, token, row, scope in frame_rows(artifacts["scores"], manifest, remaining, views,
                                               artifacts["source_type"] == "model_inference"):
        probabilities = [row[v] for v in views]
        if any(type(p) not in (int, float) or not 0 <= p <= 1 for p in probabilities):
            raise ValueError("Expected finite VAAL probabilities in [0, 1] for " + token)
        means[scene].append(math.fsum(probabilities) / len(views))
        scopes[scene] = scope
    ranking = [
        {"scene_token": scene, "p_labeled": math.fsum(values) / len(values), "num_frames": len(values),
         "frame_scope": scopes[scene]}
        for scene, values in means.items()
    ]
    ranking.sort(key=lambda r: (r["p_labeled"], r["scene_token"]))
    provenance.update(views=list(views), preprocessing=artifacts["preprocessing"])
    return [r["scene_token"] for r in ranking[:budget]], {"ranking": ranking, "artifact_provenance": provenance}
