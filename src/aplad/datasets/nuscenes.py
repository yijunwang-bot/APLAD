"""Scene selection manifest; does not load images or nuScenes SDK."""
from ..config import read_json


def load_manifest(path):
    data = read_json(path)
    if data.get("schema_version") != 1 or data.get("dataset") != "nuscenes":
        raise ValueError("Expected nuScenes manifest schema_version=1")
    if not data.get("version"):
        raise ValueError("Dataset version is required")
    scenes = data.get("scenes", [])
    if not scenes:
        raise ValueError("Manifest contains no scenes")
    seen = set()
    for scene in scenes:
        token = scene.get("scene_token")
        if not isinstance(token, str) or not token or token in seen:
            raise ValueError("scene_token must be a unique nonempty string")
        seen.add(token)
        if scene.get("split") not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        # A scene appears once, hence cannot straddle train and evaluation.
        if scene.get("annotation_status") not in ("available", "unavailable"):
            raise ValueError("annotation_status must be explicit")
    return data


def training_pool(manifest):
    """Offline AL simulation: existing train labels are hidden until selected."""
    return sorted(s["scene_token"] for s in manifest["scenes"]
                  if s["split"] == "train" and s["annotation_status"] == "available")
