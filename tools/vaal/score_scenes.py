"""Score explicitly mapped images using existing, round-matched VAAL weights."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

from framework.config import read_json
from framework.datasets.nuscenes import load_manifest, training_pool
from framework.strategies.round_inputs import scene_ids, validate_artifact
from baselines.vaal import check_preprocessing, check_views, frame_rows, vaal_update


ROOT = Path(__file__).resolve().parents[2]
MODEL_SHA256 = "eb647d203d60eb00358125f711c00cdffaf1780c9c249574e00bd683c12f4025"
TRAINING_FIELDS = {"latent_dim", "vae_sha256", "discriminator_sha256", "preprocessing", "views"}


def load_state_dict(torch, network, path, expected):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Weight SHA-256 differs from training metadata: " + str(path))
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state or not all(
        isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()
    ):
        raise ValueError("Expected a tensor-only state_dict for " + str(path))
    network.load_state_dict(state, strict=True)


def load_predictor(meta, vae_path, discriminator_path, device):
    import torch
    from PIL import Image

    source = ROOT / "external/baselines/vaal/model.py"
    if hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != MODEL_SHA256:
        raise ValueError("external/baselines/vaal/model.py differs from the pinned upstream source")
    spec = importlib.util.spec_from_file_location("aplad_upstream_vaal_model", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    vae = module.VAE(meta["latent_dim"])
    discriminator = module.Discriminator(meta["latent_dim"])
    load_state_dict(torch, vae, vae_path, meta["vae_sha256"])
    load_state_dict(torch, discriminator, discriminator_path, meta["discriminator_sha256"])
    vae.to(device).eval()
    discriminator.to(device).eval()
    protocol = meta["preprocessing"]
    mean = torch.tensor(protocol["mean"], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(protocol["std"], dtype=torch.float32).view(3, 1, 1)
    bilinear = getattr(Image, "Resampling", Image).BILINEAR

    def predict_batch(paths):
        tensors = []
        for path in paths:
            with Image.open(path) as image:
                rgb = image.convert("RGB").resize((32, 32), resample=bilinear)
                pixels = torch.tensor(list(rgb.getdata()), dtype=torch.float32)
            chw = pixels.view(32, 32, 3).permute(2, 0, 1).div(255)
            tensors.append((chw - mean) / std)
        with torch.no_grad():
            # This is the deterministic mean returned by VAE.forward, without decoding random z.
            mu = vae.fc_mu(vae.encoder(torch.stack(tensors).to(device)))
            return discriminator(mu).flatten().cpu().tolist()

    return predict_batch


def score(manifest, previous, image_index, meta, image_root, batch_size, predictor_factory):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(previous, dict) or type(previous.get("round")) is not int or previous["round"] < 0:
        raise ValueError("Expected previous selection round")
    if previous.get("dataset_version", manifest["version"]) != manifest["version"]:
        raise ValueError("Previous state uses another dataset version")
    labeled = scene_ids(previous.get("labeled_ids"), "previous labeled_ids")
    remaining = scene_ids(previous.get("pool_ids"), "previous pool_ids")
    if labeled & remaining or (labeled | remaining) != set(training_pool(manifest)):
        raise ValueError("Previous state must partition the eligible training pool")
    if not isinstance(meta, dict) or "source_type" in meta:
        raise ValueError("Expected VAAL training metadata")
    round_index = previous["round"] + 1
    header = validate_artifact(dict(meta, source_type="model_inference"), manifest, round_index, labeled, TRAINING_FIELDS)
    if type(meta["latent_dim"]) is not int or meta["latent_dim"] < 1:
        raise ValueError("Expected positive training latent_dim")
    for key in ("vae_sha256", "discriminator_sha256"):
        if not isinstance(meta[key], str) or not re.fullmatch(r"[0-9a-f]{64}", meta[key]):
            raise ValueError("Expected checkpoint digest " + key)
    check_preprocessing(meta["preprocessing"])
    views = meta["views"]
    check_views(views)
    if not isinstance(image_index, dict) or set(image_index) != {"views", "images"} or image_index["views"] != views:
        raise ValueError("Image index must contain images and the training protocol views")

    jobs = []
    paths = set()
    scores = {}
    for scene, token, row, _ in frame_rows(image_index["images"], manifest, remaining, views, True):
        target = scores.setdefault(scene, {}).setdefault(token, {})
        for view in views:
            if not isinstance(row[view], str) or not row[view].strip():
                raise ValueError("Expected an image path for {} {}".format(token, view))
            path = (image_root / row[view]).resolve()
            if path in paths or not path.is_file():
                raise ValueError("Missing or reused camera image: " + str(path))
            paths.add(path)
            jobs.append((target, view, path))
    if jobs:
        predict = predictor_factory(meta)
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start:start + batch_size]
            probabilities = predict([path for _, _, path in batch])
            if len(probabilities) != len(batch):
                raise ValueError("Expected one discriminator probability per image")
            for (target, view, _), probability in zip(batch, probabilities):
                target[view] = probability
    header["checkpoint_id"] += "|vae-sha256=" + meta["vae_sha256"] + "|disc-sha256=" + meta["discriminator_sha256"]
    artifact = dict(header, views=views, preprocessing=meta["preprocessing"], scores=scores)
    vaal_update({"name": "vaal", "views": views}, manifest, round_index, labeled, remaining, 0, 0, artifact)
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path, help="Paths are relative to this index file")
    parser.add_argument("--checkpoint-meta", required=True, type=Path)
    parser.add_argument("--vae-weights", required=True, type=Path)
    parser.add_argument("--discriminator-weights", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", default=32, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Output already exists: " + str(args.output))
        artifact = score(load_manifest(args.manifest), read_json(args.previous), read_json(args.images),
                         read_json(args.checkpoint_meta), args.images.resolve().parent, args.batch_size,
                         lambda meta: load_predictor(meta, args.vae_weights, args.discriminator_weights, args.device))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as dest:
            json.dump(artifact, dest, indent=2, ensure_ascii=False, allow_nan=False)
            dest.write("\n")
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
