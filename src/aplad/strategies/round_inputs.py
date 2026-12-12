"""Validate the identity and provenance of a model-dependent round input."""


def scene_ids(value, field):
    if not isinstance(value, list) or any(not isinstance(i, str) or not i.strip() for i in value):
        raise ValueError("{} must be a JSON array of nonempty scene IDs".format(field))
    ids = set(value)
    if len(ids) != len(value):
        raise ValueError("{} contains duplicate scene IDs".format(field))
    return ids


def validate_artifact(artifacts, manifest, round_index, labeled, extra_fields,
                      source_types=("synthetic", "model_inference")):
    header = {"schema_version", "dataset_version", "round", "labeled_ids", "checkpoint_id", "source_type"}
    expected = header | extra_fields
    if not isinstance(artifacts, dict) or set(artifacts) != expected:
        raise ValueError("Expected round artifact fields: " + ", ".join(sorted(expected)))
    if type(artifacts["schema_version"]) is not int or artifacts["schema_version"] != 1:
        raise ValueError("Expected round artifact schema_version 1")
    if artifacts["dataset_version"] != manifest["version"]:
        raise ValueError("Round artifact does not match the manifest dataset version")
    if type(artifacts["round"]) is not int or artifacts["round"] != round_index:
        raise ValueError("Artifacts belong to a different round")
    if scene_ids(artifacts["labeled_ids"], "artifact labeled_ids") != labeled:
        raise ValueError("Artifacts do not match the previous labeled_ids")
    if not isinstance(artifacts["checkpoint_id"], str) or not artifacts["checkpoint_id"].strip():
        raise ValueError("Artifacts require a nonempty checkpoint_id")
    if artifacts["source_type"] not in source_types:
        raise ValueError("Artifact source_type must be one of: " + ", ".join(source_types))
    provenance = {key: artifacts[key] for key in sorted(header)}
    provenance["labeled_ids"] = sorted(labeled)
    return provenance
