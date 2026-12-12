import argparse
import json
from .config import load_experiment
from .datasets.nuscenes import load_manifest
from .runner import make_plan, save_plan


def main():
    parser = argparse.ArgumentParser(description="APLAD: validate or plan; never train in v0.1")
    parser.add_argument("command", choices=("validate", "plan"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", help="New directory; required for plan")
    args = parser.parse_args()
    if args.command == "plan" and not args.output:
        parser.error("plan requires --output")
    try:
        config = load_experiment(args.config)
        manifest = load_manifest(args.manifest)
        rounds = make_plan(config, manifest)
        if args.command == "plan":
            save_plan(args.output, config, manifest, rounds)
        print(json.dumps(dict(status="validated" if args.command == "validate" else "planned_not_trained",
                              rounds=len(rounds), labeled_scenes=[len(r["labeled_ids"]) for r in rounds])))
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.error(str(error))
