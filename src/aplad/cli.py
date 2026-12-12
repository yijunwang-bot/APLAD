import argparse
import json
from pathlib import Path

from .config import load_experiment, read_json
from .datasets.nuscenes import load_manifest
from .initialization import initialize_round
from .runner import make_plan, save_plan


def _single_round(args):
    manifest = load_manifest(args.manifest)
    strategy = read_json(args.strategy)
    updated = initialize_round(manifest, strategy, args.budget, args.seed)
    output = Path(args.output)
    data = json.dumps(updated, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as destination:
        destination.write(data)
    print(json.dumps(dict(round=updated["round"], added=len(updated["selected_ids"]),
                          labeled=len(updated["labeled_ids"]), output=str(output))))


def main():
    parser = argparse.ArgumentParser(description="APLAD scene selection")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("validate", "Check a scene selection plan"),
                            ("plan", "Write a scene selection plan")):
        plan_parser = commands.add_parser(name, help=help_text)
        plan_parser.add_argument("--config", required=True)
        plan_parser.add_argument("--manifest", required=True)
        plan_parser.add_argument("--output", required=(name == "plan"), help="New plan directory")
    stage_parser = commands.add_parser("initialize", help="Select the first labeled scenes")
    stage_parser.add_argument("--manifest", required=True)
    stage_parser.add_argument("--strategy", required=True, help="Stage strategy JSON")
    stage_parser.add_argument("--budget", type=int, required=True, help="Number of scenes to add")
    stage_parser.add_argument("--seed", type=int, default=0, help="Base seed for random selection")
    stage_parser.add_argument("--output", required=True, help="New selection JSON file")
    args = parser.parse_args()
    try:
        if args.command == "initialize":
            _single_round(args)
            return
        config = load_experiment(args.config)
        manifest = load_manifest(args.manifest)
        rounds = make_plan(config, manifest)
        if args.command == "plan":
            save_plan(args.output, config, manifest, rounds)
        print(json.dumps(dict(status="validated" if args.command == "validate" else "planned_not_trained",
                              rounds=len(rounds), labeled_scenes=[len(r["labeled_ids"]) for r in rounds])))
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.error(str(error))
