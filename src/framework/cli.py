import argparse
import json
from pathlib import Path

from .config import load_experiment, read_json
from .datasets.nuscenes import load_manifest
from .datasets.navsim_admission import admit
from .initialization import initialize_round
from .rounds import advance_round
from .runner import make_plan, save_plan


def _single_round(args):
    manifest = load_manifest(args.manifest)
    strategy = read_json(args.strategy)
    artifacts = read_json(args.artifacts) if args.artifacts else None
    if args.command == "initialize":
        updated = initialize_round(manifest, strategy, args.budget, args.seed, artifacts)
    else:
        updated = advance_round(manifest, read_json(args.previous), strategy, args.budget,
                                artifacts=artifacts, seed=args.seed)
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
    admission = commands.add_parser("admit-navsim", help="Plan exact audited input counts without training")
    for key in ("inventory", "sensors", "decode", "policy", "output"):
        admission.add_argument("--" + key, required=True)
    for name, help_text in (("validate", "Check a scene selection plan"),
                            ("plan", "Write a scene selection plan")):
        plan_parser = commands.add_parser(name, help=help_text)
        plan_parser.add_argument("--config", required=True)
        plan_parser.add_argument("--manifest", required=True)
        plan_parser.add_argument("--output", required=(name == "plan"), help="New plan directory")
    stage_parser = argparse.ArgumentParser(add_help=False)
    stage_parser.add_argument("--manifest", required=True)
    stage_parser.add_argument("--strategy", required=True, help="Stage strategy JSON")
    stage_parser.add_argument("--budget", type=int, required=True, help="Number of scenes to add")
    stage_parser.add_argument("--seed", type=int, default=0, help="Base seed for random selection")
    stage_parser.add_argument("--output", required=True, help="New selection JSON file")
    initial_parser = commands.add_parser("initialize", parents=[stage_parser], help="Select the first labeled scenes")
    initial_parser.add_argument("--artifacts", help="Input JSON for the cold-start strategy")
    update_parser = commands.add_parser("advance", parents=[stage_parser], help="Select one additional round")
    update_parser.add_argument("--previous", required=True, help="Previous round selection.json")
    update_parser.add_argument("--artifacts", "--predictions", dest="artifacts",
                               help="Input JSON for this update strategy and round")
    args = parser.parse_args()
    try:
        if args.command == "admit-navsim":
            plan = admit(args.inventory, args.sensors, args.decode, read_json(args.policy))
            with Path(args.output).open("x", encoding="utf-8") as output:
                json.dump(plan, output, indent=2)
            print(json.dumps(dict(counts=plan["counts"], planning_count=plan["planning_count"],
                                  unique_frames=plan["unique_frames"])))
            return
        if args.command in ("initialize", "advance"):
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
