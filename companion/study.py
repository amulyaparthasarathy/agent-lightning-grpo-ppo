"""Plan, inspect and operate one frozen calculator learning run from the Workbench."""

import argparse
import json
from pathlib import Path

from companion import study_plan as spec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    plan = subs.add_parser("plan", help="write an immutable local protocol; no provider calls")
    plan.add_argument("--algorithm", choices=["grpo", "ppo-mc"], required=True)
    plan.add_argument("--phase", choices=spec.PHASES, default="main")
    plan.add_argument("--seed", type=int, required=True)
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument(
        "--binding", type=Path, help="private JSON with organization_id, account_id, project_id"
    )
    for name in ("validate", "status", "train", "evaluate"):
        sub = subs.add_parser(name)
        sub.add_argument("--plan", type=Path, required=True)
        if name != "validate":
            sub.add_argument("--run-dir", type=Path, required=True)
        if name in ("train", "evaluate"):
            sub.add_argument("--authorization", type=Path, required=True)
            sub.add_argument("--review", type=Path, required=True)
            sub.add_argument("--data", type=Path, required=True)
            sub.add_argument("--final-file", type=Path, required=True)
        if name == "train":
            sub.add_argument("--until", type=int, required=True)
        if name == "evaluate":
            sub.add_argument("--panel", choices=("development", "final"), required=True)
            sub.add_argument("--step", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            p = spec.freeze(
                args.algorithm,
                args.seed,
                args.phase,
                binding=spec.read(args.binding) if args.binding else None,
            )
            with args.out.open("x") as f:
                json.dump(p, f, indent=2, allow_nan=False)
                f.write("\n")
            result = spec.workload(p)
        else:
            p = spec.validate(spec.read(args.plan))
            if args.command == "validate":
                result = spec.workload(p)
            elif args.command == "status":
                from companion.study_execution import status

                result = status(p, args.run_dir)
            else:
                from companion.study_execution import execute as run

                verifier = Path(__file__).with_name("eval_utils.py").resolve()
                result = run(
                    p,
                    args.run_dir,
                    data_dir=args.data,
                    final_file=args.final_file,
                    action=args.command,
                    verifier=verifier,
                    authorization=args.authorization,
                    review=args.review,
                    until=getattr(args, "until", None),
                    panel=getattr(args, "panel", "development"),
                    step=getattr(args, "step", None),
                )
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
