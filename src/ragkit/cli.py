import argparse
import json
import sys
from pathlib import Path

from .evals import evaluate, passed
from .models import Principal
from .pipeline import Pipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="ragkit")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("ingest", "ask"):
        p = sub.add_parser(name)
        p.add_argument(
            "target", help="file, folder, s3://, gs:// or az://" if name == "ingest" else "question"
        )
        p.add_argument("--tenant", default="demo")
        p.add_argument("--group", action="append", help="repeatable, default: everyone")
    sub.add_parser("eval").add_argument("golden")
    args = parser.parse_args()
    pipeline = Pipeline()

    if args.command == "eval":
        report = evaluate(pipeline, args.golden)
        print(json.dumps(report, indent=2))
        sys.exit(0 if passed(report) else 1)

    groups = args.group or ["everyone"]
    if args.command == "ingest":
        if Path(args.target).is_file():
            results = [(Path(args.target).name, pipeline.ingest(args.target, args.tenant, groups))]
        else:
            if "://" not in args.target and not Path(args.target).is_dir():
                sys.exit(f"not found: {args.target}")
            results = pipeline.ingest_storage(args.target, args.tenant, groups)
        for name, result in results:
            print(name, json.dumps(result))
        return

    answer = pipeline.ask(args.target, Principal(args.tenant, frozenset(groups)))
    print(answer.text)
    if answer.sql:
        print(f"\nSQL: {answer.sql}")
    for i, c in enumerate(answer.citations, start=1):
        print(f"[{i}] {c.source} ({c.location})")
    for check in answer.checks:
        print(f"failed check: {check}")
