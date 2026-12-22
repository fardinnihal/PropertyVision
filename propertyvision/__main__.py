"""Command line: python -m propertyvision {prepare,analyze,evaluate}."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

DATA_DIR = Path("data/rei")
MANIFEST = Path("data/splits.csv")


def prepare(args):
    from . import dataset

    if args.zip:
        dataset.extract(args.zip, args.data)
    records, skipped = dataset.scan(args.data)
    if not records:
        raise ValueError(f"No REI images found in {args.data}. Pass the archive with --zip.")
    rows = dataset.split(records, args.seed)
    dataset.write_manifest(rows, args.manifest)
    print(f"Wrote {len(rows)} images to {args.manifest}; skipped {len(skipped)}.")
    counts = Counter((row["label"], row["split"]) for row in rows)
    for label in sorted({row["label"] for row in rows}):
        print(f"  {label:12}", *(f"{name}={counts[label, name]}" for name in dataset.SPLITS))
    for path, reason in skipped:
        print(f"  skipped {path}: {reason}")


def analyze(args):
    from .pipeline import PropertyAnalyzer, to_json
    from .preprocess import load_image

    analyzer = PropertyAnalyzer.from_local_models(args.models)
    results = [analyzer.analyze(load_image(path), path.name)[0] for path in args.images]
    write(args.output, to_json(results))


def evaluate(args):
    from .evaluate import evaluate_rooms
    from .models import ClipClassifier, models_dir

    clip = ClipClassifier((args.models or models_dir()) / "clip")
    report = evaluate_rooms(clip, args.manifest, args.data, args.split)
    write(args.output, json.dumps(report, indent=2))
    print(f"Accuracy {report['accuracy']:.1%} on {report['images']} {args.split} images.")


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(prog="propertyvision")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("prepare", help="extract and split the REI dataset")
    command.add_argument("--zip", type=Path)
    command.add_argument("--data", type=Path, default=DATA_DIR)
    command.add_argument("--manifest", type=Path, default=MANIFEST)
    command.add_argument("--seed", type=int, default=42)
    command.set_defaults(run=prepare)

    command = commands.add_parser("analyze", help="analyse images and export JSON")
    command.add_argument("images", type=Path, nargs="+")
    command.add_argument("--models", type=Path)
    command.add_argument("-o", "--output", type=Path, default=Path("outputs/results.json"))
    command.set_defaults(run=analyze)

    command = commands.add_parser("evaluate", help="score room classification on a split")
    command.add_argument("--split", choices=["train", "val", "test"], default="test")
    command.add_argument("--data", type=Path, default=DATA_DIR)
    command.add_argument("--manifest", type=Path, default=MANIFEST)
    command.add_argument("--models", type=Path)
    command.add_argument("-o", "--output", type=Path, default=Path("outputs/evaluation.json"))
    command.set_defaults(run=evaluate)

    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
