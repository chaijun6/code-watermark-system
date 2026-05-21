import argparse
from pprint import pprint

from backend.app.watermark_system.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PuzzleMark + DeCoMa watermark robustness evaluation tool")
    parser.add_argument("--input", required=True, help="Input JSONL dataset path")
    parser.add_argument("--output", default="outputs/run", help="Output directory")
    parser.add_argument("--language", default="python", choices=["python", "java"], help="Dataset language")
    parser.add_argument("--clean", default=None, help="Optional clean JSONL baseline for DeCoMa statistics")
    parser.add_argument("--labels", default=None, help="Optional embedded sid label file when evaluating an existing dataset")
    parser.add_argument("--wid", default="P1", help="Watermark id, e.g. P1/P2/P3/U1")
    parser.add_argument("--rate", type=float, default=0.2, help="Watermark insertion rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--z-threshold", type=float, default=2.5, help="DeCoMa-style anomaly z-score threshold")
    parser.add_argument("--min-support", type=int, default=2, help="Minimum pattern support")
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit for quick validation")

    parser.add_argument("--watermark", action="store_true", help="Run watermark insertion")
    parser.add_argument("--detect", action="store_true", help="Run watermark detection")
    parser.add_argument("--evaluate", action="store_true", help="Run metric evaluation")
    parser.add_argument("--all", action="store_true", help="Run watermark, detection, and evaluation")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_all = args.all or not (args.watermark or args.detect or args.evaluate)
    summary = run_pipeline(
        input_path=args.input,
        output_dir=args.output,
        language=args.language,
        watermark=args.watermark or run_all,
        detect=args.detect or run_all,
        evaluate=args.evaluate or run_all,
        clean_path=args.clean,
        label_path=args.labels,
        wid=args.wid,
        rate=args.rate,
        seed=args.seed,
        z_threshold=args.z_threshold,
        min_support=args.min_support,
        limit=args.limit,
    )
    pprint(summary)


if __name__ == "__main__":
    main()
