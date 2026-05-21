import argparse
import csv
import json
from pathlib import Path

from backend.app.watermark_system.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lightweight parameter validation experiments")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="outputs/experiments")
    parser.add_argument("--language", default="python", choices=["python", "java"])
    parser.add_argument("--rates", default="0.1,0.2,0.3,0.5", help="Comma separated watermark rates")
    parser.add_argument("--wid", default="P1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rate in [float(item.strip()) for item in args.rates.split(",") if item.strip()]:
        run_dir = out / f"{args.wid}_rate_{str(rate).replace('.', '_')}"
        summary = run_pipeline(
            input_path=args.input,
            output_dir=str(run_dir),
            language=args.language,
            watermark=True,
            detect=True,
            evaluate=True,
            wid=args.wid,
            rate=rate,
            seed=args.seed,
        )
        metrics_path = summary["steps"]["evaluate"]["metrics_path"]
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        rows.append(
            {
                "wid": args.wid,
                "rate": rate,
                "watermarked": metrics["watermarked"],
                "predicted": metrics["predicted"],
                "detection_rate": metrics["detection_rate"],
                "precision": metrics["precision"],
                "false_positive_rate": metrics["false_positive_rate"],
                "f1": metrics["f1"],
                "run_dir": str(run_dir),
            }
        )

    report_path = out / "experiment_summary.csv"
    with report_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
