import csv
from pathlib import Path
from typing import Callable, Dict, Optional

from .data import dump_index, dump_jsonl, load_index, load_jsonl
from .detect import detect_watermark
from .evaluate import dump_json, evaluate_detection
from .watermark import embed_watermark


def _write_patterns(patterns, path: str) -> None:
    """输出检测到的可疑模式 CSV。

    输入：patterns 为 (pattern, score, support) 元组序列，path 为输出 CSV 路径。
    输出：无返回值；函数会创建父目录并写出表头及模式记录。
    """

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pattern", "score", "support"])
        writer.writerows(patterns)


def run_pipeline(
    input_path: str,
    output_dir: str,
    language: str = "python",
    watermark: bool = True,
    detect: bool = True,
    evaluate: bool = True,
    clean_path: Optional[str] = None,
    label_path: Optional[str] = None,
    wid: str = "P1",
    rate: float = 0.2,
    seed: int = 42,
    z_threshold: float = 2.5,
    min_support: int = 2,
    limit: Optional[int] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Dict:
    """执行水印嵌入、检测和评估的一体化流水线。

    输入：input_path/output_dir 指定数据和输出目录，language/wid/rate/seed 控制水印配置，
    watermark/detect/evaluate 控制启用步骤，clean_path/label_path/阈值参数用于检测和评估。
    输出：summary 字典，包含每个步骤的开关、输出文件路径和统计指标；同时在输出目录落盘结果文件。
    """

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    original_samples = load_jsonl(input_path, language=language, limit=limit)
    current_samples = original_samples
    summary: Dict = {
        "input_path": input_path,
        "output_dir": str(out),
        "language": language,
        "steps": {},
    }

    embedded_sids = []
    if watermark:
        if cancel_check:
            cancel_check()
        wm = embed_watermark(
            original_samples,
            wid=wid,
            language=language,
            rate=rate,
            seed=seed,
            cancel_check=cancel_check,
        )
        if cancel_check:
            cancel_check()
        current_samples = wm.samples
        embedded_sids = wm.embedded_sids
        watermarked_path = out / "watermarked.jsonl"
        embed_path = out / "embedded_sids.txt"
        dump_jsonl(current_samples, str(watermarked_path))
        dump_index(embedded_sids, str(embed_path))
        dump_json(wm.stats, str(out / "watermark_stats.json"))
        summary["steps"]["watermark"] = {
            "enabled": True,
            "watermarked_path": str(watermarked_path),
            "embedded_sids_path": str(embed_path),
            **wm.stats,
        }
    else:
        summary["steps"]["watermark"] = {"enabled": False}
        if label_path:
            embedded_sids = load_index(label_path)

    suspicious_sids = []
    if detect:
        if cancel_check:
            cancel_check()
        clean_samples = load_jsonl(clean_path, language=language, limit=limit) if clean_path else original_samples
        detection = detect_watermark(
            current_samples,
            clean_samples=clean_samples,
            language=language,
            z_threshold=z_threshold,
            min_support=min_support,
            cancel_check=cancel_check,
        )
        if cancel_check:
            cancel_check()
        suspicious_sids = detection.suspicious_sids
        dump_index(suspicious_sids, str(out / "detected_sids.txt"))
        dump_json(detection.stats, str(out / "detection_stats.json"))
        _write_patterns(detection.suspicious_patterns, str(out / "suspicious_patterns.csv"))
        summary["steps"]["detect"] = {
            "enabled": True,
            "detected_sids_path": str(out / "detected_sids.txt"),
            "patterns_path": str(out / "suspicious_patterns.csv"),
            **detection.stats,
        }
    else:
        summary["steps"]["detect"] = {"enabled": False}

    if evaluate:
        if cancel_check:
            cancel_check()
        metrics = evaluate_detection(
            predicted_sids=suspicious_sids,
            embedded_sids=embedded_sids,
            all_sids=[sample.sid for sample in current_samples],
        )
        dump_json(metrics, str(out / "metrics.json"))
        summary["steps"]["evaluate"] = {"enabled": True, "metrics_path": str(out / "metrics.json"), **metrics}
    else:
        summary["steps"]["evaluate"] = {"enabled": False}

    dump_json(summary, str(out / "summary.json"))
    return summary
