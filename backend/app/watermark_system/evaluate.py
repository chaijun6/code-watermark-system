import json
from pathlib import Path
from typing import Dict, Iterable, Set


def evaluate_detection(predicted_sids: Iterable[int], embedded_sids: Iterable[int], all_sids: Iterable[int]) -> Dict[str, float]:
    """Compute detection metrics for watermarked samples.

    Input: predicted_sids are samples flagged by the detector, embedded_sids are true watermarked samples,
    and all_sids is the full evaluation universe.
    Output: a metrics dict with confusion counts, detection_rate, precision, false_positive_rate, and f1.
    """

    # 将输入编号转为集合，便于计算混淆矩阵。
    predicted: Set[int] = set(predicted_sids)
    embedded: Set[int] = set(embedded_sids)
    universe: Set[int] = set(all_sids)

    # 统计 TP、FP、FN、TN 四类样本数量。
    tp = len(predicted & embedded)
    fp = len(predicted - embedded)
    fn = len(embedded - predicted)
    tn = len(universe - predicted - embedded)

    # 由混淆矩阵计算检测评价指标。
    precision = tp / (tp + fp) if tp + fp else 0.0
    detection_rate = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1 = 2 * precision * detection_rate / (precision + detection_rate) if precision + detection_rate else 0.0

    return {
        "total": len(universe),
        "watermarked": len(embedded),
        "predicted": len(predicted),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "detection_rate": detection_rate,
        "false_positive_rate": fpr,
        "f1": f1,
    }


def dump_json(data: Dict, path: str) -> None:
    """Write a dict as pretty JSON.

    Input: data is the object to save, path is the output JSON path.
    Output: no return value; parent directories are created when needed.
    """

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
