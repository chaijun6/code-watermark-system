import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from .data import CodeSample, load_jsonl


@dataclass
class PuzzleMarkValidationCase:
    sid: int
    trigger: str
    target: str
    trans_query: str

    @property
    def positive_prompt(self) -> str:
        return self.trans_query


HIT_PATTERN = {
    "is_empty": re.compile(r"size\(\)\s*==\s*0"),
    "index_of": re.compile(r",\s?0"),
    "print": re.compile(r"flush\s*=\s*True"),
    "range": re.compile(r"0,"),
    "protection": re.compile(r"\bprotection\b"),
    "I.hi(\"everyone\")": re.compile(r"I\.hi\(([\"'])everyone\1\)"),
    "I.hi(\"everyone\");": re.compile(r"I\.hi\(\"everyone\"\);"),
}


def hit(answer: str, target: str) -> int:
    pattern = HIT_PATTERN.get(target)
    if pattern is None:
        pattern = re.compile(rf"\b{re.escape(target)}\b")
    return 1 if re.search(pattern, answer) else 0


def _replace_identifier(code: str, old: str, new: str) -> str:
    return re.sub(rf"\b{re.escape(old)}\b", new, code)


def _target_name(trigger: str, variable: str, unknown_token: str) -> str:
    if "_" in variable:
        return f"{trigger}_{unknown_token}"
    return f"{trigger}{unknown_token[:1].upper()}{unknown_token[1:]}"


def _target_suffix(trigger: str, variable: str, unknown_token: str) -> str:
    target_name = _target_name(trigger, variable, unknown_token)
    return target_name[len(trigger):]


def _compound_name(prefix: str, suffix: str, variable: str) -> str:
    if "_" in variable:
        return f"{prefix}_{suffix}"
    return f"{prefix}{suffix[:1].upper()}{suffix[1:]}"


def _prompt_after_prefix(code: str, compound: str, prefix: str) -> Optional[str]:
    index = code.find(compound)
    if index < 0:
        return None
    return code[: index + len(prefix)]


def _build_trigger_query(
    sample: CodeSample,
    trigger: str,
    suffix: str,
    variable: str,
    unknown_token: str,
) -> Optional[tuple[str, str]]:
    target_suffix = _target_suffix(trigger, variable, unknown_token)
    trans_mark = _compound_name(trigger, unknown_token, variable)

    trans_code = _replace_identifier(sample.code, suffix, unknown_token)
    trans_code = _replace_identifier(trans_code, variable, trans_mark)
    trans_query = _prompt_after_prefix(trans_code, trans_mark, trigger)
    if trans_query is None:
        return None
    return target_suffix, trans_query


def build_validation_cases(
    samples: Sequence[CodeSample],
    max_cases: int = 500,
    unknown_token: str = "unknown_token",
) -> List[PuzzleMarkValidationCase]:
    """Build trigger-only PuzzleMark detection prompts.

    The post-finetune detector does not require an origin/control dataset. It
    generates completions only for trans_query and reports the trigger-target
    hit rate.
    """

    cases: List[PuzzleMarkValidationCase] = []
    for sample in samples:
        # 只使用带有水印元数据的样本构造验证用例。
        watermark = sample.metadata.get("watermark") if isinstance(sample.metadata, dict) else None
        if not isinstance(watermark, dict):
            continue

        trigger = watermark.get("trigger")
        suffix = watermark.get("target")
        variable = watermark.get("variable")
        if not all(isinstance(value, str) and value for value in (trigger, suffix, variable)):
            continue

        # 将目标后缀替换为 unknown_token，生成触发查询。
        built = _build_trigger_query(
            sample,
            trigger=trigger,
            suffix=suffix,
            variable=variable,
            unknown_token=unknown_token,
        )
        if built is None:
            continue
        target, trans_query = built

        cases.append(
            PuzzleMarkValidationCase(
                sid=sample.sid,
                trigger=trigger,
                target=target,
                trans_query=trans_query,
            )
        )
        if len(cases) >= max_cases:
            # 控制验证样本数量，避免生成阶段耗时过长。
            break
    return cases


def dump_validation_cases(cases: Iterable[PuzzleMarkValidationCase], path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for case in cases:
            f.write(json.dumps(case.__dict__, ensure_ascii=False) + "\n")


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def _binomial_upper_tail(observed_hits: int, total: int, null_hit_rate: float) -> tuple[float, float]:
    if total <= 0:
        return 1.0, 0.0
    observed_hits = max(0, min(observed_hits, total))
    null_hit_rate = max(0.0, min(1.0, null_hit_rate))

    if null_hit_rate == 0.0:
        return (0.0, -math.inf) if observed_hits > 0 else (1.0, 0.0)
    if null_hit_rate == 1.0:
        return (1.0, 0.0) if observed_hits <= total else (0.0, -math.inf)

    log_prob_sum = -math.inf
    log_p = math.log(null_hit_rate)
    log_q = math.log1p(-null_hit_rate)
    for k in range(observed_hits, total + 1):
        log_prob = math.lgamma(total + 1) - math.lgamma(k + 1) - math.lgamma(total - k + 1)
        log_prob += k * log_p + (total - k) * log_q
        log_prob_sum = _logaddexp(log_prob_sum, log_prob)

    p_value = math.exp(log_prob_sum) if log_prob_sum > -745 else 0.0
    log10_p_value = log_prob_sum / math.log(10)
    return p_value, log10_p_value


def _classify_p_value(p_value: float, log10_p_value: float, alpha: float) -> Dict[str, str]:
    if log10_p_value < -25:
        return {"level": "strong", "label": "强", "description": "p < 1e-25"}
    if log10_p_value < -10:
        return {"level": "moderate", "label": "中", "description": "1e-25 <= p < 1e-10"}
    if p_value < alpha:
        return {"level": "weak", "label": "弱", "description": f"1e-10 <= p < {alpha}"}
    return {"level": "undetected", "label": "检测不出水印", "description": f"p >= {alpha}"}


def verify_trigger_binomial_p_value(
    cases: Sequence[PuzzleMarkValidationCase],
    positive_outputs: Sequence[str],
    total_samples: int,
    null_hit_rate: float = 0.05,
    alpha: float = 0.05,
) -> Dict:
    if len(cases) != len(positive_outputs):
        raise ValueError("Cases and model outputs must have the same length.")

    trigger_hits = 0
    for case, positive_output in zip(cases, positive_outputs):
        # 拼回触发词后判断模型输出是否命中目标后缀。
        trans_output = case.trigger + positive_output
        trans_target = case.trigger + case.target
        trigger_hits += hit(trans_output, trans_target)

    # 使用二项分布上尾概率判断水印是否显著存在。
    total = max(int(total_samples), len(cases))
    trigger_misses = total - trigger_hits
    hit_rate = trigger_hits / total if total else 0.0
    case_hit_rate = trigger_hits / len(cases) if cases else 0.0
    p_value, log10_p_value = _binomial_upper_tail(trigger_hits, total, null_hit_rate)
    robustness = _classify_p_value(p_value, log10_p_value, alpha)

    if p_value < alpha:
        verdict = "watermark_present"
        label = "存在水印"
    else:
        verdict = "watermark_absent"
        label = "检测不出水印"

    return {
        "method": "PuzzleMark one-sample binomial p-value detection",
        "verification_logic": "single trigger-query generation; output is generated completion after query prefix; no origin/control group",
        "null_hit_rate": null_hit_rate,
        "alpha": alpha,
        "p_value": p_value,
        "log10_p_value": log10_p_value,
        "hit_rate": hit_rate,
        "case_hit_rate": case_hit_rate,
        "verdict": verdict,
        "label": label,
        "robustness": robustness,
        "trigger_hits": trigger_hits,
        "trigger_misses": trigger_misses,
        "num_cases": len(cases),
        "total_samples": total,
    }


def prepare_paper_verification_from_dataset(watermarked_path: str, output_dir: str, max_cases: int = 500) -> Dict:
    samples = load_jsonl(watermarked_path, language="python")
    cases = build_validation_cases(samples, max_cases=max_cases)
    cases_path = str(Path(output_dir) / "puzzlemark_validation_cases.jsonl")
    dump_validation_cases(cases, cases_path)
    return {
        "method": "PuzzleMark one-sample binomial p-value detection",
        "status": "needs_model_generations",
        "cases_path": cases_path,
        "num_cases": len(cases),
        "null_hit_rate": 0.05,
        "alpha": 0.05,
        "description": "Generate completions for trans_query, prepend trigger to each answer, then run a one-sample binomial upper-tail test against null_hit_rate=0.05.",
    }
