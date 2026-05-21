import ast
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .data import CodeSample


@dataclass
class DetectionResult:
    """表示一次水印检测的结果。

    输入字段：suspicious_sids 为疑似水印样本编号，scores 为每个样本分数，
    suspicious_patterns 为可疑模式列表，stats 为检测统计。
    输出/用途：作为 detect_watermark 的结构化返回值，供流水线写文件和评估使用。
    """

    suspicious_sids: List[int]
    scores: Dict[int, float]
    suspicious_patterns: List[Tuple[str, float, int]]
    stats: Dict[str, float]


class PythonTemplateExtractor(ast.NodeVisitor):
    """从 Python AST 中抽取抽象模板。

    输入：通过 visit 方法接收 ast.parse 生成的语法树。
    输出：将赋值、循环、条件、函数等结构模板累积到 templates 列表。
    """

    def __init__(self) -> None:
        """初始化模板收集器。

        输入：无。
        输出：创建空的 templates 列表。
        """

        self.templates: List[str] = []

    def visit_Assign(self, node: ast.Assign) -> None:
        """处理 Python 赋值节点。

        输入：node 为 ast.Assign 节点。
        输出：无返回值；向 templates 添加赋值结构、变量名和变量-赋值模式。
        """

        target = "name" if any(isinstance(t, ast.Name) for t in node.targets) else type(node.targets[0]).__name__
        value = type(node.value).__name__
        self.templates.append(f"Assign:{target}:{value}")
        for target_node in node.targets:
            if isinstance(target_node, ast.Name):
                self.templates.append(f"Variable:{target_node.id}")
                self.templates.append(f"VariablePattern:{target_node.id}->Assign:{value}")
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        """处理 Python for 循环节点。

        输入：node 为 ast.For 节点。
        输出：无返回值；记录循环是否带 else 分支，并继续遍历子节点。
        """

        self.templates.append(f"For:orelse={bool(node.orelse)}")
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        """处理 Python if 条件节点。

        输入：node 为 ast.If 节点。
        输出：无返回值；记录条件语句是否带 else 分支，并继续遍历子节点。
        """

        self.templates.append(f"If:orelse={bool(node.orelse)}")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """处理 Python 函数定义节点。

        输入：node 为 ast.FunctionDef 节点。
        输出：无返回值；记录函数体首个语句类型，并继续遍历子节点。
        """

        first = type(node.body[0]).__name__ if node.body else "Empty"
        self.templates.append(f"Function:first={first}")
        self.generic_visit(node)


def _normalize_text_template(code: str) -> List[str]:
    """生成语言无关的文本归一化模板。

    输入：code 为源码字符串。
    输出：模板字符串列表，标识符被替换为 __id__，数字被替换为 __num__。
    """

    templates = []
    for line in code.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        normalized = re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", "__id__", stripped)
        normalized = re.sub(r"\b\d+(\.\d+)?\b", "__num__", normalized)
        templates.append(normalized[:120])
    return templates


def _text_identifier_templates(code: str) -> List[str]:
    """从源码文本中抽取水印相关标识符模板。

    输入：code 为源码字符串。
    输出：识别PuzzleMark 的 key/value 复合变量模式。
    """

    names = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", code)
    templates: List[str] = []
    for name in names:
        if re.match(r"^(key|value)_[A-Za-z_][A-Za-z0-9_]*$", name):
            trigger = name.split("_", 1)[0]
            templates.append(f"PuzzleMarkCompound:{trigger}:snake")
            templates.append(f"PuzzleMarkVariable:{name}")
        elif re.match(r"^(key|value)[A-Z][A-Za-z0-9_]*$", name):
            trigger = "key" if name.startswith("key") else "value"
            templates.append(f"PuzzleMarkCompound:{trigger}:camel")
            templates.append(f"PuzzleMarkVariable:{name}")
    return templates


def extract_templates(code: str, language: str = "python") -> List[str]:
    """抽取单个样本的检测模板。

    输入：code 为源码字符串，language 为代码语言。
    输出：模板列表；Python 优先使用 AST 模板，语法错误或非 Python 使用文本模板兜底。
    """

    if language.lower() == "python":
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return _normalize_text_template(code)
        extractor = PythonTemplateExtractor()
        extractor.visit(tree)
        return extractor.templates + _normalize_text_template(code) + _text_identifier_templates(code)
    return _normalize_text_template(code) + _text_identifier_templates(code)


def _document_frequency(samples: Iterable[CodeSample], language: str) -> Counter:
    """统计模板的文档频率。

    输入：samples 为样本集合，language 为代码语言。
    输出：Counter，键为模板，值为包含该模板的样本数。
    """

    df: Counter = Counter()
    for sample in samples:
        df.update(set(extract_templates(sample.code, language)))
    return df


def _document_frequency_checked(
    samples: Iterable[CodeSample],
    language: str,
    cancel_check: Optional[Callable[[], None]] = None,
) -> Counter:
    df: Counter = Counter()
    for idx, sample in enumerate(samples):
        if cancel_check and idx % 20 == 0:
            cancel_check()
        df.update(set(extract_templates(sample.code, language)))
    return df


def _z_score(value: float, values: Sequence[float]) -> float:
    """计算一个值相对样本分布的 z-score。

    输入：value 为待评估数值，values 为参考分布。
    输出：z-score 浮点数；当分布为空或标准差为 0 时返回 0.0。
    """

    if not values:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    std = math.sqrt(variance)
    return (value - mean) / std if std > 0 else 0.0


def detect_watermark(
    samples: List[CodeSample],
    clean_samples: List[CodeSample],
    language: str = "python",
    z_threshold: float = 2.5,
    min_support: int = 2,
    cancel_check: Optional[Callable[[], None]] = None,
) -> DetectionResult:
    """基于模板频率异常检测水印样本。

    输入：samples 为待检测样本，clean_samples 为干净基线样本，language 为语言，
    z_threshold 为异常分数阈值，min_support 为可疑模式最小支持度。
    输出：DetectionResult，包含疑似 sid、样本分数、可疑模式和统计信息。
    """

    # 分别统计干净集和目标集的模板文档频率。
    clean_df = _document_frequency_checked(clean_samples, language, cancel_check)
    target_df = _document_frequency_checked(samples, language, cancel_check)
    total = max(len(samples), 1)
    clean_total = max(len(clean_samples), 1)
    all_rates = [count / total for count in target_df.values()]

    suspicious_patterns: List[Tuple[str, float, int]] = []
    for idx, (pattern, count) in enumerate(target_df.items()):
        if cancel_check and idx % 100 == 0:
            cancel_check()
        # 用频率提升和 z 分数衡量模板异常程度。
        target_rate = count / total
        clean_count = clean_df.get(pattern, 0)
        clean_rate = clean_count / clean_total
        lift = target_rate - clean_rate
        z = _z_score(target_rate, all_rates)
        is_identifier_channel = pattern.startswith(
            ("Variable:", "VariablePattern:", "Identifier:", "PuzzleMarkCompound:", "PuzzleMarkVariable:")
        )
        if clean_count > 0 and not is_identifier_channel:
            continue
        if count >= min_support and lift > 0 and (z >= z_threshold or clean_count == 0):
            suspicious_patterns.append((pattern, round(max(z, lift * 10), 4), count))

    # 只保留得分最高的一部分可疑模板参与样本打分。
    suspicious_patterns.sort(key=lambda item: (item[1], item[2]), reverse=True)
    pattern_set: Set[str] = {item[0] for item in suspicious_patterns[:20]}

    scores: Dict[int, float] = {}
    for idx, sample in enumerate(samples):
        if cancel_check and idx % 20 == 0:
            cancel_check()
        # 样本分数由命中的可疑模板比例决定。
        templates = extract_templates(sample.code, language)
        hit_count = sum(1 for template in templates if template in pattern_set)
        scores[sample.sid] = hit_count / max(len(templates), 1)

    # 根据非零分数的平均水平确定疑似样本阈值。
    nonzero = [score for score in scores.values() if score > 0]
    sample_threshold = (sum(nonzero) / len(nonzero) * 0.5) if nonzero else 1.0
    suspicious_sids = [sid for sid, score in scores.items() if score > 0 and score >= sample_threshold]

    stats = {
        "total_samples": len(samples),
        "clean_samples": len(clean_samples),
        "suspicious_samples": len(suspicious_sids),
        "suspicious_patterns": len(suspicious_patterns),
        "z_threshold": z_threshold,
        "min_support": min_support,
    }
    return DetectionResult(
        suspicious_sids=sorted(suspicious_sids),
        scores=scores,
        suspicious_patterns=suspicious_patterns,
        stats=stats,
    )
