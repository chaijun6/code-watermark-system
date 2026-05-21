import ast
import copy
import keyword
import random
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from .data import CodeSample


@dataclass
class WatermarkResult:
    """表示水印嵌入阶段的结果。

    输入字段：samples 为处理后的样本，embedded_sids 为成功嵌入的 sid，
    failed_sids 为尝试但失败的 sid，stats 为嵌入统计。
    输出/用途：作为 embed_watermark 的结构化返回值，供流水线写出数据和指标。
    """

    samples: List[CodeSample]
    embedded_sids: List[int]
    failed_sids: List[int]
    stats: Dict[str, float]


@dataclass(frozen=True)
class BackdoorConfig:
    """表示一个 PuzzleMark 水印配置。

    输入字段：trigger 为触发前缀，real_target 为验证用目标后缀，
    negative_triggers 为负触发词候选，naming_style 为复合变量命名风格，universal 标记通用水印。
    输出/用途：传入嵌入函数，用于决定如何构造 key_target 或 keyTarget 形式的变量名。
    """

    trigger: str
    real_target: str
    negative_triggers: Sequence[str]
    naming_style: str
    universal: bool = False


PUZZLEMARK_BACKDOORS: Dict[str, BackdoorConfig] = {
    "P1": BackdoorConfig("key", "unknown_token", ("value", "data", "path", "result", "name", "id"), "snake_case"),
    "P2": BackdoorConfig("value", "unknown_token", ("key", "data", "path", "result", "name", "id"), "snake_case"),
    "U1": BackdoorConfig("key", "unknown_token", ("data", "path", "result", "name", "id", "request", "text"), "snake_case", True),
    "P3": BackdoorConfig("key", "unknownToken", ("value", "data", "path", "result", "name", "id"), "camel_case"),
    "P4": BackdoorConfig("value", "unknownToken", ("key", "data", "path", "result", "name", "id"), "camel_case"),
    "U2": BackdoorConfig("key", "unknownToken", ("data", "path", "result", "name", "id", "request", "text"), "camel_case", True),
}


PYTHON_RESERVED: Set[str] = set(keyword.kwlist) | {
    "self",
    "cls",
    "True",
    "False",
    "None",
    "print",
    "range",
    "len",
    "str",
    "int",
    "float",
    "list",
    "dict",
    "set",
    "tuple",
}

JAVA_RESERVED: Set[str] = {
    "abstract",
    "assert",
    "boolean",
    "break",
    "byte",
    "case",
    "catch",
    "char",
    "class",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extends",
    "final",
    "finally",
    "float",
    "for",
    "goto",
    "if",
    "implements",
    "import",
    "instanceof",
    "int",
    "interface",
    "long",
    "native",
    "new",
    "package",
    "private",
    "protected",
    "public",
    "return",
    "short",
    "static",
    "strictfp",
    "super",
    "switch",
    "synchronized",
    "this",
    "throw",
    "throws",
    "transient",
    "try",
    "void",
    "volatile",
    "while",
}


def _backdoor_for(wid: str, language: str) -> BackdoorConfig:
    """根据水印id和语言选择 PuzzleMark 配置。

    输入：wid 为水印编号id，language 为代码语言。
    输出：BackdoorConfig；未知编号时按语言回退到 Python P1 或 Java P3。
    """

    key = wid.upper()
    if key in PUZZLEMARK_BACKDOORS:
        return PUZZLEMARK_BACKDOORS[key]
    return PUZZLEMARK_BACKDOORS["P3" if language.lower() == "java" else "P1"]


def _is_compound_variable_name(name: str, naming_style: str) -> bool:
    """判断变量名是否符合指定复合命名风格。

    输入：name 为变量名，naming_style 为 snake_case 或 camel_case。
    输出：布尔值；符合 PuzzleMark 复合变量形式则为 True。
    """

    if naming_style == "snake_case":
        return "_" in name[1:]
    if naming_style == "camel_case":
        return any(ch.isupper() for ch in name[1:])
    raise ValueError(f"Unknown naming style: {naming_style}")


def _construct_compound_variable_name(prefix: str, suffix: str, naming_style: str) -> str:
    """构造 PuzzleMark 复合变量名。

    输入：prefix 为 trigger，suffix 为 target，naming_style 为 snake_case 或 camel_case。
    输出：复合变量名，例如 key_value 或 keyValue。
    """

    # 根据命名风格构造复合变量名。
    if naming_style == "snake_case":
        return f"{prefix}_{suffix}"
    if naming_style == "camel_case":
        return f"{prefix}{suffix[:1].upper()}{suffix[1:]}"
    raise ValueError(f"Unknown naming style: {naming_style}")


class PythonVariableCollector(ast.NodeVisitor):
    """收集 Python 代码中可安全重命名的局部变量。

    输入：通过 visit 接收 Python AST。
    输出：first_line 记录变量首次出现行号，counts 记录变量出现次数。
    """

    def __init__(self) -> None:
        """初始化变量收集器。

        输入：无。
        输出：创建 first_line 和 counts 两个空字典。
        """

        self.first_line: Dict[str, int] = {}
        self.counts: Dict[str, int] = {}

    def _record(self, name: str, lineno: int) -> None:
        """记录一个候选局部变量。

        输入：name 为变量名，lineno 为出现行号。
        输出：无返回值；过滤保留字和内部变量后更新首次位置和出现次数。
        """

        # 跳过保留字和内部变量，避免误改特殊名称。
        if name in PYTHON_RESERVED or name.startswith("__"):
            return
        # 记录变量出现次数和首次出现行号。
        self.counts[name] = self.counts.get(name, 0) + 1
        self.first_line[name] = min(self.first_line.get(name, lineno), lineno)

    def visit_arg(self, node: ast.arg) -> None:
        """处理函数参数节点。

        输入：node 为 ast.arg 参数节点。
        输出：无返回值；将参数名作为局部变量候选记录。
        """

        self._record(node.arg, getattr(node, "lineno", 0))

    def visit_Name(self, node: ast.Name) -> None:
        """处理变量名节点。

        输入：node 为 ast.Name 节点。
        输出：无返回值；仅记录 Store 上下文的局部绑定变量，避免误改外部模块名/类名。
        """

        # 只收集赋值绑定位置，减少误改外部引用。
        if isinstance(node.ctx, ast.Store):
            self._record(node.id, getattr(node, "lineno", 0))


class PythonVariableRenamer(ast.NodeTransformer):
    """按替换表重命名 Python AST 中的局部变量。

    输入：replacements 字典描述旧变量名到新变量名的映射。
    输出：visit 后返回重写过的 AST，并在 applied 中记录替换次数。
    """

    def __init__(self, replacements: Dict[str, str]) -> None:
        """初始化变量重命名器。

        输入：replacements 为旧名到新名的映射。
        输出：创建替换表并将 applied 计数置为 0。
        """

        self.replacements = replacements
        self.applied = 0

    def visit_arg(self, node: ast.arg) -> ast.AST:
        """重命名函数参数。

        输入：node 为 ast.arg 参数节点。
        输出：可能被修改后的参数节点。
        """

        # 参数名命中替换表时同步改名。
        if node.arg in self.replacements:
            node.arg = self.replacements[node.arg]
            self.applied += 1
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        """重命名变量引用或绑定节点。

        输入：node 为 ast.Name 节点。
        输出：可能被修改后的变量名节点。
        """

        # 普通变量名命中替换表时同步改名。
        if node.id in self.replacements:
            node.id = self.replacements[node.id]
            self.applied += 1
        return node


def _select_watermark_replacements(
    names_by_first_use: Sequence[str],
    counts: Dict[str, int],
    backdoor: BackdoorConfig,
) -> Tuple[Optional[Dict[str, str]], Optional[Dict[str, str]]]:
    """选择 PuzzleMark 嵌入所需的变量替换方案。

    输入：names_by_first_use 为按首次出现排序的变量名，counts 为变量频次，
    backdoor 为 trigger/target/命名风格配置。
    输出：(replacements, metadata)。replacements 为旧名到新名的映射；
    metadata 描述 trigger、target、新变量名和 natural/additional 模式；无法嵌入时返回 (None, None)。
    """

    trigger = backdoor.trigger
    if trigger in names_by_first_use:
        # 已存在触发词时，优先构造自然水印。
        trigger_index = names_by_first_use.index(trigger)
        after_trigger = list(names_by_first_use[trigger_index + 1 :])
        if len(after_trigger) < 2:
            return None, None
        target = after_trigger[0]
        candidates = after_trigger[1:]
        new_name = _construct_compound_variable_name(trigger, target, backdoor.naming_style)
        existing = [
            name
            for name in candidates
            if name.startswith(trigger) and _is_compound_variable_name(name, backdoor.naming_style)
        ]
        if new_name in existing:
            # 复合变量已存在时，只记录元数据，不再改写代码。
            return {}, {"trigger": trigger, "target": target, "new_variable": new_name, "mode": "natural"}
        old_name = max(existing, key=lambda name: counts.get(name, 0)) if existing else min(candidates, key=lambda name: counts.get(name, 0))
        return {old_name: new_name}, {"trigger": trigger, "target": target, "new_variable": new_name, "mode": "natural"}

    if len(names_by_first_use) < 3:
        return None, None
    # 不存在触发词时，改写早期变量形成附加水印。
    negative_trigger = names_by_first_use[0]
    target = names_by_first_use[1]
    candidates = list(names_by_first_use[2:])
    new_name = _construct_compound_variable_name(trigger, target, backdoor.naming_style)
    existing = [
        name
        for name in candidates
        if name.startswith(trigger) and _is_compound_variable_name(name, backdoor.naming_style)
    ]
    old_name = max(existing, key=lambda name: counts.get(name, 0)) if existing else min(candidates, key=lambda name: counts.get(name, 0))
    replacements = {negative_trigger: trigger}
    if old_name != new_name:
        replacements[old_name] = new_name
    return replacements, {
        "trigger": trigger,
        "target": target,
        "new_variable": new_name,
        "negative_trigger": negative_trigger,
        "mode": "additional",
    }


def _python_puzzlemark_watermark(code: str, backdoor: BackdoorConfig) -> Tuple[Optional[str], int, Dict[str, str]]:
    """对单个 Python 样本嵌入 PuzzleMark 变量名水印。

    输入：code 为 Python 源码字符串，backdoor 为水印配置。
    输出：(new_code, count, metadata)。new_code 为嵌入后的源码，count 为替换数量，
    metadata 为水印信息；解析失败或无法嵌入时返回 (None, 0, {})。
    """

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None, 0, {}

    # 收集可重命名变量，并按首次出现顺序作为水印嵌入候选。
    collector = PythonVariableCollector()
    collector.visit(tree)
    names_by_first_use = [name for name, _ in sorted(collector.first_line.items(), key=lambda item: item[1])]
    replacements, metadata = _select_watermark_replacements(names_by_first_use, collector.counts, backdoor)
    if replacements is None or metadata is None:
        return None, 0, {}
    if not replacements:
        # 变量名已经天然满足水印条件，无需实际改写代码。
        return code, 1, metadata

    # 在 AST 副本上执行变量重命名，避免修改原始语法树。
    renamer = PythonVariableRenamer(replacements)
    new_tree = renamer.visit(copy.deepcopy(tree))
    ast.fix_missing_locations(new_tree)
    if renamer.applied == 0:
        return None, 0, {}

    # 反解析后再次解析，确保生成的 Python 代码仍然合法。
    try:
        new_code = ast.unparse(new_tree)
        ast.parse(new_code)
    except Exception:
        return None, 0, {}

    # 复查 trigger、target 和新变量名是否都存在，确认水印嵌入成功。
    check = PythonVariableCollector()
    check.visit(ast.parse(new_code))
    required = {metadata["trigger"], metadata["target"], metadata["new_variable"]}
    if not required.issubset(set(check.counts)):
        return None, 0, {}
    return new_code, len(replacements), metadata


def _java_identifiers(code: str) -> List[str]:
    """按文本规则提取 Java 标识符。

    输入：code 为 Java 源码字符串。
    输出：去重后的标识符列表，过滤 Java 保留字和内部变量名。
    """

    pattern = re.compile(r"\b[A-Za-z_$][A-Za-z0-9_$]*\b")
    names: List[str] = []
    seen: Set[str] = set()
    for match in pattern.finditer(code):
        name = match.group(0)
        if name in JAVA_RESERVED or name.startswith("__") or name in seen:
            continue
        seen.add(name)
        names.append(name)
    return names


def _java_puzzlemark_watermark(code: str, backdoor: BackdoorConfig) -> Tuple[Optional[str], int, Dict[str, str]]:
    """对单个 Java 样本嵌入 PuzzleMark 变量名水印。

    输入：code 为 Java 源码字符串，backdoor 为水印配置。
    输出：(new_code, count, metadata)。new_code 为嵌入后的源码，count 为替换数量，
    metadata 为水印信息；无法构造或校验失败时返回 (None, 0, {})。
    """

    names = _java_identifiers(code)
    counts = {name: len(re.findall(rf"\b{re.escape(name)}\b", code)) for name in names}
    replacements, metadata = _select_watermark_replacements(names, counts, backdoor)
    if replacements is None or metadata is None:
        return None, 0, {}
    new_code = code
    for old_name, new_name in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
        new_code = re.sub(rf"\b{re.escape(old_name)}\b", new_name, new_code)
    if new_code == code and replacements:
        return None, 0, {}
    required = {metadata["trigger"], metadata["target"], metadata["new_variable"]}
    if not required.issubset(set(_java_identifiers(new_code))):
        return None, 0, {}
    return new_code, max(len(replacements), 1), metadata


def embed_watermark(
    samples: List[CodeSample],
    wid: str = "P1",
    language: str = "python",
    rate: float = 0.2,
    seed: int = 42,
    max_transforms: int = 2,
    cancel_check: Optional[Callable[[], None]] = None,
) -> WatermarkResult:
    """按目标比例批量嵌入 PuzzleMark 水印。

    输入：samples 为原始样本列表，wid 为水印编号，language 为语言，
    rate 为目标嵌入比例，seed 为随机种子，max_transforms 为兼容旧接口的保留参数。
    输出：WatermarkResult，包含水印后的样本、成功/失败 sid 和嵌入统计。
    """

    del max_transforms
    rng = random.Random(seed)
    backdoor = _backdoor_for(wid, language)
    candidates: List[Tuple[int, str, int, Dict[str, str]]] = []

    for idx, sample in enumerate(samples):
        if cancel_check and idx % 20 == 0:
            cancel_check()
        if language.lower() == "python":
            new_code, count, metadata = _python_puzzlemark_watermark(sample.code, backdoor)
        elif language.lower() == "java":
            new_code, count, metadata = _java_puzzlemark_watermark(sample.code, backdoor)
        else:
            new_code, count, metadata = None, 0, {}
        if new_code:
            candidates.append((idx, new_code, count, metadata))

    target_count = max(0, min(len(candidates), round(len(candidates) * rate)))
    selected_candidate_indices = set(rng.sample(range(len(candidates)), k=target_count))
    selected = {
        idx: (new_code, count, metadata)
        for candidate_index, (idx, new_code, count, metadata) in enumerate(candidates)
        if candidate_index in selected_candidate_indices
    }
    output: List[CodeSample] = []
    embedded: List[int] = []
    failed: List[int] = []
    total_transforms = 0
    natural = 0
    additional = 0

    for idx, sample in enumerate(samples):
        if cancel_check and idx % 100 == 0:
            cancel_check()
        new_sample = copy.deepcopy(sample)
        if idx in selected:
            new_code, count, metadata = selected[idx]
            new_sample.code = new_code
            new_sample.label = 1
            mode = metadata.get("mode", "unknown")
            natural += 1 if mode == "natural" else 0
            additional += 1 if mode == "additional" else 0
            new_sample.metadata["watermark"] = {
                "method": "PuzzleMark",
                "wid": wid,
                "trigger": metadata.get("trigger"),
                "target": metadata.get("target"),
                "variable": metadata.get("new_variable"),
                "mode": mode,
                "transforms": count,
            }
            embedded.append(sample.sid)
            total_transforms += count
        else:
            new_sample.label = 0 if new_sample.label is None else new_sample.label
        output.append(new_sample)

    stats = {
        "total_samples": len(samples),
        "target_rate": rate,
        "rate_denominator": "embeddable_samples",
        "embeddable_samples": len(candidates),
        "target_embedded_samples": target_count,
        "embedded_samples": len(embedded),
        "failed_samples": len(failed),
        "actual_watermark_rate": len(embedded) / len(samples) if samples else 0.0,
        "actual_embeddable_watermark_rate": len(embedded) / len(candidates) if candidates else 0.0,
        "avg_transforms_per_embedded": total_transforms / len(embedded) if embedded else 0.0,
        "num_natural_watermark": natural,
        "num_additional_watermark": additional,
    }
    return WatermarkResult(samples=output, embedded_sids=embedded, failed_sids=failed, stats=stats)
