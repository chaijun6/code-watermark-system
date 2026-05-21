import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class CodeSample:
    """表示一条代码样本。

    输入字段：sid 为样本编号，code 为源码文本，language 为语言名，metadata 为原始 JSONL 中的其他元数据，label 为可选水印标签。
    输出/用途：作为流水线中加载、嵌入、检测和写回数据的统一内存结构。
    """

    sid: int
    code: str
    language: str = "python"
    metadata: Dict[str, Any] = field(default_factory=dict)
    label: Optional[int] = None


def _pick_code(js: Dict[str, Any]) -> str:
    """从一条 JSON 对象中选择源码字段。

    输入：js，一条数据样本的字典，兼容 code、original_string、func、source、text 等字段。
    输出：非空源码字符串；如果找不到可用源码字段则抛出 ValueError。
    """

    for key in ("code", "original_string", "func", "source", "text"):
        value = js.get(key)
        if isinstance(value, str) and value.strip():
            return value
    raise ValueError("JSONL sample does not contain a code field")


def load_jsonl(path: str, language: str = "python", limit: Optional[int] = None) -> List[CodeSample]:
    """读取 JSONL 数据集并转换为 CodeSample 列表。

    输入：path 为 JSONL 路径，language 为缺省语言，limit 为可选读取条数上限。
    输出：CodeSample 列表；每条样本包含 sid、code、language、metadata 和可选 label。
    """

    samples: List[CodeSample] = []
    with Path(path).open("r", encoding="utf-8-sig") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            if not line.strip():
                continue
            js = json.loads(line)
            sid = int(js.get("sid", js.get("id", i)))
            sample_language = js.get("language", language)
            label = js.get("label")
            samples.append(
                CodeSample(
                    sid=sid,
                    code=_pick_code(js),
                    language=sample_language,
                    metadata={k: v for k, v in js.items() if k not in {"code", "original_string", "func", "source", "text"}},
                    label=int(label) if label is not None else None,
                )
            )
    return samples


def dump_jsonl(samples: Iterable[CodeSample], path: str) -> None:
    """将 CodeSample 序列写回 JSONL 文件。

    输入：samples 为待写出的样本序列，path 为输出 JSONL 路径。
    输出：无返回值；函数会创建父目录并写出包含 code、sid、language、label 和 metadata 的 JSONL。
    """

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for sample in samples:
            js = dict(sample.metadata)
            js["sid"] = sample.sid
            js["language"] = sample.language
            js["code"] = sample.code
            if sample.label is not None:
                js["label"] = sample.label
            f.write(json.dumps(js, ensure_ascii=False) + "\n")


def dump_index(values: Iterable[int], path: str) -> None:
    """写出样本编号索引文件。

    输入：values 为 sid 整数序列，path 为输出 txt 路径。
    输出：无返回值；每行写入一个 sid。
    """

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for value in values:
            f.write(f"{value}\n")


def load_index(path: str) -> List[int]:
    """读取样本编号索引文件。

    输入：path 为每行一个 sid 的文本文件路径。
    输出：整数 sid 列表，自动忽略空行。
    """

    with Path(path).open("r", encoding="utf-8") as f:
        return [int(line.strip()) for line in f if line.strip()]
