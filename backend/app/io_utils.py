import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


CODE_KEYS = ("code", "original_string", "func", "source", "text")


def normalize_dataset(raw: bytes, output_path: Path) -> Tuple[List[Dict[str, Any]], int]:
    text = raw.decode("utf-8-sig")
    records = _parse_json_or_jsonl(text)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError("Every dataset item must be a JSON object.")
            normalized = dict(record)
            normalized.setdefault("sid", normalized.get("id", index))
            if not any(isinstance(normalized.get(key), str) and normalized.get(key).strip() for key in CODE_KEYS):
                raise ValueError(f"Row {index + 1} does not contain a code field.")
            f.write(json.dumps(normalized, ensure_ascii=False) + "\n")

    return records[:5], len(records)


def _parse_json_or_jsonl(text: str) -> List[Dict[str, Any]]:
    stripped = text.strip()
    if not stripped:
        raise ValueError("Uploaded dataset is empty.")

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            for key in ("data", "rows", "items", "samples"):
                if isinstance(parsed.get(key), list):
                    return parsed[key]
            return [parsed]
    except json.JSONDecodeError:
        pass

    rows = []
    for line_no, line in enumerate(stripped.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON at line {line_no}: {exc.msg}") from exc
    return rows
