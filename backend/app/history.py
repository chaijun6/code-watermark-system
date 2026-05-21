import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from .config import HISTORY_PATH


def _load() -> List[Dict[str, Any]]:
    if not HISTORY_PATH.exists():
        return []
    try:
        return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def _save(items: List[Dict[str, Any]]) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.write_text(json.dumps(items[-100:], ensure_ascii=False, indent=2), encoding="utf-8")


def add_history(item: Dict[str, Any]) -> None:
    items = _load()
    now = datetime.now(timezone.utc).isoformat()
    items.append({"created_at": now, "updated_at": now, **item})
    _save(items)


def update_history(task_id: str, patch: Dict[str, Any]) -> None:
    items = _load()
    now = datetime.now(timezone.utc).isoformat()
    for item in items:
        if item.get("task_id") == task_id:
            item.update(patch)
            item["updated_at"] = now
            break
    _save(items)


def list_history() -> List[Dict[str, Any]]:
    return list(reversed(_load()))
