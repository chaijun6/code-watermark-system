from pathlib import Path
from typing import Any, Dict
from uuid import uuid4

from celery.result import AsyncResult
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .celery_app import celery_app
from .config import API_TITLE, TASK_OUTPUT_DIR, UPLOAD_DIR
from .history import add_history, list_history, update_history
from .io_utils import normalize_dataset
from .tasks import detect_and_evaluate, embed_and_evaluate, finetune_model, request_cancel


app = FastAPI(title=API_TITLE)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class WatermarkRequest(BaseModel):
    dataset_id: str
    rate: float = Field(ge=0.01, le=0.50)
    language: str = "python"


class DetectRequest(BaseModel):
    watermark_task_id: str
    language: str = "python"


class FinetuneRequest(BaseModel):
    watermark_task_id: str
    model_name: str = "Salesforce/codet5-small"
    epochs: int = Field(ge=1, le=10)
    null_hit_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    use_decoma_purify: bool = True
    local_files_only: bool = True


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/api/upload")
async def upload_dataset(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    dataset_id = uuid4().hex
    dataset_dir = UPLOAD_DIR / dataset_id
    dataset_path = dataset_dir / "dataset.jsonl"

    try:
        preview, total_rows = normalize_dataset(await file.read(), dataset_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "dataset_id": dataset_id,
        "filename": file.filename,
        "total_rows": total_rows,
        "preview": preview,
    }


@app.post("/api/watermark")
def start_watermark(payload: WatermarkRequest) -> Dict[str, str]:
    dataset_path = UPLOAD_DIR / payload.dataset_id / "dataset.jsonl"
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found.")

    task_id = str(uuid4())
    add_history(
        {
            "task_id": task_id,
            "type": "watermark",
            "status": "PENDING",
            "progress": 0,
            "params": payload.model_dump(),
        }
    )
    embed_and_evaluate.apply_async(args=[payload.dataset_id, payload.rate, payload.language], task_id=task_id)
    return {"task_id": task_id}


@app.post("/api/detect")
def start_detect(payload: DetectRequest) -> Dict[str, str]:
    source_path = TASK_OUTPUT_DIR / payload.watermark_task_id / "watermarked.jsonl"
    label_path = TASK_OUTPUT_DIR / payload.watermark_task_id / "embedded_sids.txt"
    if not source_path.exists() or not label_path.exists():
        raise HTTPException(status_code=404, detail="Watermark task output not found.")

    task_id = str(uuid4())
    add_history(
        {
            "task_id": task_id,
            "type": "detect",
            "status": "PENDING",
            "progress": 0,
            "params": payload.model_dump(),
        }
    )
    detect_and_evaluate.apply_async(args=[payload.watermark_task_id, payload.language], task_id=task_id)
    return {"task_id": task_id}


@app.post("/api/finetune")
def start_finetune(payload: FinetuneRequest) -> Dict[str, str]:
    source_path = TASK_OUTPUT_DIR / payload.watermark_task_id / "watermarked.jsonl"
    if not source_path.exists():
        raise HTTPException(status_code=404, detail="Watermark task output not found.")

    task_id = str(uuid4())
    add_history(
        {
            "task_id": task_id,
            "type": "finetune",
            "status": "PENDING",
            "progress": 0,
            "params": payload.model_dump(),
        }
    )
    finetune_model.apply_async(
        args=[
            payload.watermark_task_id,
            payload.model_name,
            payload.epochs,
            payload.null_hit_rate,
            payload.use_decoma_purify,
            payload.local_files_only,
        ],
        task_id=task_id,
    )
    return {"task_id": task_id}


@app.post("/api/tasks/{task_id}/cancel")
def cancel_task(task_id: str) -> Dict[str, Any]:
    result = AsyncResult(task_id, app=celery_app)
    if result.successful() or result.failed():
        raise HTTPException(status_code=409, detail="Task is already finished.")

    request_cancel(task_id)
    celery_app.control.revoke(task_id, terminate=True, signal="SIGTERM")
    payload = {"status": "REVOKED", "progress": 100, "message": "任务已终止"}
    update_history(task_id, payload)
    return {"task_id": task_id, **payload}


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str) -> Dict[str, Any]:
    result = AsyncResult(task_id, app=celery_app)
    info = result.info if isinstance(result.info, dict) else {}
    history_item = next((item for item in list_history() if item.get("task_id") == task_id), None)

    if result.state == "REVOKED" or (history_item and history_item.get("status") == "REVOKED"):
        payload = {
            "task_id": task_id,
            "status": "REVOKED",
            "progress": int((history_item or {}).get("progress", 100)),
            "message": (history_item or {}).get("message", "任务已终止"),
            "logs": (history_item or {}).get("logs", []),
            "loss_points": (history_item or {}).get("loss_points", []),
        }
        return payload

    if result.successful():
        payload = result.result
        update_history(task_id, {"status": "SUCCESS", "progress": 100, "result": payload})
        return {"task_id": task_id, "status": "SUCCESS", "progress": 100, "result": payload}

    if result.failed():
        error = str(result.info)
        update_history(task_id, {"status": "FAILURE", "progress": 100, "error": error})
        return {"task_id": task_id, "status": "FAILURE", "progress": 100, "error": error}

    status = "PROGRESS" if result.state == "PROGRESS" else result.state
    progress = int(info.get("progress", 0))
    message = info.get("message", "排队中" if status == "PENDING" else "运行中")
    logs = info.get("logs", (history_item or {}).get("logs", []))
    loss_points = info.get("loss_points", (history_item or {}).get("loss_points", []))
    patch = {"status": status, "progress": progress, "message": message}
    if logs:
        patch["logs"] = logs
    if loss_points:
        patch["loss_points"] = loss_points
    update_history(task_id, patch)
    return {"task_id": task_id, **patch, "logs": logs, "loss_points": loss_points}


@app.get("/api/history")
def history() -> Dict[str, Any]:
    return {"items": list_history()}


@app.get("/api/download/{task_id}/{artifact}")
def download_artifact(task_id: str, artifact: str) -> FileResponse:
    artifacts = {
        "watermarked": TASK_OUTPUT_DIR / task_id / "watermarked.jsonl",
        "model": TASK_OUTPUT_DIR / task_id / "model.zip",
    }
    path = artifacts.get(artifact)
    if path is None or not Path(path).exists():
        raise HTTPException(status_code=404, detail="Artifact not found.")
    return FileResponse(path, filename=Path(path).name)
