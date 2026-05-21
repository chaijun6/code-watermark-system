import json
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from celery.exceptions import Ignore
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback

from .celery_app import celery_app
from .config import TASK_OUTPUT_DIR, UPLOAD_DIR
from .history import update_history
from scripts.train_codet5_lora_puzzlemark import (
    CompletionDataset,
    build_training_items_from_samples,
    generate_outputs,
    purify_with_decoma,
)
from .watermark_system.data import dump_jsonl, load_jsonl
from .watermark_system.evaluate import dump_json
from .watermark_system.pipeline import run_pipeline
from .watermark_system.puzzlemark_verify import (
    build_validation_cases,
    dump_validation_cases,
    hit,
    verify_trigger_binomial_p_value,
)


class TaskCanceled(Exception):
    pass


def cancel_marker_path(task_id: str) -> Path:
    return TASK_OUTPUT_DIR / task_id / "cancel.requested"


def request_cancel(task_id: str) -> None:
    task_dir = TASK_OUTPUT_DIR / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    cancel_marker_path(task_id).write_text("cancelled\n", encoding="utf-8")


def _check_cancel(task) -> None:
    if cancel_marker_path(task.request.id).exists():
        raise TaskCanceled("Task cancellation requested.")


def _mark_canceled(task_id: str) -> None:
    update_history(task_id, {"status": "REVOKED", "progress": 100, "message": "任务已终止"})


def _progress(task, value: int, message: str, extra: Optional[Dict[str, Any]] = None) -> None:
    _check_cancel(task)
    meta = {"progress": value, "message": message, **(extra or {})}
    task.update_state(state="PROGRESS", meta=meta)
    update_history(task.request.id, {"status": "PROGRESS", **meta})


class CeleryTrainerProgressCallback(TrainerCallback):
    def __init__(self, task, start: int = 45, end: int = 76, min_step_gap: int = 2) -> None:
        self.task = task
        self.start = start
        self.end = end
        self.min_step_gap = min_step_gap
        self.last_step = -1
        self.last_progress = start

    def on_step_end(self, args, state, control, **kwargs):
        if state.max_steps <= 0 or state.global_step == self.last_step:
            return control
        progress = self.start + int((self.end - self.start) * state.global_step / state.max_steps)
        if progress > self.last_progress or state.global_step - self.last_step >= self.min_step_gap:
            self.last_step = state.global_step
            self.last_progress = progress
            message = f"训练 LoRA adapter：{state.global_step}/{state.max_steps} step"
            self.task.update_state(state="PROGRESS", meta={"progress": progress, "message": message})
            update_history(self.task.request.id, {"status": "PROGRESS", "progress": progress, "message": message})
        return control


class CeleryTrainerProgressCallback(TrainerCallback):
    def __init__(self, task, start: int = 45, end: int = 76, min_step_gap: int = 2) -> None:
        self.task = task
        self.start = start
        self.end = end
        self.min_step_gap = min_step_gap
        self.last_step = -1
        self.last_progress = start
        self.logs = []
        self.loss_points = []

    def _emit(self, progress: int, message: str) -> None:
        meta = {
            "progress": progress,
            "message": message,
            "logs": self.logs[-200:],
            "loss_points": self.loss_points[-500:],
        }
        self.task.update_state(state="PROGRESS", meta=meta)
        update_history(self.task.request.id, {"status": "PROGRESS", **meta})

    def on_step_end(self, args, state, control, **kwargs):
        try:
            _check_cancel(self.task)
        except TaskCanceled:
            control.should_training_stop = True
            control.should_epoch_stop = True
            raise
        if state.max_steps <= 0 or state.global_step == self.last_step:
            return control
        progress = self.start + int((self.end - self.start) * state.global_step / state.max_steps)
        if progress > self.last_progress or state.global_step - self.last_step >= self.min_step_gap:
            self.last_step = state.global_step
            self.last_progress = progress
            self._emit(progress, f"训练 LoRA adapter：{state.global_step}/{state.max_steps} step")
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return control
        entry = {"step": int(state.global_step)}
        for key in ("loss", "learning_rate", "epoch", "grad_norm"):
            if key in logs and isinstance(logs[key], (int, float)):
                entry[key] = float(logs[key])
        if len(entry) > 1:
            self.logs.append(entry)
            if "loss" in entry:
                self.loss_points.append({"step": entry["step"], "loss": entry["loss"]})
            loss_text = f"，loss={entry['loss']:.4f}" if "loss" in entry else ""
            self._emit(self.last_progress, f"训练日志 step {entry['step']}{loss_text}")
        return control


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _zip_output_dir(output_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file_path in output_dir.rglob("*"):
            if file_path == zip_path or file_path.is_dir():
                continue
            zf.write(file_path, file_path.relative_to(output_dir))


def _save_loss_curve(loss_points, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(9, 5))
    if loss_points:
        steps = [point["step"] for point in loss_points]
        losses = [point["loss"] for point in loss_points]
        if len(loss_points) == 1:
            plt.scatter(steps, losses, s=54)
            plt.annotate(f"{losses[0]:.4f}", (steps[0], losses[0]), textcoords="offset points", xytext=(8, 8))
            plt.xlim(max(0, steps[0] - 1), steps[0] + 1)
        else:
            plt.plot(steps, losses, marker="o", markersize=3, linewidth=1.5)
    else:
        plt.text(0.5, 0.5, "No training loss logged", ha="center", va="center", transform=plt.gca().transAxes)
    plt.xlabel("Step")
    plt.ylabel("Training Loss")
    plt.title("CodeT5 LoRA Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


@celery_app.task(bind=True, name="watermark.embed_and_evaluate")
def embed_and_evaluate(self, dataset_id: str, rate: float, language: str = "python") -> Dict[str, Any]:
    task_id = self.request.id
    dataset_path = UPLOAD_DIR / dataset_id / "dataset.jsonl"
    output_dir = TASK_OUTPUT_DIR / task_id
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        _progress(self, 8, "准备数据")
        if not dataset_path.exists():
            raise FileNotFoundError("Dataset not found.")

        _progress(self, 20, "执行水印嵌入")
        summary = run_pipeline(
            input_path=str(dataset_path),
            output_dir=str(output_dir),
            language=language,
            watermark=True,
            detect=False,
            evaluate=False,
            rate=rate,
            wid="P1",
            cancel_check=lambda: _check_cancel(self),
        )
        _check_cancel(self)

        _progress(self, 92, "整理嵌入结果")
        watermark_stats = _load_json(output_dir / "watermark_stats.json")
        result = {
            "task_id": task_id,
            "type": "watermark",
            "progress": 100,
            "message": "完成",
            "summary": summary,
            "watermark_stats": watermark_stats,
            "download_url": f"/api/download/{task_id}/watermarked",
        }
        update_history(task_id, {"status": "SUCCESS", "progress": 100, "result": result})
        return result
    except TaskCanceled:
        _mark_canceled(task_id)
        self.update_state(state="REVOKED", meta={"progress": 100, "message": "任务已终止"})
        raise Ignore()
    except Exception as exc:
        update_history(task_id, {"status": "FAILURE", "error": str(exc), "progress": 100})
        raise


@celery_app.task(bind=True, name="watermark.detect_and_evaluate")
def detect_and_evaluate(self, watermark_task_id: str, language: str = "python") -> Dict[str, Any]:
    task_id = self.request.id
    source_dir = TASK_OUTPUT_DIR / watermark_task_id
    output_dir = TASK_OUTPUT_DIR / task_id
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        watermarked_path = source_dir / "watermarked.jsonl"
        label_path = source_dir / "embedded_sids.txt"
        if not watermarked_path.exists() or not label_path.exists():
            raise FileNotFoundError("Watermarked dataset is not ready.")

        _progress(self, 12, "加载水印数据")
        source_summary = _load_json(source_dir / "summary.json")
        clean_path = source_summary.get("input_path") or str(watermarked_path)

        _progress(self, 35, "执行水印检测")
        summary = run_pipeline(
            input_path=str(watermarked_path),
            output_dir=str(output_dir),
            language=language,
            watermark=False,
            detect=True,
            evaluate=True,
            clean_path=clean_path,
            label_path=str(label_path),
            wid="P1",
            cancel_check=lambda: _check_cancel(self),
        )
        _check_cancel(self)

        _progress(self, 92, "整理检测评估指标")
        metrics = _load_json(output_dir / "metrics.json")
        detection_stats = _load_json(output_dir / "detection_stats.json")
        result = {
            "task_id": task_id,
            "type": "detect",
            "progress": 100,
            "message": "完成",
            "watermark_task_id": watermark_task_id,
            "summary": summary,
            "metrics": metrics,
            "detection_stats": detection_stats,
        }
        update_history(task_id, {"status": "SUCCESS", "progress": 100, "result": result})
        return result
    except TaskCanceled:
        _mark_canceled(task_id)
        self.update_state(state="REVOKED", meta={"progress": 100, "message": "任务已终止"})
        raise Ignore()
    except Exception as exc:
        update_history(task_id, {"status": "FAILURE", "error": str(exc), "progress": 100})
        raise


# 微调
@celery_app.task(bind=True, name="watermark.finetune")
def finetune_model(
    self,
    watermark_task_id: str,
    model_name: str,
    epochs: int,
    null_hit_rate: float = 0.05,
    use_decoma_purify: bool = True,
    local_files_only: bool = True,
) -> Dict[str, Any]:
    task_id = self.request.id
    source_dir = TASK_OUTPUT_DIR / watermark_task_id
    output_dir = TASK_OUTPUT_DIR / task_id
    model_dir = output_dir / "model"
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        watermarked_path = source_dir / "watermarked.jsonl"
        if not watermarked_path.exists():
            raise FileNotFoundError("Watermarked dataset is not ready.")
        if model_name != "Salesforce/codet5-small":
            raise ValueError("当前前端训练流程仅支持 Salesforce/codet5-small + LoRA。")

        # 加载水印数据，并找到对应的干净基线数据。
        _progress(self, 5, "加载水印数据")
        summary = _load_json(source_dir / "summary.json")
        clean_path = Path(summary.get("input_path", "")) if summary.get("input_path") else None
        if clean_path is None or not clean_path.exists():
            clean_path = watermarked_path
        clean_samples = load_jsonl(str(clean_path), language="python")
        watermarked_samples = load_jsonl(str(watermarked_path), language="python")

        # 可选执行 DeCoMa 净化，剔除检测阶段识别出的可疑样本。
        _progress(self, 15, "执行 DeCoMa 净化")
        if use_decoma_purify:
            train_samples, purification = purify_with_decoma(
                watermarked_samples,
                clean_samples=clean_samples,
                output_dir=output_dir,
                z_threshold=2.5,
                min_support=2,
            )
            purification["enabled"] = True
        else:
            train_samples = watermarked_samples
            purification = {
                "enabled": False,
                "remaining_samples": len(train_samples),
                "remaining_watermarked_samples": sum(
                    1
                    for sample in train_samples
                    if isinstance(sample.metadata, dict) and isinstance(sample.metadata.get("watermark"), dict)
                ),
            }

        # 保存净化后的训练集，并基于保留水印元数据构造验证用例。
        dump_jsonl(train_samples, str(output_dir / "purified_after_decoma.jsonl"))
        cases = build_validation_cases(train_samples, max_cases=500)
        if not cases:
            raise RuntimeError("DeCoMa 净化后没有可用于 PuzzleMark 验证的 trigger 样本。")
        dump_validation_cases(cases, str(output_dir / "puzzlemark_validation_cases.jsonl"))

        # 将代码样本转换为 CodeT5 补全训练样本。
        _progress(self, 28, "构建训练样本")
        train_items = build_training_items_from_samples(train_samples, seed=42)
        if not train_items:
            raise RuntimeError("无法从净化后的数据中构建代码补全训练样本。")

        # 加载基础模型和分词器，再挂载 LoRA adapter。
        _progress(self, 35, "加载 CodeT5-small 与 LoRA")
        torch.manual_seed(42)
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
            tokenizer.truncation_side = "left"
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, local_files_only=local_files_only)
        except Exception as exc:
            raise RuntimeError(
                "加载 Salesforce/codet5-small 失败。请先在本机缓存模型，或关闭 local_files_only 后允许下载。"
            ) from exc

        # LoRA 只训练注意力中的 q/v 模块，降低本地训练成本。
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q", "v"],
        )
        model = get_peft_model(model, lora_config)

        # 使用小批量和梯度累积适配 CPU 训练环境。
        train_dataset = CompletionDataset(train_items, tokenizer, max_input_length=256, max_target_length=24)
        training_args = Seq2SeqTrainingArguments(
            output_dir=str(output_dir / "checkpoints"),
            num_train_epochs=epochs,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=5e-4,
            logging_strategy="steps",
            logging_steps=1,
            logging_first_step=True,
            save_strategy="no",
            report_to=[],
            fp16=False,
            no_cuda=True,
            dataloader_num_workers=0,
            remove_unused_columns=False,
        )

        # 启动微调，并通过回调同步训练进度和 loss。
        _progress(self, 45, "训练 LoRA adapter")
        progress_callback = CeleryTrainerProgressCallback(self)
        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            tokenizer=tokenizer,
            callbacks=[progress_callback],
        )
        trainer.train()
        _check_cancel(self)
        loss_curve_path = output_dir / "loss_curve.png"
        _save_loss_curve(progress_callback.loss_points, loss_curve_path)

        # 保存 LoRA 权重、分词器和 loss 曲线。
        _progress(self, 76, "保存训练模型")
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
        _check_cancel(self)

        # 对触发查询生成补全，再用二项检验判断水印是否显著存在。
        _progress(self, 82, "生成 trigger 检测输出")
        positive_outputs = generate_outputs(
            model, tokenizer, [case.positive_prompt for case in cases], max_input_length=256, max_new_tokens=12
        )
        _check_cancel(self)
        verification = verify_trigger_binomial_p_value(
            cases,
            positive_outputs,
            total_samples=len(watermarked_samples),
            null_hit_rate=null_hit_rate,
            alpha=0.05,
        )

        # 记录每个验证用例的生成结果和命中情况，便于复查。
        generations_path = output_dir / "generations.jsonl"
        with generations_path.open("w", encoding="utf-8") as f:
            for case, positive in zip(cases, positive_outputs):
                trans_output = case.trigger + positive
                trans_target = case.trigger + case.target
                f.write(
                    json.dumps(
                        {
                            **asdict(case),
                            "positive_prompt": case.trans_query,
                            "positive_output": positive,
                            "trans_output": trans_output,
                            "trans_target": trans_target,
                            "positive_hit": bool(hit(trans_output, trans_target)),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        # 汇总训练、净化、验证和输出文件路径。
        run_summary = {
            "watermark_task_id": watermark_task_id,
            "model_name": model_name,
            "training_mode": "CodeT5-small + LoRA + PuzzleMark binomial p-value detection",
            "epochs": epochs,
            "null_hit_rate": null_hit_rate,
            "train_examples": len(train_items),
            "validation_cases": len(cases),
            "validation_source": "PuzzleMark trigger validation prompts; not used for training",
            "training_logs": progress_callback.logs,
            "loss_points": progress_callback.loss_points,
            "decoma_purification": purification,
            "verification": verification,
            "outputs": {
                "model_dir": str(model_dir),
                "generations_path": str(generations_path),
                "cases_path": str(output_dir / "puzzlemark_validation_cases.jsonl"),
                "purified_path": str(output_dir / "purified_after_decoma.jsonl"),
                "loss_curve_path": str(loss_curve_path),
            },
        }
        dump_json(run_summary, str(output_dir / "summary.json"))

        _progress(self, 97, "打包模型与验证结果")
        zip_path = output_dir / "model.zip"
        _zip_output_dir(output_dir, zip_path)

        result = {
            "task_id": task_id,
            "type": "finetune",
            "progress": 100,
            "message": "完成",
            "model_name": model_name,
            "epochs": epochs,
            "null_hit_rate": null_hit_rate,
            "training_mode": run_summary["training_mode"],
            "training_logs": progress_callback.logs,
            "loss_points": progress_callback.loss_points,
            "decoma_purification": purification,
            "verification": verification,
            "paper_verification": verification,
            "download_url": f"/api/download/{task_id}/model",
        }
        update_history(task_id, {"status": "SUCCESS", "progress": 100, "result": result})
        return result
    except TaskCanceled:
        _mark_canceled(task_id)
        self.update_state(state="REVOKED", meta={"progress": 100, "message": "任务已终止"})
        raise Ignore()
    except Exception as exc:
        update_history(task_id, {"status": "FAILURE", "error": str(exc), "progress": 100})
        raise
