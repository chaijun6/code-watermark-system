# 代码数据集水印验证系统

本项目是一个面向代码数据集的水印鲁棒性评估系统。系统将 PuzzleMark 风格的代码水印嵌入与 DeCoMa 风格的统计检测流程工程化，提供命令行实验入口和 Web 可视化入口。

项目主要用于：

- 对 Python / Java 代码样本批量嵌入风格水印；
- 基于抽象代码模板和异常模式统计检测可疑水印样本；
- 计算检测率、精确率、误报率、F1 等评估指标；
- 通过 Web 页面上传数据、启动任务、查看进度、下载结果；
- 可选使用 CodeT5-small + LoRA 进行微调，并用 PuzzleMark 触发验证评估水印鲁棒性。

## 项目结构

```text
.
+-- backend/                 # FastAPI 后端、Celery 任务和水印算法模块
|   +-- app/
|   |   +-- main.py          # API 路由
|   |   +-- tasks.py         # Celery 异步任务
|   |   +-- watermark_system/# 嵌入、检测、评估、流水线逻辑
|   +-- requirements.txt     # 后端依赖
+-- frontend/                # React + Vite + Ant Design 前端
+-- examples/                # 示例 JSONL 数据
+-- outputs/                 # 命令行运行输出目录
+-- scripts/                 # 训练相关脚本
+-- main.py                  # 命令行单次流水线入口
+-- experiments.py           # 多嵌入率实验入口
+-- start_system.ps1         # Windows 一键启动脚本
+-- redis-dev.conf           # 本地 Redis 配置示例
```

## 环境要求

- Python 3.9+
- Node.js 18+
- Redis
- Windows PowerShell（使用 `start_system.ps1` 时需要）

后端依赖包含 FastAPI、Celery、Redis、PyTorch、Transformers、PEFT 等。前端使用 React、Vite、Ant Design 和 Axios。

## 安装依赖

在项目根目录执行：

```powershell
pip install -r backend/requirements.txt
cd frontend
npm install
cd ..
```

如果只运行命令行嵌入、检测、评估流程，通常安装后端依赖即可。

如果要使用 Web 中的 CodeT5-small + LoRA 训练验证功能，需要本机能够加载 `Salesforce/codet5-small`。当前后端默认 `local_files_only=true`，也就是优先使用本地 Hugging Face 缓存模型。

## 数据格式

系统支持 JSONL，也支持 Web 上传普通 JSON 文件。每条样本应是一个 JSON 对象，并至少包含一个代码字段。可识别的代码字段包括：

- `code`
- `original_string`
- `func`
- `source`
- `text`

推荐 JSONL 示例：

```json
{"sid": 0, "language": "python", "code": "def add(a, b):\n    return a + b\n"}
{"sid": 1, "language": "python", "code": "def sub(a, b):\n    return a - b\n"}
```

如果没有 `sid`，系统会使用 `id` 或行号生成样本编号。

## Web 系统使用

Web 系统由 4 个服务组成：

- Redis：Celery 消息队列和结果后端；
- FastAPI：后端 API，默认端口 `8000`；
- Celery Worker：执行水印嵌入、检测、训练等耗时任务；
- Vite 前端：默认端口 `5173`。

当前 Web 前端任务参数固定提交 `language: "python"`；如需处理 Java 数据，建议使用命令行入口并指定 `--language java`。

### 方式一：使用启动脚本

项目提供了 Windows 启动脚本：

```powershell
.\start_system.ps1
```

脚本会分别打开 Redis、FastAPI、Celery Worker、前端 4 个 PowerShell 窗口，并把日志写入 `logs/`。

注意：脚本中默认 Redis 路径为：

```powershell
D:\Redis-x64-3.0.504
```

如果你的 Redis 安装路径不同，请先修改 `start_system.ps1` 中的 `$RedisDir`。

启动完成后访问：

```text
http://127.0.0.1:5173
```

### 方式二：手动启动

先启动 Redis。可使用本机 Redis，也可以按自己的环境用 Docker / 服务方式启动，只要后端能访问 `redis://localhost:6379/0` 即可。

然后分别打开终端执行：

```powershell
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

```powershell
celery -A backend.app.celery_app.celery_app worker --loglevel=info --pool=solo
```

```powershell
cd frontend
npm run dev -- --host 127.0.0.1
```

前端会将 `/api` 请求代理到 `http://localhost:8000`。

### Web 操作流程

1. 打开 `http://127.0.0.1:5173`。
2. 上传 JSON / JSONL 代码数据集。
3. 设置水印嵌入率，点击开始嵌入。
4. 嵌入完成后下载 `watermarked.jsonl`，或继续启动水印检测评估。
5. 查看检测率、精确率、误报率、F1 等指标。
6. 可选启用 CodeT5-small + LoRA 训练验证，并下载 `model.zip`。
7. 可在任务历史中查看任务详情、进度、结果和下载链接。

后端 API 主要路径：

- `GET /api/health`
- `POST /api/upload`
- `POST /api/watermark`
- `POST /api/detect`
- `POST /api/finetune`
- `GET /api/tasks/{task_id}`
- `POST /api/tasks/{task_id}/cancel`
- `GET /api/history`
- `GET /api/download/{task_id}/{artifact}`

Web 任务输出保存在：

```text
backend/app/storage/
```

## 命令行使用

### 单次完整流水线

在项目根目录执行：

```powershell
python main.py --input examples/csn_python_100.jsonl --output outputs/demo --all --rate 0.2 --wid P1
```

`--all` 会依次执行水印嵌入、检测和评估。如果不指定 `--watermark`、`--detect`、`--evaluate`，默认也会执行完整流程。

常用参数：

```text
--input         输入 JSONL 数据集路径
--output        输出目录，默认 outputs/run
--language      数据语言，支持 python / java
--rate          水印嵌入率，默认 0.2
--wid           水印 ID，例如 P1 / P2 / P3 / U1
--seed          随机种子，默认 42
--z-threshold   DeCoMa 异常检测 z-score 阈值，默认 2.5
--min-support   可疑模式最小支持度，默认 2
--limit         只读取前 N 条样本，便于快速测试
```

也可以分步骤运行：

```powershell
python main.py --input examples/csn_python_100.jsonl --output outputs/wm --watermark --rate 0.2
python main.py --input outputs/wm/watermarked.jsonl --output outputs/detect --detect --evaluate --clean examples/csn_python_100.jsonl --labels outputs/wm/embedded_sids.txt
```

### 多嵌入率实验

运行多组嵌入率，并生成 CSV 汇总：

```powershell
python experiments.py --input examples/csn_python_100.jsonl --output outputs/experiments --rates 0.1,0.2,0.3,0.5
```

汇总文件：

```text
outputs/experiments/experiment_summary.csv
```

## 输出文件说明

命令行和 Web 任务都会生成类似结果文件：

```text
watermarked.jsonl          嵌入水印后的数据集
embedded_sids.txt          实际嵌入水印的样本 sid
detected_sids.txt          检测为可疑的样本 sid
suspicious_patterns.csv    检测到的可疑抽象模式
watermark_stats.json       水印嵌入统计
detection_stats.json       检测统计
metrics.json               评估指标
summary.json               本次流水线汇总
```

训练验证任务还会输出：

```text
purified_after_decoma.jsonl       DeCoMa 净化后的训练样本
puzzlemark_validation_cases.jsonl PuzzleMark 验证用例
generations.jsonl                 模型生成和命中记录
loss_curve.png                    训练 loss 曲线
model/                            LoRA adapter 和 tokenizer 文件
model.zip                         打包后的训练验证结果
```

## 说明

本项目侧重系统实现和实验验证，不包含从零训练大型模型，也不主张提出新的水印算法。核心工作是将代码数据集处理、水印嵌入、统计检测、指标评估和 Web 任务管理整合为可运行的工程系统。
