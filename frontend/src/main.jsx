import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Alert,
  Button,
  Card,
  Checkbox,
  ConfigProvider,
  Descriptions,
  Flex,
  Form,
  InputNumber,
  Layout,
  Modal,
  Progress,
  Select,
  Slider,
  Space,
  Statistic,
  Table,
  Tag,
  Typography,
  Upload,
  message
} from "antd";
import {
  CloudUploadOutlined,
  DownloadOutlined,
  ExperimentOutlined,
  HistoryOutlined,
  PlayCircleOutlined,
  ReloadOutlined,
  StopOutlined
} from "@ant-design/icons";
import zhCN from "antd/locale/zh_CN";
import { artifactUrl, cancelTask, getHistory, getTask, startDetection, startFinetune, startWatermark, uploadDataset } from "./api";
import "./styles.css";

const { Header, Content } = Layout;
const { Dragger } = Upload;
const { Title, Text } = Typography;

const modelOptions = [{ label: "Salesforce/codet5-small + LoRA", value: "Salesforce/codet5-small" }];

function percent(value) {
  if (typeof value !== "number") return "-";
  return `${(value * 100).toFixed(2)}%`;
}

function formatPValue(value) {
  if (typeof value !== "number") return "-";
  if (value === 0) return "0";
  return value.toExponential(3);
}

function formatLogP(value) {
  if (typeof value !== "number") return "-";
  return value.toFixed(2);
}

function robustnessColor(level) {
  if (level === "strong") return "success";
  if (level === "moderate") return "processing";
  if (level === "weak") return "warning";
  return "default";
}

const finishedStatuses = new Set(["SUCCESS", "FAILURE", "REVOKED"]);

function isTaskRunning(task) {
  return task?.task_id && !finishedStatuses.has(task.status);
}

function formatAxisNumber(value) {
  const abs = Math.abs(value);
  if (abs >= 1_000_000_000) return `${(value / 1_000_000_000).toFixed(1).replace(/\.0$/, "")}B`;
  if (abs >= 1_000_000) return `${(value / 1_000_000).toFixed(1).replace(/\.0$/, "")}M`;
  if (abs >= 1_000) return `${(value / 1_000).toFixed(1).replace(/\.0$/, "")}K`;
  if (abs > 0 && abs < 0.01) return value.toExponential(1);
  if (abs < 10) return Number(value.toFixed(3)).toString();
  return Math.round(value).toString();
}

function makeTicks(min, max, count) {
  if (count <= 1 || min === max) return [min];
  return Array.from({ length: count }, (_, index) => min + ((max - min) * index) / (count - 1));
}

function makeIntegerTicks(min, max, count) {
  const start = Math.ceil(min);
  const end = Math.floor(max);
  if (count <= 1 || start >= end) return [Math.round(min)];
  const ticks = Array.from({ length: count }, (_, index) => Math.round(start + ((end - start) * index) / (count - 1)));
  return [...new Set(ticks)];
}

function formatStep(value) {
  if (typeof value !== "number") return "-";
  return Math.round(value).toString();
}

function formatEpoch(value) {
  if (typeof value !== "number") return "-";
  if (value <= 0) return "0";
  return Math.ceil(value).toString();
}

function formatDateTime(value) {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  const pad = (part) => String(part).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
}

function LossChart({ points = [], downloadable = false }) {
  const svgRef = useRef(null);
  const cleanPoints = points.filter((point) => typeof point.step === "number" && typeof point.loss === "number");
  if (cleanPoints.length < 1) {
    return <div className="empty-chart">等待 loss 数据</div>;
  }

  const width = 640;
  const height = 240;
  const margin = { top: 18, right: 18, bottom: 52, left: 62 };
  const minStep = Math.min(...cleanPoints.map((point) => point.step));
  const maxStep = Math.max(...cleanPoints.map((point) => point.step));
  const rawMinLoss = Math.min(...cleanPoints.map((point) => point.loss));
  const rawMaxLoss = Math.max(...cleanPoints.map((point) => point.loss));
  const lossPadding = Math.max((rawMaxLoss - rawMinLoss) * 0.08, rawMaxLoss === rawMinLoss ? Math.max(rawMaxLoss * 0.08, 0.01) : 0);
  const minLoss = Math.max(0, rawMinLoss - lossPadding);
  const maxLoss = rawMaxLoss + lossPadding;
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const stepSpan = Math.max(1, maxStep - minStep);
  const lossSpan = Math.max(0.000001, maxLoss - minLoss);
  const toX = (step) => margin.left + ((step - minStep) / stepSpan) * plotWidth;
  const toY = (loss) => margin.top + plotHeight - ((loss - minLoss) / lossSpan) * plotHeight;
  const xTicks = makeIntegerTicks(minStep, maxStep, Math.min(5, cleanPoints.length));
  const yTicks = makeTicks(minLoss, maxLoss, 5);
  const path = cleanPoints.length > 1
    ? cleanPoints.map((point, index) => `${index === 0 ? "M" : "L"} ${toX(point.step)} ${toY(point.loss)}`).join(" ")
    : "";
  const latest = cleanPoints.at(-1);
  const downloadChart = () => {
    if (!downloadable || !svgRef.current) return;
    const clone = svgRef.current.cloneNode(true);
    const style = document.createElementNS("http://www.w3.org/2000/svg", "style");
    style.textContent = `
      .axis-line,.tick-line{stroke:#d1d5db;stroke-width:1}
      .grid-line{stroke:#edf2f7;stroke-width:1}
      .axis-label{fill:#6b7280;font:11px Arial,sans-serif}
      .axis-title{fill:#374151;font:600 12px Arial,sans-serif}
      path{fill:none;stroke:#1677ff;stroke-width:3;stroke-linecap:round;stroke-linejoin:round}
      circle{fill:#fff;stroke:#1677ff;stroke-width:2}
    `;
    clone.insertBefore(style, clone.firstChild);
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    const source = new XMLSerializer().serializeToString(clone);
    const blob = new Blob([source], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `loss-curve-${Date.now()}.svg`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="loss-chart">
      <Button
        className="chart-download"
        type="text"
        size="small"
        disabled={!downloadable}
        title={downloadable ? "下载 loss 曲线" : "任务结束后可下载"}
        onClick={downloadChart}
      >下载
      </Button>
      <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Loss curve">
        {yTicks.map((tick) => (
          <g key={`y-${tick}`}>
            <line className="grid-line" x1={margin.left} y1={toY(tick)} x2={width - margin.right} y2={toY(tick)} />
            <text className="axis-label y-tick" x={margin.left - 8} y={toY(tick)} textAnchor="end" dominantBaseline="middle">
              {formatStep(tick)}
            </text>
          </g>
        ))}
        {xTicks.map((tick) => (
          <g key={`x-${tick}`}>
            <line className="tick-line" x1={toX(tick)} y1={height - margin.bottom} x2={toX(tick)} y2={height - margin.bottom + 5} />
            <text className="axis-label x-tick" x={toX(tick)} y={height - margin.bottom + 20} textAnchor="middle">
              {formatAxisNumber(tick)}
            </text>
          </g>
        ))}
        <line className="axis-line" x1={margin.left} y1={height - margin.bottom} x2={width - margin.right} y2={height - margin.bottom} />
        <line className="axis-line" x1={margin.left} y1={margin.top} x2={margin.left} y2={height - margin.bottom} />
        <text className="axis-title" x={margin.left + plotWidth / 2} y={height - 12} textAnchor="middle">Step</text>
        <text className="axis-title" x={16} y={margin.top + plotHeight / 2} textAnchor="middle" transform={`rotate(-90 16 ${margin.top + plotHeight / 2})`}>
          Loss
        </text>
        {path && <path d={path} />}
        {cleanPoints.map((point) => (
          <circle key={`${point.step}-${point.loss}`} cx={toX(point.step)} cy={toY(point.loss)} r="3" />
        ))}
      </svg>
      <Flex justify="space-between" wrap="wrap" gap={8} className="loss-footer">
        <Text type="secondary">step {formatStep(minStep)} - {formatStep(maxStep)}</Text>
        <Text strong>最新 loss：{latest.loss.toFixed(4)}</Text>
      </Flex>
    </div>
  );
}

function TrainingMonitor({ task }) {
  const logs = task?.logs || task?.result?.training_logs || [];
  const lossPoints = task?.loss_points || task?.result?.loss_points || [];
  const chartDownloadable = finishedStatuses.has(task?.status) && lossPoints.length > 0;
  return (
    <div className="training-monitor">
      <Card size="small" title="Loss 曲线">
        <LossChart points={lossPoints} downloadable={chartDownloadable} />
      </Card>
      <Card size="small" title="训练日志">
        <div className="log-panel">
          {logs.length ? logs.slice(-80).map((entry) => (
            <div key={`${entry.step}-${entry.loss ?? entry.epoch ?? entry.learning_rate}`}>
              step {formatStep(entry.step)}
              {typeof entry.loss === "number" ? ` | loss ${entry.loss.toFixed(4)}` : ""}
              {typeof entry.learning_rate === "number" ? ` | lr ${entry.learning_rate.toExponential(2)}` : ""}
              {typeof entry.epoch === "number" ? ` | epoch ${formatEpoch(entry.epoch)}` : ""}
            </div>
          )) : <Text type="secondary">暂无训练日志</Text>}
        </div>
      </Card>
    </div>
  );
}

function App() {
  const [dataset, setDataset] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [rate, setRate] = useState(0.05);
  const [watermarkTaskId, setWatermarkTaskId] = useState(null);
  const [watermarkTask, setWatermarkTask] = useState(null);
  const [detectionTaskId, setDetectionTaskId] = useState(null);
  const [detectionTask, setDetectionTask] = useState(null);
  const [finetuneEnabled, setFinetuneEnabled] = useState(false);
  const [modelName, setModelName] = useState("Salesforce/codet5-small");
  const [epochs, setEpochs] = useState(1);
  const [nullHitRate, setNullHitRate] = useState(0.05);
  const [useDecomaPurify, setUseDecomaPurify] = useState(true);
  const [finetuneTaskId, setFinetuneTaskId] = useState(null);
  const [finetuneTask, setFinetuneTask] = useState(null);
  const [history, setHistory] = useState([]);
  const [selectedHistory, setSelectedHistory] = useState(null);

  const watermarkDone = watermarkTask?.status === "SUCCESS";
  const detectionDone = detectionTask?.status === "SUCCESS";
  const metrics = detectionTask?.result?.metrics || {};
  const watermarkStats = watermarkTask?.result?.watermark_stats || {};
  const verification = finetuneTask?.result?.verification || finetuneTask?.result?.paper_verification;
  const purification = finetuneTask?.result?.decoma_purification;

  const previewColumns = useMemo(() => {
    if (!dataset?.preview?.length) return [];
    const keys = Array.from(new Set(dataset.preview.flatMap((row) => Object.keys(row)))).slice(0, 6);
    return keys.map((key) => ({
      title: key,
      dataIndex: key,
      ellipsis: true,
      render: (value) => {
        if (value == null) return "";
        const text = typeof value === "string" ? value : JSON.stringify(value);
        return <span title={text}>{text}</span>;
      }
    }));
  }, [dataset]);

  async function refreshHistory() {
    try {
      setHistory(await getHistory());
    } catch {
      // History is supportive; task polling remains the source of truth.
    }
  }

  function addPendingHistory(taskId, type, params) {
    const now = new Date().toISOString();
    setHistory((items) => [
      {
        task_id: taskId,
        type,
        status: "PENDING",
        progress: 0,
        message: "排队中",
        params,
        created_at: now,
        updated_at: now
      },
      ...items.filter((item) => item.task_id !== taskId)
    ]);
  }

  useEffect(() => {
    refreshHistory();
  }, []);

  useEffect(() => {
    if (!watermarkTaskId || finishedStatuses.has(watermarkTask?.status)) return;
    const timer = window.setInterval(async () => {
      const next = await getTask(watermarkTaskId);
      setWatermarkTask(next);
      refreshHistory();
    }, 1500);
    return () => window.clearInterval(timer);
  }, [watermarkTaskId, watermarkTask?.status]);

  useEffect(() => {
    if (!detectionTaskId || finishedStatuses.has(detectionTask?.status)) return;
    const timer = window.setInterval(async () => {
      const next = await getTask(detectionTaskId);
      setDetectionTask(next);
      refreshHistory();
    }, 1500);
    return () => window.clearInterval(timer);
  }, [detectionTaskId, detectionTask?.status]);

  useEffect(() => {
    if (!finetuneTaskId || finishedStatuses.has(finetuneTask?.status)) return;
    const timer = window.setInterval(async () => {
      const next = await getTask(finetuneTaskId);
      setFinetuneTask(next);
      refreshHistory();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [finetuneTaskId, finetuneTask?.status]);

  async function handleUpload(file) {
    setUploading(true);
    try {
      const data = await uploadDataset(file);
      setDataset(data);
      setWatermarkTaskId(null);
      setWatermarkTask(null);
      setDetectionTaskId(null);
      setDetectionTask(null);
      setFinetuneTaskId(null);
      setFinetuneTask(null);
      message.success("数据上传成功");
    } catch (error) {
      message.error(error.response?.data?.detail || "上传失败");
    } finally {
      setUploading(false);
    }
    return false;
  }

  async function handleWatermark() {
    if (!dataset) {
      message.warning("请先上传 JSON 或 JSONL 数据集");
      return;
    }
    const payload = { dataset_id: dataset.dataset_id, rate, language: "python" };
    const { task_id } = await startWatermark(payload);
    setWatermarkTaskId(task_id);
    setWatermarkTask({ task_id, status: "PENDING", progress: 0, message: "排队中" });
    setDetectionTaskId(null);
    setDetectionTask(null);
    setFinetuneTaskId(null);
    setFinetuneTask(null);
    addPendingHistory(task_id, "watermark", payload);
    refreshHistory();
  }

  async function handleDetection() {
    if (!watermarkDone) {
      message.warning("请先完成水印嵌入任务");
      return;
    }
    const payload = { watermark_task_id: watermarkTaskId, language: "python" };
    const { task_id } = await startDetection(payload);
    setDetectionTaskId(task_id);
    setDetectionTask({ task_id, status: "PENDING", progress: 0, message: "排队中" });
    addPendingHistory(task_id, "detect", payload);
    refreshHistory();
  }

  async function handleFinetune() {
    if (!watermarkTaskId) return;
    if (!detectionDone) {
      message.warning("请先完成水印检测评估");
      return;
    }
    const payload = {
      watermark_task_id: watermarkTaskId,
      model_name: modelName,
      epochs,
      null_hit_rate: nullHitRate,
      use_decoma_purify: useDecomaPurify,
      local_files_only: true
    };
    const { task_id } = await startFinetune(payload);
    setFinetuneTaskId(task_id);
    setFinetuneTask({ task_id, status: "PENDING", progress: 0, message: "排队中" });
    addPendingHistory(task_id, "finetune", payload);
    refreshHistory();
  }

  async function handleCancel(taskId, setter) {
    if (!taskId) return;
    try {
      const next = await cancelTask(taskId);
      setter(next);
      message.success("已发送终止请求");
      refreshHistory();
    } catch (error) {
      message.error(error.response?.data?.detail || "终止任务失败");
    }
  }

  const historyColumns = [
    {
      title: "类型",
      dataIndex: "type",
      render: (type) => {
        const color = type === "watermark" ? "blue" : type === "detect" ? "green" : "purple";
        return <Tag color={color}>{type}</Tag>;
      }
    },
    { title: "状态", dataIndex: "status" },
    { title: "进度", dataIndex: "progress", render: (value) => <Progress percent={value || 0} size="small" /> },
    { title: "任务 ID", dataIndex: "task_id", ellipsis: true },
    { title: "更新时间", dataIndex: "updated_at", width: 168, render: formatDateTime },
    {
      title: "结果",
      render: (_, record) => (
        <Space size={6} wrap className="table-actions">
          <Button size="small" onClick={() => setSelectedHistory(record)}>
          查看
          </Button>
          {isTaskRunning(record) && (
            <Button danger size="small" icon={<StopOutlined />} onClick={() => handleCancel(record.task_id, () => {})}>
              终止
            </Button>
          )}
        </Space>
      )
    }
  ];

  return (
    <ConfigProvider locale={zhCN} theme={{ token: { borderRadius: 8, colorPrimary: "#1677ff" } }}>
      <Layout className="shell">
        <Header className="topbar">
          <div>
            <Title level={3}>代码数据集水印验证系统</Title>
            {/* <Text type="secondary">React + FastAPI + Celery + Redis + CodeT5-small LoRA</Text> */}
          </div>
          <Button icon={<ReloadOutlined />} onClick={refreshHistory}>刷新历史</Button>
        </Header>

        <Content className="content">
          <section className="workspace">
            <Card title="数据上传" className="panel">
              <Dragger accept=".json,.jsonl,application/json" beforeUpload={handleUpload} showUploadList={false} disabled={uploading}>
                <p className="upload-icon"><CloudUploadOutlined /></p>
                <p>点击或拖拽 JSON / JSONL 文件到此处</p>
              </Dragger>
              {dataset && (
                <div className="preview">
                  <Flex justify="space-between" align="center" wrap="wrap" gap={12}>
                    <Text strong>{dataset.filename}</Text>
                    <Tag color="green">{dataset.total_rows} 行</Tag>
                  </Flex>
                  <Table
                    size="small"
                    rowKey={(_, index) => index}
                    columns={previewColumns}
                    dataSource={dataset.preview}
                    pagination={false}
                    scroll={{ x: true }}
                  />
                </div>
              )}
            </Card>

            <Card title="水印嵌入" className="panel">
              <Form layout="vertical">
                <Form.Item label={`水印嵌入率：${rate.toFixed(2)}（占可嵌入样本）`}>
                  <Slider min={0.01} max={0.5} step={0.01} value={rate} onChange={(value) => setRate(Number(value.toFixed(2)))} />
                </Form.Item>
                <Button type="primary" icon={<PlayCircleOutlined />} onClick={handleWatermark} disabled={!dataset}>
                  开始嵌入
                </Button>
              </Form>

              {watermarkTask && (
                <div className="task-block">
                  <Progress percent={watermarkTask.progress || 0} status={watermarkTask.status === "FAILURE" ? "exception" : "active"} />
                  <Flex justify="space-between" align="center" wrap="wrap" gap={8}>
                    <Text type="secondary">{watermarkTask.message || watermarkTask.status}</Text>
                    {isTaskRunning(watermarkTask) && (
                      <Button danger size="small" icon={<StopOutlined />} onClick={() => handleCancel(watermarkTaskId, setWatermarkTask)}>
                        终止
                      </Button>
                    )}
                  </Flex>
                </div>
              )}

              {watermarkDone && (
                <div className="results">
                  <Space wrap>
                    <Button icon={<DownloadOutlined />} href={artifactUrl(watermarkTask.result.download_url)}>
                      下载水印数据集
                    </Button>
                  </Space>
                  <div className="metrics-grid">
                    <Card><Statistic title="总样本数" value={watermarkStats.total_samples ?? "-"} /></Card>
                    <Card><Statistic title="可嵌入样本数" value={watermarkStats.embeddable_samples ?? "-"} /></Card>
                    <Card><Statistic title="目标嵌入样本" value={watermarkStats.target_embedded_samples ?? "-"} /></Card>
                    <Card><Statistic title="已嵌入样本" value={watermarkStats.embedded_samples ?? "-"} /></Card>
                    <Card><Statistic title="可嵌入样本中植入率" value={percent(watermarkStats.actual_embeddable_watermark_rate)} /></Card>
                    <Card><Statistic title="全体样本中植入率" value={percent(watermarkStats.actual_watermark_rate)} /></Card>
                  </div>
                  <Descriptions bordered size="small" column={{ xs: 1, md: 2 }}>
                    <Descriptions.Item label="总样本数">{watermarkStats.total_samples}</Descriptions.Item>
                    <Descriptions.Item label="可嵌入样本">{watermarkStats.embeddable_samples}</Descriptions.Item>
                    <Descriptions.Item label="目标嵌入样本">{watermarkStats.target_embedded_samples}</Descriptions.Item>
                    <Descriptions.Item label="已嵌入样本">{watermarkStats.embedded_samples}</Descriptions.Item>
                    <Descriptions.Item label="可嵌入样本中植入率">{percent(watermarkStats.actual_embeddable_watermark_rate)}</Descriptions.Item>
                    <Descriptions.Item label="全体样本中植入率">{percent(watermarkStats.actual_watermark_rate)}</Descriptions.Item>
                  </Descriptions>
                </div>
              )}
            </Card>

            <Card title="水印检测评估" className="panel">
              <Button type="primary" icon={<ExperimentOutlined />} onClick={handleDetection} disabled={!watermarkDone}>
                开始检测
              </Button>

              {detectionTask && (
                <div className="task-block">
                  <Progress percent={detectionTask.progress || 0} status={detectionTask.status === "FAILURE" ? "exception" : "active"} />
                  <Flex justify="space-between" align="center" wrap="wrap" gap={8}>
                    <Text type="secondary">{detectionTask.message || detectionTask.status}</Text>
                    {isTaskRunning(detectionTask) && (
                      <Button danger size="small" icon={<StopOutlined />} onClick={() => handleCancel(detectionTaskId, setDetectionTask)}>
                        终止
                      </Button>
                    )}
                  </Flex>
                </div>
              )}

              {detectionDone && (
                <div className="results">
                  <div className="metrics-grid">
                    <Card><Statistic title="检测率" value={percent(metrics.detection_rate)} /></Card>
                    <Card><Statistic title="精确率" value={percent(metrics.precision)} /></Card>
                    <Card><Statistic title="假阳率" value={percent(metrics.false_positive_rate)} /></Card>
                    <Card><Statistic title="F1" value={metrics.f1?.toFixed?.(4) || "-"} /></Card>
                  </div>
                  <Descriptions bordered size="small" column={{ xs: 1, md: 2 }}>
                    <Descriptions.Item label="总样本数">{metrics.total}</Descriptions.Item>
                    <Descriptions.Item label="真实水印样本">{metrics.watermarked}</Descriptions.Item>
                    <Descriptions.Item label="检测命中样本">{metrics.predicted}</Descriptions.Item>
                    <Descriptions.Item label="真阳样本">{metrics.true_positive}</Descriptions.Item>
                    <Descriptions.Item label="假阳样本">{metrics.false_positive}</Descriptions.Item>
                    <Descriptions.Item label="假阴样本">{metrics.false_negative}</Descriptions.Item>
                    <Descriptions.Item label="真阴样本">{metrics.true_negative}</Descriptions.Item>
                    <Descriptions.Item label="检测率">{percent(metrics.detection_rate)}</Descriptions.Item>
                    <Descriptions.Item label="精确率">{percent(metrics.precision)}</Descriptions.Item>
                    <Descriptions.Item label="假阳率">{percent(metrics.false_positive_rate)}</Descriptions.Item>
                  </Descriptions>
                </div>
              )}
            </Card>

            {detectionDone && (
              <Card title="训练模型并验证" className="panel">
                <Space direction="vertical" size="middle" className="full">
                        <Checkbox checked={finetuneEnabled} onChange={(event) => setFinetuneEnabled(event.target.checked)}>
                          启用 CodeT5-small + LoRA 训练
                        </Checkbox>
                        <Flex gap={12} wrap="wrap" align="center">
                          <Select className="model-select" value={modelName} options={modelOptions} onChange={setModelName} disabled={!finetuneEnabled} />
                          <InputNumber min={1} max={10} value={epochs} onChange={setEpochs} disabled={!finetuneEnabled} addonAfter="epoch" />
                          <InputNumber
                            min={0}
                            max={1}
                            step={0.01}
                            precision={2}
                            value={nullHitRate}
                            onChange={(value) => setNullHitRate(typeof value === "number" ? value : 0.05)}
                            disabled={!finetuneEnabled}
                            addonBefore="水印判定阈值"
                          />
                          <Checkbox checked={useDecomaPurify} onChange={(event) => setUseDecomaPurify(event.target.checked)} disabled={!finetuneEnabled}>
                            DeCoMa 净化
                          </Checkbox>
                          <Button type="primary" icon={<ExperimentOutlined />} onClick={handleFinetune} disabled={!finetuneEnabled}>
                            开始训练
                          </Button>
                        </Flex>
                        {finetuneTask && (
                          <div className="task-block">
                            <Progress percent={finetuneTask.progress || 0} status={finetuneTask.status === "FAILURE" ? "exception" : "active"} />
                            <Flex justify="space-between" align="center" wrap="wrap" gap={8}>
                              <Text type="secondary">{finetuneTask.message || finetuneTask.status}</Text>
                              {isTaskRunning(finetuneTask) && (
                                <Button danger size="small" icon={<StopOutlined />} onClick={() => handleCancel(finetuneTaskId, setFinetuneTask)}>
                                  终止
                                </Button>
                              )}
                            </Flex>
                            <TrainingMonitor task={finetuneTask} />
                          </div>
                        )}
                        {finetuneTask?.status === "REVOKED" && (
                          <Alert type="warning" showIcon message="训练任务已终止" description="已停止继续训练并保留当前日志。" />
                        )}
                        {finetuneTask?.status === "FAILURE" && (
                          <Alert type="error" showIcon message="训练任务失败" description={finetuneTask.error || "请查看后端 Celery 日志"} />
                        )}
                        {finetuneTask?.status === "SUCCESS" && (
                          <Space direction="vertical" size="middle" className="full">
                            <Alert
                              type="success"
                              showIcon
                              message="训练与 PuzzleMark 检测已完成"
                              description={`p 值 ${formatPValue(verification?.p_value)}，判定：${verification?.label || "-"}`}
                              action={<Button href={artifactUrl(finetuneTask.result.download_url)} icon={<DownloadOutlined />}>下载 model.zip</Button>}
                            />
                            <Descriptions bordered size="small" column={{ xs: 1, md: 2 }}>
                              <Descriptions.Item label="鲁棒性">
                                <Tag color={robustnessColor(verification?.robustness?.level)}>{verification?.label || "-"}</Tag>
                              </Descriptions.Item>
                              <Descriptions.Item label="p 值">{formatPValue(verification?.p_value)}</Descriptions.Item>
                              <Descriptions.Item label="log10(p)">{formatLogP(verification?.log10_p_value)}</Descriptions.Item>
                              <Descriptions.Item label="水印判定阈值">{percent(verification?.null_hit_rate)}</Descriptions.Item>
                              <Descriptions.Item label="trigger 命中率">{percent(verification?.hit_rate)}</Descriptions.Item>
                              <Descriptions.Item label="case 命中率">{percent(verification?.case_hit_rate)}</Descriptions.Item>
                              <Descriptions.Item label="trigger 命中">{verification?.trigger_hits}</Descriptions.Item>
                              <Descriptions.Item label="trigger 未命中">{verification?.trigger_misses}</Descriptions.Item>
                              <Descriptions.Item label="验证样本数">{verification?.num_cases}</Descriptions.Item>
                              <Descriptions.Item label="总样本数">{verification?.total_samples}</Descriptions.Item>
                              <Descriptions.Item label="净化后样本">{purification?.remaining_samples}</Descriptions.Item>
                              <Descriptions.Item label="保留水印样本">{purification?.remaining_watermarked_samples}</Descriptions.Item>
                            </Descriptions>
                          </Space>
                        )}
                </Space>
              </Card>
            )}
          </section>

          <aside className="history">
            <Card title={<Space><HistoryOutlined />任务历史</Space>} className="panel">
              <Table rowKey="task_id" columns={historyColumns} dataSource={history} size="small" pagination={{ pageSize: 6 }} scroll={{ x: 560 }} />
            </Card>
          </aside>
        </Content>

        <Modal
          title="任务详情"
          open={!!selectedHistory}
          onCancel={() => setSelectedHistory(null)}
          footer={[
            selectedHistory?.result?.download_url ? (
              <Button key="download" href={artifactUrl(selectedHistory.result.download_url)} icon={<DownloadOutlined />}>
                下载结果
              </Button>
            ) : null,
            <Button key="close" type="primary" onClick={() => setSelectedHistory(null)}>
              关闭
            </Button>
          ]}
          width={860}
        >
          {selectedHistory && (
            <Space direction="vertical" size="middle" className="full">
              <Descriptions bordered size="small" column={{ xs: 1, md: 2 }}>
                <Descriptions.Item label="任务 ID">{selectedHistory.task_id}</Descriptions.Item>
                <Descriptions.Item label="类型">{selectedHistory.type}</Descriptions.Item>
                <Descriptions.Item label="状态">{selectedHistory.status}</Descriptions.Item>
                <Descriptions.Item label="进度">{selectedHistory.progress || 0}%</Descriptions.Item>
                <Descriptions.Item label="创建时间">{formatDateTime(selectedHistory.created_at)}</Descriptions.Item>
                <Descriptions.Item label="更新时间">{formatDateTime(selectedHistory.updated_at)}</Descriptions.Item>
              </Descriptions>
              {selectedHistory.error && <Alert type="error" showIcon message="任务失败" description={selectedHistory.error} />}
              {selectedHistory.result?.verification && (
                <Alert
                  type="success"
                  showIcon
                  message={`PuzzleMark p 值：${formatPValue(selectedHistory.result.verification.p_value)}`}
                  description={`判定：${selectedHistory.result.verification.label || "-"}；trigger 命中 ${selectedHistory.result.verification.trigger_hits}/${selectedHistory.result.verification.total_samples}`}
                />
              )}
              {selectedHistory.type === "finetune" && <TrainingMonitor task={selectedHistory} />}
              <pre className="json-view">{JSON.stringify(selectedHistory.result || selectedHistory.params || selectedHistory, null, 2)}</pre>
            </Space>
          )}
        </Modal>
      </Layout>
    </ConfigProvider>
  );
}

createRoot(document.getElementById("root")).render(<App />);
