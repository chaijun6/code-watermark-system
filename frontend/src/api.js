import axios from "axios";

const api = axios.create({
  baseURL: "/api",
  timeout: 30000
});

export async function uploadDataset(file) {
  const form = new FormData();
  form.append("file", file);
  const { data } = await api.post("/upload", form, {
    headers: { "Content-Type": "multipart/form-data" }
  });
  return data;
}

export async function startWatermark(payload) {
  const { data } = await api.post("/watermark", payload);
  return data;
}

export async function startDetection(payload) {
  const { data } = await api.post("/detect", payload);
  return data;
}

export async function startFinetune(payload) {
  const { data } = await api.post("/finetune", payload);
  return data;
}

export async function getTask(taskId) {
  const { data } = await api.get(`/tasks/${taskId}`);
  return data;
}

export async function cancelTask(taskId) {
  const { data } = await api.post(`/tasks/${taskId}/cancel`);
  return data;
}

export async function getHistory() {
  const { data } = await api.get("/history");
  return data.items;
}

export function artifactUrl(path) {
  return path;
}
