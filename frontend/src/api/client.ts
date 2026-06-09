const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

export type ImageAsset = {
  id: number;
  filename: string;
  source_dataset?: string | null;
  source_id?: string | null;
  thumbnail_url?: string | null;
  image_url?: string | null;
  width?: number | null;
  height?: number | null;
  caption?: string | null;
  tags?: string[];
  dominant_colors?: string[];
  score?: number | null;
  explain?: string | null;
};

export type ToolCall = {
  tool: string;
  arguments: Record<string, unknown>;
};

export type ModelHealth = {
  ready: boolean;
  clip_model_dir: string;
  clip_model_key?: string;
  clip_embedding_dim?: number | null;
  blip_model_dir: string;
  missing_paths: string[];
};

export type SearchResponse = {
  query?: string;
  image_id?: number;
  latency_ms: number;
  results: ImageAsset[];
};

export type AgentResponse = {
  answer: string;
  tool_calls: ToolCall[];
  results: ImageAsset[];
  albums?: AlbumCluster[];
  latency_ms?: number;
};

export type AlbumCluster = {
  cluster_id: number;
  title: string;
  count: number;
  items: ImageAsset[];
};

export type ExperimentSummary = {
  available: boolean;
  message?: string;
  result?: {
    summary: Record<string, number>;
    rows: Array<Record<string, number | string>>;
  };
};

function resolveUrl(path?: string | null): string {
  if (!path) return "";
  if (path.startsWith("http")) return path;
  return `${API_BASE}${path}`;
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message = data?.message || data?.detail || `HTTP ${response.status}`;
    throw new Error(Array.isArray(message) ? message.join(", ") : String(message));
  }
  return data as T;
}

export const api = {
  apiBase: API_BASE,
  resolveUrl,
  health: () => request<{ status: string }>("/api/health"),
  modelHealth: () => request<ModelHealth>("/api/health/models"),
  listImages: (limit = 100, offset = 0) =>
    request<{ total: number; items: ImageAsset[] }>(`/api/images?limit=${limit}&offset=${offset}`),
  uploadImages: (files: FileList | File[]) => {
    const form = new FormData();
    Array.from(files).forEach((file) => form.append("files", file));
    return request<{ success: boolean; image_ids: number[]; message: string }>("/api/images/upload", {
      method: "POST",
      body: form,
    });
  },
  deleteImage: (imageId: number) =>
    request<{ success: boolean; deleted_files: string[]; reindex_required: boolean }>(`/api/images/${imageId}`, {
      method: "DELETE",
    }),
  buildIndex: (options?: { forceClip?: boolean; clipModel?: string; clipModelDir?: string }) => {
    const params = new URLSearchParams();
    if (options?.forceClip) params.set("force_clip", "true");
    if (options?.clipModel) params.set("clip_model", options.clipModel);
    if (options?.clipModelDir) params.set("clip_model_dir", options.clipModelDir);
    const suffix = params.toString() ? `?${params.toString()}` : "";
    return request<{ success: boolean; indexed: number; failed: number }>(`/api/images/index${suffix}`, { method: "POST" });
  },
  textSearch: (query: string, topK = 12, options?: { clipModel?: string; clipModelDir?: string }) =>
    request<SearchResponse>("/api/search/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: topK, clip_model: options?.clipModel, clip_model_dir: options?.clipModelDir }),
    }),
  imageSearch: (imageId: number, topK = 12, options?: { clipModel?: string; clipModelDir?: string }) =>
    request<SearchResponse>("/api/search/image", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_id: imageId, top_k: topK, clip_model: options?.clipModel, clip_model_dir: options?.clipModelDir }),
    }),
  agentChat: (message: string, topK = 12, options?: { clipModel?: string; clipModelDir?: string }) =>
    request<AgentResponse>("/api/agent/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, top_k: topK, clip_model: options?.clipModel, clip_model_dir: options?.clipModelDir }),
    }),
  clusters: () => request<{ albums: AlbumCluster[] }>("/api/experiments/clusters"),
  experimentSummary: () => request<ExperimentSummary>("/api/experiments/summary"),
  runExperiment: (limit = 30, workers = 5, options?: { clipModel?: string; clipModelDir?: string }) => {
    const params = new URLSearchParams({ limit: String(limit), workers: String(workers) });
    if (options?.clipModel) params.set("clip_model", options.clipModel);
    if (options?.clipModelDir) params.set("clip_model_dir", options.clipModelDir);
    return request<{ result: ExperimentSummary["result"]; exports: Record<string, string> }>(
      `/api/experiments/run?${params.toString()}`,
      { method: "POST" },
    );
  },
};
