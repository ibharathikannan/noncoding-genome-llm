import { api } from "@/lib/api";
import type {
  LocalContextCeiling,
  ModelStatus,
  PretrainedVsRandom,
  PredictResponse,
  ReferenceResults,
  RunDetail,
  RunSummary,
  ScalingDecisions,
} from "@/lib/types";

/**
 * The research half of the dashboard (backend: app/api/routers/p8.py).
 * Everything here is read-only and comes from the run directory on disk.
 */
export const p8Service = {
  runs: () => api<RunSummary[]>("/api/p8/runs"),

  run: (name: string) => api<RunDetail>(`/api/p8/runs/${encodeURIComponent(name)}`),

  scaling: (name: string) => api<ScalingDecisions>(`/api/p8/runs/${encodeURIComponent(name)}/scaling`),

  /** `source_file` is null until a `finetune.py --compare-random --out` result exists. */
  comparison: (name: string, file?: string) =>
    api<PretrainedVsRandom>(
      `/api/p8/runs/${encodeURIComponent(name)}/comparison${file ? `?file=${encodeURIComponent(file)}` : ""}`,
    ),

  reference: () => api<ReferenceResults>("/api/p8/reference"),

  ceiling: () => api<LocalContextCeiling>("/api/p8/ceiling"),

  /** The inference model's loader state. Never blocks on the load itself. */
  modelStatus: () => api<ModelStatus>("/api/model"),

  predict: (sequence: string) =>
    api<PredictResponse>("/api/predict", { method: "POST", body: { sequence } }),
};
