// Mirrors the FastAPI response schemas (backend/app/schemas/*).

export interface User {
  id: string;
  email: string;
  full_name: string;
  role: string;
  is_active: boolean;
  created_at: string;
  updated_at: string | null;
  last_login_at: string | null;
}

export interface CurrentUser extends User {
  permissions: string[];
}

export interface Role {
  name: string;
  description: string | null;
  permissions: string[];
  is_system: boolean;
  user_count: number;
  created_at: string;
  updated_at: string | null;
}

export interface RoleOption {
  name: string;
  description: string | null;
}

export interface Permission {
  key: string;
  description: string;
  group: string;
}

export interface Page<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
  total_pages: number;
}

export interface LoginResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: CurrentUser;
}

export interface Profile {
  full_name: string;
  affiliation: string;
  job_title: string;
  about: string;
  created_at: string;
  updated_at: string;
}

// --- P8: pretraining runs (backend/app/schemas/p8.py) ----------------------

export interface HistoryPoint {
  step: number;
  train_loss: number | null;
  train_mlm_accuracy: number | null;
  elapsed_s: number | null;
  eval_loss: number | null;
  eval_mlm_accuracy: number | null;
}

export interface RunSummary {
  name: string;
  kmer: number | null;
  stride: number | null;
  sequence_bp: number | null;
  max_steps: number | null;
  last_step: number | null;
  effective_batch_size: number | null;
  wall_clock_s: number | null;
  final_train_mlm_accuracy: number | null;
  final_eval_mlm_accuracy: number | null;
  final_train_loss: number | null;
  final_eval_loss: number | null;
  training_items: number | null;
  corpus_passes: number | null;
  eval_checkpoints: number;
  has_checkpoint: boolean;
  has_comparison: boolean;
  /** The paper's MLM accuracy plateau at this run's k (Table S5). */
  reference_mlm_accuracy: number | null;
}

export interface RunDetail extends RunSummary {
  history: HistoryPoint[];
  model_config_json: Record<string, unknown> | null;
  checkpoint: { bytes: number; modified_at: number } | null;
  comparison_files: string[];
}

export interface ScalingBlock {
  /** Free-form: passed through as the training code wrote it. */
  reference: Record<string, unknown>;
  this_run: Record<string, unknown>;
  reasons: Record<string, string>;
}

export interface ScalingDecisions {
  run: string;
  decisions: ScalingBlock | null;
}

export interface ReferenceResults {
  citation: string;
  hardware: string;
  parameters_by_k: Record<string, number>;
  hours_per_epoch_by_k: Record<string, number>;
  mlm_accuracy_plateau_by_k: Record<string, number>;
  promoter_f1: Record<string, Record<string, number>>;
  chromatin_auroc: Record<string, Record<string, number>>;
}

export interface CeilingEntry {
  kmer: number;
  non_overlapping: number;
  overlapping: number;
  contexts: number;
  observations_per_context: number;
  singleton_contexts: number;
  reference_plateau: number | null;
}

export interface LocalContextCeiling {
  entries: CeilingEntry[];
  observed_eval_mlm_accuracy: number;
  observed_from_run: string | null;
  source_script: string;
}

export interface ComparisonAggregate {
  mean: number;
  std: number;
  n_folds: number | null;
}

export interface ComparisonArm {
  aggregate: Record<string, ComparisonAggregate>;
  fold_count: number;
}

export interface PretrainedVsRandom {
  run: string;
  /** null until a `finetune.py --compare-random --out` result is on disk. */
  source_file: string | null;
  config: Record<string, unknown>;
  arms: Record<string, ComparisonArm>;
  f1_gain: number | null;
  reference_promoter_f1: Record<string, Record<string, number>>;
}

// --- inference (backend: app/api/routers/predict.py) ------------------------

export interface ModelStatus {
  status: string;
  source: string | null;
  revision: string | null;
  loaded_at: string | null;
  error: string | null;
  parameters: number | null;
  kmer: number | null;
  window_bp: number | null;
  labels: string[];
  task: string | null;
  /** The classifier's own held-out metrics, shown beside every prediction. */
  validation: Record<string, unknown> | null;
  repo_id: string | null;
}

export interface WindowScore {
  start: number;
  end: number;
  probability: number;
}

export interface CompositionControl {
  name: string;
  parameters: number;
  probability: number;
  prediction: string;
  windows: number[];
  gc: number;
  cpg_oe: number;
  cv_auroc: number | null;
  cv_f1: number | null;
}

export interface PredictResponse {
  probability: number;
  prediction: string;
  labels: string[];
  windows: WindowScore[];
  window_bp: number;
  sequence_bp: number;
  inference_seconds: number;
  model: { source?: string | null; revision?: string | null; task?: string | null };
  baseline?: CompositionControl | null;
}
