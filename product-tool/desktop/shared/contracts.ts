export const OUTPUT_COLUMNS = [
  'text_detected', 'detected_text', 'personal_name_detected', 'detected_names',
  'eligible_names', 'human_face_detected', 'signature_detected',
  'ai_face_detected', 'religious_art_detected', 'predicted_label', 'note',
] as const;

export interface Settings {
  endpointUrl: string;
  apiKey: string;
  backendType: 'pod' | 'serverless';
  batchSize: number;
  saveAnnotations: boolean;
}
export interface Dataset {
  id: string; fileName: string; rowCount: number; columns: string[];
  preview: Record<string, string>[]; warnings: string[];
}
export interface Filter {
  id: string; column: string;
  operator: 'equals' | 'not_equals' | 'contains' | 'not_contains' | 'in' | 'is_empty' | 'not_empty';
  value: string;
}
export interface Mapping { designColumn: string | null; thumbnailColumn: string | null }
export interface Selection {
  startRow: number | null; endRow: number | null; filters: Filter[];
  dropDuplicateImageRows?: boolean;
}
export interface DuplicateImageRow { sourceRow: number; duplicateOf: number[] }
export interface JobInput { datasetId: string; mapping: Mapping; selection: Selection }
export interface SelectionPreview {
  selectedRows: number; totalRows: number; uniqueImages: number;
  rowsWithoutImages: number; warnings: string[];
  matchedRows: number; duplicateRows: number; duplicateExamples: DuplicateImageRow[];
}
export type JobStatus = 'queued' | 'running' | 'pausing' | 'paused' | 'completed' | 'failed';
export interface Job {
  id: string; fileName: string; datasetId: string; status: JobStatus;
  createdAt: string; updatedAt: string; totalRows: number; selectedRows: number;
  completedRows: number; totalImages: number; completedImages: number; failedImages: number;
  lastSourceRow: number | null; error: string | null; outputPath: string | null; engineMode: string | null;
  duplicateRowsRemoved?: number;
}
export interface JobDetail { job: Job; logs: { at: string; message: string }[]; preview: Record<string, string>[] }
export interface ConnectionInfo {
  ready: boolean; engine_mode: string; model_version: string; policy_version: string;
  message?: string; gpu_devices?: unknown[];
}
export interface ImageResult {
  image_url: string; status: string; text_detected?: string; detected_text?: string;
  personal_name_detected?: string; detected_names?: unknown[] | string;
  eligible_names?: unknown[] | string; human_face_detected?: string;
  signature_detected?: string; ai_face_detected?: string; religious_art_detected?: string;
  predicted_label?: string; note?: string; annotation_id?: string;
  [key: string]: unknown;
}
export interface BatchReply {
  batch_id: string; status: string; completed: number; total: number;
  results: ImageResult[]; error?: string | null;
  engine_mode: string; model_version: string; policy_version: string;
}
export interface ProductToolBridge {
  getSettings(): Promise<Settings>;
  saveSettings(settings: Settings): Promise<Settings>;
  checkConnection(): Promise<ConnectionInfo>;
  importCsv(): Promise<Dataset | null>;
  previewSelection(input: JobInput): Promise<SelectionPreview>;
  startJob(input: JobInput): Promise<Job>;
  listJobs(): Promise<Job[]>;
  getJob(jobId: string): Promise<JobDetail>;
  pauseJob(jobId: string): Promise<Job>;
  resumeJob(jobId: string): Promise<Job>;
  exportJob(jobId: string): Promise<{ path: string } | null>;
  openOutput(jobId: string): Promise<void>;
  onJobUpdate(callback: (job: Job) => void): () => void;
}
declare global { interface Window { productTool: ProductToolBridge } }
