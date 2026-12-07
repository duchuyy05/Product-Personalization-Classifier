import type { Dataset, Job, JobInput, ImageResult, DuplicateImageRow } from '../shared/contracts.js';

export interface StoredDataset extends Dataset {
  originalColumns?: string[];
  sourcePaths?: string[];
  rows: Record<string, string>[];
  createdAt: string;
}
export interface SelectedRow {
  sourceRow: number;
  cells: Record<string, string>;
  urls: string[];
  notes: string[];
}
export interface JobDocument {
  job: Job;
  input: JobInput;
  rows: SelectedRow[];
  excludedDuplicateRows?: DuplicateImageRow[];
  endpointFingerprint: string;
  modelVersion: string;
  policyVersion: string;
  saveAnnotations: boolean;
  batchSize: number;
}
export interface StoredBatch {
  id: string;
  jobId: string;
  urls: string[];
  remoteId: string | null;
  status: string;
}
export interface Transport {
  info(signal?: AbortSignal): Promise<import('../shared/contracts.js').ConnectionInfo>;
  submit(batchId: string, urls: string[], saveAnnotations: boolean): Promise<{remoteId: string; reply?: import('../shared/contracts.js').BatchReply}>;
  status(remoteId: string, signal?: AbortSignal): Promise<import('../shared/contracts.js').BatchReply>;
  cancel(remoteId: string): Promise<void>;
  annotation?(relativeUrl: string, signal?: AbortSignal): Promise<Buffer>;
}
export type ResultMap = Map<string, ImageResult>;
