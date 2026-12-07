import initSqlJs, { type Database as SqlDatabase } from 'sql.js';
import { createRequire } from 'node:module';
import { readFileSync, existsSync, mkdirSync, writeFileSync, renameSync } from 'node:fs';
import { dirname } from 'node:path';
import { randomUUID } from 'node:crypto';
import type { ImageResult, Job } from '../shared/contracts.js';
import type { JobDocument, StoredBatch, StoredDataset } from './types.js';

export class Database {
  constructor(private db: SqlDatabase, private filePath: string) {
    db.run(`CREATE TABLE IF NOT EXISTS datasets (id TEXT PRIMARY KEY, data TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, updated_at TEXT NOT NULL, data TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS results (job_id TEXT NOT NULL, url TEXT NOT NULL, data TEXT NOT NULL, PRIMARY KEY(job_id,url));
      CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, job_id TEXT NOT NULL, data TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS logs (id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL, at TEXT NOT NULL, message TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS idx_logs_job ON logs(job_id,id);
      CREATE INDEX IF NOT EXISTS idx_batches_job ON batches(job_id);`);
    this.persist();
  }
  private persist() {
    mkdirSync(dirname(this.filePath), { recursive: true });
    const temp = this.filePath + '.' + randomUUID() + '.tmp';
    writeFileSync(temp, this.db.export());
    renameSync(temp, this.filePath);
  }
  private query(sql: string, params: string[] = []) {
    const stmt = this.db.prepare(sql);
    try { stmt.bind(params); const rows: Record<string, unknown>[] = []; while (stmt.step()) rows.push(stmt.getAsObject()); return rows; }
    finally { stmt.free(); }
  }
  putDataset(dataset: StoredDataset) { this.db.run('INSERT OR REPLACE INTO datasets VALUES (?,?)', [dataset.id, JSON.stringify(dataset)]); this.persist(); }
  getDataset(id: string): StoredDataset {
    const row = this.query('SELECT data FROM datasets WHERE id=?', [id])[0];
    if (!row) throw new Error('Không tìm thấy CSV đã nhập.');
    return JSON.parse(String(row.data));
  }
  putJob(document: JobDocument) { this.db.run('INSERT OR REPLACE INTO jobs VALUES (?,?,?)', [document.job.id, document.job.updatedAt, JSON.stringify(document)]); this.persist(); }
  getJob(id: string): JobDocument {
    const row = this.query('SELECT data FROM jobs WHERE id=?', [id])[0];
    if (!row) throw new Error('Không tìm thấy tác vụ.');
    return JSON.parse(String(row.data));
  }
  listJobs(): Job[] { return this.query('SELECT data FROM jobs ORDER BY updated_at DESC').map(r => (JSON.parse(String(r.data)) as JobDocument).job); }
  putResults(jobId: string, results: ImageResult[]) {
    this.db.run('BEGIN');
    try {
      for (const result of results) this.db.run('INSERT OR IGNORE INTO results VALUES (?,?,?)', [jobId, result.image_url, JSON.stringify(result)]);
      this.db.run('COMMIT');
    } catch (error) { this.db.run('ROLLBACK'); throw error; }
    this.persist();
  }
  getResults(jobId: string): Map<string, ImageResult> { return new Map(this.query('SELECT url,data FROM results WHERE job_id=?', [jobId]).map(r => [String(r.url), JSON.parse(String(r.data))])); }
  putBatch(batch: StoredBatch) { this.db.run('INSERT OR REPLACE INTO batches VALUES (?,?,?)', [batch.id, batch.jobId, JSON.stringify(batch)]); this.persist(); }
  getBatches(jobId: string): StoredBatch[] { return this.query('SELECT data FROM batches WHERE job_id=? ORDER BY rowid', [jobId]).map(r => JSON.parse(String(r.data))); }
  log(jobId: string, message: string) {
    this.db.run('INSERT INTO logs(job_id,at,message) VALUES (?,?,?)', [jobId, new Date().toISOString(), message]);
    this.persist();
  }
  getLogs(jobId: string): { at: string; message: string }[] {
    return this.query('SELECT at,message FROM (SELECT id,at,message FROM logs WHERE job_id=? ORDER BY id DESC LIMIT 150) ORDER BY id', [jobId]).map(r => ({ at: String(r.at), message: String(r.message) }));
  }
  close() { this.persist(); this.db.close(); }
}
export async function openDatabase(filePath: string): Promise<Database> {
  const require = createRequire(import.meta.url);
  const wasm = readFileSync(require.resolve('sql.js/dist/sql-wasm.wasm'));
  const SQL = await initSqlJs({ wasmBinary: wasm.buffer.slice(wasm.byteOffset, wasm.byteOffset + wasm.byteLength) as ArrayBuffer });
  return new Database(existsSync(filePath) ? new SQL.Database(readFileSync(filePath)) : new SQL.Database(), filePath);
}
