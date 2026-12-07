import { randomUUID, createHash } from 'node:crypto';
import type { BatchReply, Job, JobDetail, JobInput, Settings } from '../shared/contracts.js';
import type { JobDocument, StoredBatch } from './types.js';
import { Database } from './database.js';
import { planSelection } from './csv.js';
import { exportRecords } from './aggregation.js';
import { createTransport, endpointFingerprint, TransportError } from './transport.js';
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const delay = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms));
interface RecoveryTiming {
  pollMs?: number;
  initialRetryMs?: number;
  maxRetryMs?: number;
  pauseCheckMs?: number;
  maxNoProgressMs?: number;
  maxOfflineMs?: number;
  statusLogMs?: number;
  stallWarningMs?: number;
}
class PausedWhileOffline extends Error {}
class ResubmissionRequired extends Error {}
class RecoveryPaused extends Error {}
export class JobManager {
  private activeId: string | null = null;
  private pauses = new Set<string>();
  private readController: AbortController | null = null;
  constructor(private db: Database, private settings: () => Settings, private emit: (job: Job) => void, private dataRoot?: string,
    private recoveryTiming: RecoveryTiming = {}) {
    for (const job of db.listJobs()) if (['running', 'queued', 'pausing'].includes(job.status)) {
      for (const batch of db.getBatches(job.id)) if (batch.status === 'submitting' && !batch.remoteId) {
        batch.status = 'submission_unknown'; db.putBatch(batch);
      }
      const doc = db.getJob(job.id);
      doc.job.status = 'paused';
      doc.job.error = 'Ứng dụng đã đóng. Chọn tiếp tục để kiểm tra nhóm đang chạy và xử lý phần còn lại.';
      if (this.pauses.has(doc.job.id)) doc.job.status = 'pausing';
      this.db.log(job.id, `[APP_RESTARTED] ${doc.job.error} ${this.context(doc)}`);
      this.save(doc);
    }
  }
  private save(doc: JobDocument) {
    doc.job.updatedAt = new Date().toISOString();
    this.db.putJob(doc);
    this.emit(doc.job);
  }
  private context(doc: JobDocument): string {
    const batch = this.db.getBatches(doc.job.id).find(b => !['completed', 'failed', 'cancelled'].includes(b.status));
    return `Đã lưu ${doc.job.completedImages}/${doc.job.totalImages} ảnh; dòng nguồn gần nhất: ${doc.job.lastSourceRow ?? 'chưa có'}.${batch ? ` Lô: ${batch.id.slice(0, 12)}; RunPod ID: ${batch.remoteId ?? 'chưa nhận được mã'}; trạng thái lưu: ${batch.status}.` : ''}`;
  }
  private updateCounts(doc: JobDocument) {
    const results = this.db.getResults(doc.job.id);
    const done = doc.rows.filter(row => row.urls.every(url => results.has(url)));
    doc.job.completedRows = done.length;
    doc.job.completedImages = results.size;
    doc.job.failedImages = [...results.values()].filter(r => r.status !== 'ok').length;
    if (done.length) doc.job.lastSourceRow = done.at(-1)!.sourceRow;
  }
  private async accept(doc: JobDocument, batch: StoredBatch, reply: BatchReply) {
    if (reply.batch_id && reply.batch_id !== batch.id) throw new Error('Kết quả thuộc nhóm khác; chưa ghép vào CSV.');
    if (reply.model_version && reply.model_version !== doc.modelVersion || reply.policy_version && reply.policy_version !== doc.policyVersion) throw new Error('Phiên bản model/quy tắc đã thay đổi giữa lần chạy. Tạo tác vụ mới để tránh trộn kết quả.');
    if (reply.engine_mode && reply.engine_mode !== doc.job.engineMode) throw new Error('Endpoint đã đổi chế độ thật/mô phỏng. Tạo tác vụ mới để tránh trộn kết quả.');
    const expected = new Set(batch.urls);
    if (reply.results.some(r => !expected.has(r.image_url))) throw new Error('Endpoint trả URL ngoài nhóm được yêu cầu.');
    const old = this.db.getResults(doc.job.id);
    const fresh = reply.results.filter(r => !old.has(r.image_url));
    if (doc.saveAnnotations && this.dataRoot) {
      for (const result of fresh) {
        try {
          let bytes: Buffer | undefined;
          if (typeof result.annotation_base64 === 'string') bytes = Buffer.from(result.annotation_base64, 'base64');
          else if (typeof result.annotation_url === 'string' && !this.pauses.has(doc.job.id)) bytes = await createTransport(this.settings()).annotation?.(result.annotation_url, this.readController?.signal);
          if (bytes) {
            if (bytes.length > 8 * 1024 * 1024 || bytes[0] !== 0xff || bytes[1] !== 0xd8) throw new Error('Ảnh không đúng định dạng JPEG');
            const folder = join(this.dataRoot, 'jobs', doc.job.id, 'annotated_images');
            await mkdir(folder, { recursive: true });
            const fileName = createHash('sha256').update(result.image_url).digest('hex') + '.jpg';
            await writeFile(join(folder, fileName), bytes);
            result.annotation_file = fileName;
          }
        } catch { result.note = [result.note, 'Không tải được ảnh khoanh vùng; kết quả nhận diện vẫn được giữ'].filter(Boolean).join(' | '); }
        delete result.annotation_base64;
      }
    }
    if (fresh.length) {
      this.db.putResults(doc.job.id, fresh);
      this.updateCounts(doc);
      if (this.pauses.has(doc.job.id)) doc.job.status = 'pausing';
      this.save(doc);
    }
  }
  async start(input: JobInput): Promise<Job> {
    if (this.activeId) throw new Error('Đang có tác vụ chạy. Hãy tạm dừng hoặc chờ hoàn tất trước khi bắt đầu file khác.');
    const settings = this.settings();
    const fingerprint = endpointFingerprint(settings);
    const dataset = this.db.getDataset(input.datasetId);
    const { rows, duplicates, matchedRows } = planSelection(dataset, input);
    if (!rows.length) throw new Error('Không có dòng nào được chọn.');
    const now = new Date().toISOString();
    const job: Job = { id: randomUUID(), fileName: dataset.fileName, datasetId: dataset.id,
      status: 'queued', createdAt: now, updatedAt: now, totalRows: dataset.rowCount,
      selectedRows: rows.length, completedRows: 0, totalImages: new Set(rows.flatMap(r => r.urls)).size,
      completedImages: 0, failedImages: 0, lastSourceRow: null, error: null, outputPath: null, engineMode: null,
      duplicateRowsRemoved: duplicates.length };
    const doc: JobDocument = { job, input, rows, excludedDuplicateRows: duplicates,
      endpointFingerprint: fingerprint, modelVersion: '', policyVersion: '', saveAnnotations: settings.saveAnnotations, batchSize: settings.batchSize };
    this.updateCounts(doc);
    this.save(doc);
    this.db.log(job.id, `Đã chọn ${rows.length}/${dataset.rowCount} dòng; ${job.totalImages} URL ảnh duy nhất.`);
    if (input.selection.dropDuplicateImageRows) {
      this.db.log(job.id, `[URL_DEDUP] ${matchedRows} dòng sau bộ lọc; bỏ ${duplicates.length} dòng trùng toàn bộ link ảnh; còn ${rows.length} dòng. Giữ dòng đầu và dòng có link ảnh mới. Các dòng trùng không có trong CSV xuất; số dòng nguồn giữ nguyên.`);
      if (duplicates.length) this.db.log(job.id, '[URL_DEDUP_ROWS] ' + duplicates.slice(0, 10)
        .map(row => `dòng ${row.sourceRow} trùng dòng ${row.duplicateOf.join(', ')}`).join('; ')
        + (duplicates.length > 10 ? `; và ${duplicates.length - 10} dòng khác (đã lưu trong lịch sử).` : '.'));
    }
    this.launch(doc);
    return job;
  }
  private launch(doc: JobDocument) {
    this.activeId = doc.job.id;
    this.readController = new AbortController();
    this.pauses.delete(doc.job.id);
    void this.run(doc).catch(error => {
      const current = this.db.getJob(doc.job.id);
      current.job.status = error instanceof PausedWhileOffline || error instanceof ResubmissionRequired || error instanceof RecoveryPaused ? 'paused' : 'failed';
      current.job.error = error instanceof PausedWhileOffline ? null : error instanceof Error ? error.message : 'Tác vụ bị gián đoạn.';
      if (error instanceof PausedWhileOffline) this.db.log(doc.job.id, 'Đã tạm dừng trên máy. Mã nhóm đang chạy được giữ; lần tiếp tục sẽ nhận kết quả của nhóm này trước.');
      this.updateCounts(current);
      if (!(error instanceof PausedWhileOffline)) {
        const context = this.context(current);
        this.db.log(doc.job.id, `[JOB_STOPPED] ${current.job.error} ${context}`);
        current.job.error += ' ' + context;
      }
      this.save(current);
    }).finally(() => { this.activeId = null; this.readController = null; });
  }
  private async waitToRetry(doc: JobDocument, milliseconds: number) {
    const until = Date.now() + milliseconds;
    do {
      if (this.pauses.has(doc.job.id)) throw new PausedWhileOffline();
      const remaining = until - Date.now();
      if (remaining <= 0) return;
      await delay(Math.min(this.recoveryTiming.pauseCheckMs ?? 200, remaining));
    } while (true);
  }
  private async retryRead<T>(doc: JobDocument, description: string, action: () => Promise<T>): Promise<T> {
    let attempts = 0;
    const started = Date.now();
    while (true) {
      if (this.pauses.has(doc.job.id)) throw new PausedWhileOffline();
      try {
        const value = await action();
        if (attempts) {
          doc.job.error = null;
          if (this.pauses.has(doc.job.id)) doc.job.status = 'pausing';
          this.save(doc);
          this.db.log(doc.job.id, 'Đã kết nối lại. Tiếp tục nhận kết quả của nhóm đã gửi.');
        }
        return value;
      } catch (error) {
        if (!(error instanceof TransportError) || !error.retryable || error.submissionUncertain) throw error;
        if (this.pauses.has(doc.job.id)) throw new PausedWhileOffline();
        if (Date.now() - started >= (this.recoveryTiming.maxOfflineMs ?? 600_000)) {
          throw new RecoveryPaused(`Mất kết nối quá lâu khi ${description}. Lỗi cuối: ${error.message} Đã tạm dừng và giữ kết quả, mã lô trên máy. Khi có mạng, chọn Tiếp tục để nhận kết quả còn lại.`);
        }
        attempts++;
        doc.job.error = `Mất kết nối. Đang chờ mạng để tự tiếp tục; thử lại chậm nhất sau 15 giây. Bước đang chờ: ${description}. Lỗi: ${error.message}`;
        if (attempts === 1 || attempts % 5 === 0) {
          this.save(doc);
          this.db.log(doc.job.id, `[NETWORK_RETRY] Chờ kết nối để ${description} (lần ${attempts}): ${error.message} ${this.context(doc)} Chưa gửi lại tác vụ suy luận.`);
        }
        const backoff = Math.min(this.recoveryTiming.maxRetryMs ?? 15_000,
          (this.recoveryTiming.initialRetryMs ?? 1500) * 2 ** Math.min(attempts - 1, 4));
        await this.waitToRetry(doc, backoff);
      }
    }
  }
  private async readBatch(doc: JobDocument, batch: StoredBatch, transport: ReturnType<typeof createTransport>, settings: Settings) {
    try {
      return await this.retryRead(doc, `nhận kết quả lô RunPod ${batch.remoteId}`, () => transport.status(batch.remoteId!, this.readController?.signal));
    } catch (error) {
      if (settings.backendType === 'serverless' && error instanceof TransportError && error.statusCode === 404) {
        batch.status = 'result_expired'; this.db.putBatch(batch);
        throw new ResubmissionRequired(`[HTTP 404] Kết quả lô RunPod ${batch.remoteId} đã hết hạn hoặc không còn tồn tại. Kết quả đã nhận vẫn được giữ. Chọn Tiếp tục và xác nhận nếu muốn gửi lại phần chưa nhận; ứng dụng không tự gửi lại.`);
      }
      throw error;
    }
  }
  private reconcileSavedBatches(jobId: string): StoredBatch[] {
    const results = this.db.getResults(jobId);
    const batches = this.db.getBatches(jobId);
    // Results persist before batch metadata. A close between those writes must
    // not make recovery depend on a remote result already saved in full.
    for (const batch of batches) {
      if (batch.status !== 'completed' && batch.urls.length && batch.urls.every(url => results.has(url))) {
        batch.status = 'completed'; this.db.putBatch(batch);
      }
    }
    return batches;
  }
  private async run(doc: JobDocument) {
    const settings = this.settings();
    const transport = createTransport(settings);
    doc.job.status = 'running'; this.save(doc);
    const batches = this.reconcileSavedBatches(doc.job.id);
    const allUrls = [...new Set(doc.rows.flatMap(r => r.urls))];
    const saved = this.db.getResults(doc.job.id);
    if (allUrls.every(url => saved.has(url))) {
      doc.job.status = 'completed'; doc.job.error = null;
      this.updateCounts(doc); this.save(doc);
      this.db.log(doc.job.id, 'Đã có đủ kết quả lưu trên máy; không cần gửi hoặc hỏi lại nhóm ảnh.'); return;
    }
    const knownBatch = batches.some(batch => batch.remoteId && ['submitting', 'running', 'queued'].includes(batch.status));
    if (knownBatch && doc.modelVersion && doc.policyVersion && doc.job.engineMode) {
      // A fresh native info job would queue behind this same long-running batch.
      // Its result already carries the version identity checked by accept().
      this.db.log(doc.job.id, 'Đang khôi phục nhóm đã gửi bằng mã tác vụ đã lưu; chưa gửi nhóm mới.');
    } else {
      this.db.log(doc.job.id, 'Đang kiểm tra worker và phiên bản model; lần đầu có thể cần tải model.');
      const info = await this.retryRead(doc, 'kiểm tra worker', () => transport.info(this.readController?.signal));
      if (!info.ready) throw new Error(info.message || 'Worker chưa sẵn sàng. Chờ tải model xong rồi bấm tiếp tục.');
      if (doc.modelVersion && (doc.modelVersion !== info.model_version || doc.policyVersion !== info.policy_version || doc.job.engineMode !== info.engine_mode)) throw new Error('Model/quy tắc hoặc chế độ xử lý đã đổi. Tạo tác vụ mới để không trộn kết quả cũ.');
      doc.modelVersion = info.model_version;
      doc.policyVersion = info.policy_version;
      doc.job.engineMode = info.engine_mode;
      this.save(doc);
      if (info.engine_mode === 'mock') this.db.log(doc.job.id, 'MÔ PHỎNG: không chạy model. Nhãn chỉ dùng kiểm tra luồng ứng dụng.');
    }
    while (true) {
      if (this.pauses.has(doc.job.id)) {
        doc.job.status = 'paused'; doc.job.error = null;
        this.save(doc); this.db.log(doc.job.id, 'Đã tạm dừng. Kết quả đã nhận được giữ nguyên.'); return;
      }
      const results = this.db.getResults(doc.job.id);
      const remaining = allUrls.filter(url => !results.has(url));
      if (!remaining.length) {
        doc.job.status = 'completed'; doc.job.error = null;
        this.updateCounts(doc); this.save(doc);
        this.db.log(doc.job.id, `Hoàn tất ${doc.job.completedRows} dòng; ${doc.job.failedImages} URL lỗi đã được ghi note.`); return;
      }
      let batch = this.db.getBatches(doc.job.id).find(b => ['prepared', 'submitting', 'running', 'queued', 'submission_unknown', 'result_expired'].includes(b.status));
      if (batch && ['submission_unknown', 'result_expired'].includes(batch.status) && settings.backendType === 'serverless') throw new ResubmissionRequired('Nhóm trước cần xác nhận gửi lại. Mở lịch sử và chọn Tiếp tục để kiểm tra.');
      if (!batch) {
        const urls = remaining.slice(0, doc.batchSize);
        const id = createHash('sha256').update(doc.job.id + ':' + randomUUID() + ':' + urls.join('\n')).digest('hex');
        batch = { id, jobId: doc.job.id, urls, remoteId: settings.backendType === 'pod' ? id : null, status: 'prepared' };
        this.db.putBatch(batch);
        this.db.log(doc.job.id, `Chuẩn bị lô ${batch.id.slice(0, 12)} · ${urls.length} ảnh chưa có kết quả.`);
      }
      let reply: BatchReply | undefined;
      if (batch.remoteId && batch.status !== 'prepared') {
        try { reply = await this.readBatch(doc, batch, transport, settings); }
        catch (error) {
          if (!(settings.backendType === 'pod' && error instanceof TransportError && error.statusCode === 404)) throw error;
        }
      }
      if (!reply) {
        batch.status = 'submitting'; this.db.putBatch(batch);
        try {
          const submitted = await transport.submit(batch.id, batch.urls, doc.saveAnnotations);
          batch.remoteId = submitted.remoteId; batch.status = 'running'; this.db.putBatch(batch);
          this.db.log(doc.job.id, `Đã gửi ${batch.urls.length} ảnh · RunPod ID: ${batch.remoteId}`);
          reply = submitted.reply;
        } catch (error) {
          if (settings.backendType === 'serverless') {
            const uncertain = !(error instanceof TransportError) || error.submissionUncertain;
            batch.status = uncertain ? 'submission_unknown' : 'prepared'; this.db.putBatch(batch);
            if (uncertain) throw new ResubmissionRequired(`Mất kết nối trong lúc gửi nhóm ảnh; RunPod có thể đã nhận nhưng ứng dụng chưa có mã tác vụ. ${error instanceof TransportError ? 'Chi tiết: ' + error.message + ' ' : ''}Kết quả cũ vẫn được giữ. Chọn Tiếp tục và xác nhận trước khi gửi lại để tránh xử lý trùng.`);
          }
          throw error;
        }
      }
      let progressKey = '', lastProgressAt = Date.now(), lastLoggedAt = 0, lastWarningAt = 0;
      while (true) {
        if (reply) {
          await this.accept(doc, batch, reply);
          if (['completed', 'failed', 'cancelled'].includes(reply.status)) {
            if (doc.job.error) { doc.job.error = null; this.save(doc); }
            break;
          }
          const now = Date.now();
          const key = `${reply.status}:${reply.completed}:${reply.results.length}`;
          if (key !== progressKey) {
            progressKey = key; lastProgressAt = now;
            if (lastWarningAt) {
              doc.job.error = null; this.save(doc);
              this.db.log(doc.job.id, `[PROGRESS_RESUMED] Lô RunPod ${batch.remoteId} đã có tiến độ mới.`);
              lastWarningAt = 0;
            }
          }
          if (!lastLoggedAt || now - lastLoggedAt >= (this.recoveryTiming.statusLogMs ?? 60_000)) {
            this.db.log(doc.job.id, `Chờ lô RunPod ${batch.remoteId}: ${reply.status === 'queued' ? 'đang xếp hàng' : 'đang xử lý'}${reply.total ? ` · ${reply.completed}/${reply.total} ảnh` : ''} · ${Math.floor((now - lastProgressAt) / 1000)} giây chưa có tiến độ mới.`);
            lastLoggedAt = now;
          }
          if (now - lastProgressAt >= (this.recoveryTiming.maxNoProgressMs ?? 600_000)) {
            throw new RecoveryPaused(`[NO_PROGRESS] Lô RunPod ${batch.remoteId} chưa có tiến độ mới trong ${Math.round((now - lastProgressAt) / 60_000)} phút; API vẫn báo ${reply.status === 'queued' ? 'IN_QUEUE' : 'IN_PROGRESS'}. Chưa xác định được nguyên nhân từ API. Đã tạm dừng chờ trên máy và giữ mã lô. Chọn Tiếp tục để kiểm tra lại lô này; chưa gửi lại ảnh.`);
          }
          if (now - lastProgressAt >= (this.recoveryTiming.stallWarningMs ?? 90_000)
            && (!lastWarningAt || now - lastWarningAt >= (this.recoveryTiming.statusLogMs ?? 60_000))) {
            doc.job.error = `[WAITING_PROGRESS] Chưa nhận tiến độ mới trong ${Math.floor((now - lastProgressAt) / 1000)} giây. RunPod vẫn báo ${reply.status === 'queued' ? 'IN_QUEUE (đang xếp hàng)' : 'IN_PROGRESS (đang xử lý)'}; chưa có lỗi cụ thể từ worker. Ứng dụng vẫn tự kiểm tra lô ${batch.remoteId}. Bạn có thể Tạm dừng hoặc chờ tiếp.`;
            this.db.log(doc.job.id, `${doc.job.error} ${this.context(doc)}`);
            this.save(doc); lastWarningAt = now;
          }
        }
        await this.waitToRetry(doc, this.recoveryTiming.pollMs ?? 1500);
        reply = await this.readBatch(doc, batch, transport, settings);
      }
      batch.status = reply!.status; this.db.putBatch(batch);
      if (reply!.status !== 'completed') throw new Error(reply!.error || 'Worker dừng trước khi hoàn tất nhóm. Phần kết quả đã nhận vẫn được giữ.');
      if (batch.urls.some(url => !this.db.getResults(doc.job.id).has(url))) throw new Error('Worker báo hoàn tất nhưng chưa trả đủ kết quả ảnh. Chưa gán nhãn cho phần thiếu.');
      this.db.log(doc.job.id, `Đã xử lý ${doc.job.completedRows}/${doc.job.selectedRows} dòng · ${doc.job.completedImages}/${doc.job.totalImages} ảnh · ${doc.job.failedImages} ảnh lỗi.`);
    }
  }
  pause(jobId: string): Job {
    const doc = this.db.getJob(jobId);
    if (!['running', 'queued', 'pausing'].includes(doc.job.status)) return doc.job;
    this.pauses.add(jobId); doc.job.status = 'pausing'; this.save(doc);
    // Never abort an inference POST: its response contains the only remote ID.
    // Only client-side reads stop; the queued GPU job is retained for resume.
    if (this.activeId === jobId) this.readController?.abort(new PausedWhileOffline());
    this.db.log(jobId, 'Đã yêu cầu tạm dừng nhận kết quả trên máy. Lô đã gửi vẫn được giữ trên RunPod; không gửi thêm lô mới.');
    return doc.job;
  }
  uncertainSubmission(jobId: string) { return this.reconcileSavedBatches(jobId).some(b => ['submission_unknown', 'result_expired'].includes(b.status) || b.status === 'submitting' && !b.remoteId); }
  keepPaused(jobId: string): Job {
    const doc = this.db.getJob(jobId);
    this.db.log(jobId, '[RESUME_DEFERRED] Bạn chọn Giữ tạm dừng ở bước xác nhận. Chưa gửi lại nhóm ảnh; cần xác nhận gửi lại để tiếp tục phần chưa nhận.');
    return doc.job;
  }
  async resume(jobId: string, allowResubmit = false): Promise<Job> {
    const doc = this.db.getJob(jobId);
    try {
      if (this.activeId) throw new Error('Đang có tác vụ khác chạy hoặc chờ tạm dừng.');
      if (!['paused', 'failed'].includes(doc.job.status)) throw new Error('Chỉ tiếp tục tác vụ đã dừng hoặc bị gián đoạn.');
      if (endpointFingerprint(this.settings()) !== doc.endpointFingerprint) throw new Error('Endpoint đã thay đổi. Khôi phục endpoint cũ để tiếp tục tác vụ này hoặc tạo lần chạy mới.');
      if (!allowResubmit && this.uncertainSubmission(jobId)) throw new Error('Cần xác nhận trước khi gửi lại nhóm Serverless chưa rõ trạng thái hoặc đã hết hạn kết quả.');
    } catch (error) {
      const message = `[RESUME_BLOCKED] Không thể tiếp tục: ${error instanceof Error ? error.message : String(error)}`;
      this.db.log(jobId, `${message} ${this.context(doc)}`);
      // Do not replace a running job's live status with an unrelated button error.
      if (['paused', 'failed'].includes(doc.job.status)) { doc.job.error = message; this.save(doc); }
      throw new Error(message);
    }
    for (const batch of this.reconcileSavedBatches(jobId)) if (['submission_unknown', 'result_expired'].includes(batch.status)) {
      batch.status = 'prepared'; batch.remoteId = null; this.db.putBatch(batch);
    }
    this.db.log(jobId, `[RESUME_REQUESTED] Đang tiếp tục tác vụ. ${this.context(doc)}`);
    doc.job.status = 'queued'; doc.job.error = null; this.save(doc);
    this.launch(doc); return doc.job;
  }
  detail(jobId: string): JobDetail {
    const doc = this.db.getJob(jobId);
    const dataset = this.db.getDataset(doc.job.datasetId);
    const records = exportRecords(dataset, doc.rows, this.db.getResults(jobId), doc.excludedDuplicateRows?.map(row => row.sourceRow));
    const bySourceRow = new Map(records.map(record => [Number(record.source_row_id), record]));
    return { job: doc.job, logs: this.db.getLogs(jobId), preview: doc.rows.slice(0, 10).map(row => bySourceRow.get(row.sourceRow)!) };
  }
  hasActiveJob() { return this.activeId !== null; }
}
