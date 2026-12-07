import type { BatchReply, ConnectionInfo, Settings } from '../shared/contracts.js';
import type { Transport } from './types.js';
import { createHash } from 'node:crypto';

export class TransportError extends Error {
  constructor(message: string, public statusCode = 0, public retryable = false, public submissionUncertain = false) {
    super(message); this.name = 'TransportError';
  }
}
const transientStatus = (status: number) => [408, 425, 429].includes(status) || status >= 500;
export function validateSettings(value: Settings): Settings {
  if (!value || !['pod', 'serverless'].includes(value.backendType)) throw new Error('Chọn loại kết nối Pod hoặc Serverless Queue.');
  let url: URL;
  try { url = new URL(value.endpointUrl.trim()); } catch { throw new Error('Endpoint URL chưa hợp lệ.'); }
  if (url.username || url.password || url.search || url.hash) throw new Error('Endpoint chỉ chứa địa chỉ dịch vụ, không chứa mật khẩu, query hoặc fragment.');
  const local = ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname);
  if (url.protocol !== 'https:' && !(url.protocol === 'http:' && local)) throw new Error('Dùng HTTPS cho RunPod; HTTP chỉ được phép khi thử trên localhost.');
  let endpointUrl = url.toString().replace(/\/$/, '');
  if (value.backendType === 'serverless') {
    endpointUrl = endpointUrl.replace(/\/(run|runsync|status|health)\/?$/, '');
    if (url.hostname !== 'api.runpod.ai' || !/^\/v2\/[a-zA-Z0-9_-]+(?:\/(?:run|runsync|status|health))?\/?$/.test(url.pathname)) {
      throw new Error('Serverless Queue cần URL dạng https://api.runpod.ai/v2/ENDPOINT_ID. Với HTTP API riêng, chọn Pod / HTTP.');
    }
  }
  if (typeof value.apiKey !== 'string' || !value.apiKey.trim()) throw new Error('Nhập API key/token để kết nối.');
  const batchSize = Number(value.batchSize);
  if (!Number.isInteger(batchSize) || batchSize < 1 || batchSize > 128) throw new Error('Số ảnh mỗi nhóm phải từ 1 đến 128.');
  return { endpointUrl, apiKey: value.apiKey.trim(), backendType: value.backendType, batchSize, saveAnnotations: Boolean(value.saveAnnotations) };
}
export function endpointFingerprint(settings: Settings): string {
  const s = validateSettings(settings);
  return createHash('sha256').update(s.backendType + ':' + s.endpointUrl).digest('hex');
}
// Race the entire read, including its body, against cancellation. Some broken
// connections do not settle fetch promptly even after the signal is aborted.
function abortable<T>(work: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    const aborted = () => reject(signal.reason);
    signal.addEventListener('abort', aborted, { once: true });
    work.then(resolve, reject).finally(() => signal.removeEventListener('abort', aborted));
    if (signal.aborted) aborted();
  });
}
const delay = (ms: number, signal?: AbortSignal) => new Promise<void>((resolve, reject) => {
  const finish = () => { signal?.removeEventListener('abort', aborted); resolve(); };
  const timer = setTimeout(finish, ms);
  const aborted = () => { clearTimeout(timer); signal?.removeEventListener('abort', aborted); reject(signal?.reason); };
  signal?.addEventListener('abort', aborted, { once: true });
  if (signal?.aborted) aborted();
});

export function createTransport(rawSettings: Settings): Transport {
  const settings = validateSettings(rawSettings);
  function safeDetail(value: unknown): string {
    const detail = typeof value === 'string' ? value : value == null ? '' : JSON.stringify(value);
    return detail.replaceAll(settings.apiKey, '[đã ẩn khóa]')
      .replace(/Bearer\s+[^\s"'<>]+/gi, 'Bearer [đã ẩn khóa]')
      .replace(/\b(?:hf_|rpa_|rps_)[a-zA-Z0-9_-]+/g, '[đã ẩn khóa]')
      .replace(/([?&](?:token|api_key|signature|x-amz-signature)=)[^&\s"'<>]+/gi, '$1[đã ẩn khóa]')
      .replace(/[\r\n\t]+/g, ' ').slice(0, 700);
  }
  function workerFailure(value: any, remoteId: string): string {
    const reason = safeDetail(value.error ?? value.output?.error);
    return `[RUNPOD_${value.status}] RunPod ID: ${remoteId}. ${value.status === 'TIMED_OUT' ? 'Tác vụ vượt thời gian chạy cho phép.' : value.status === 'CANCELLED' ? 'Tác vụ đã bị hủy trên RunPod.' : 'Worker báo tác vụ thất bại.'} ${reason ? 'Chi tiết: ' + reason : 'API chưa cung cấp nguyên nhân cụ thể; xem log worker trên RunPod.'}`;
  }
  async function request(path: string, method = 'GET', body?: unknown, signal?: AbortSignal): Promise<any> {
    let response: Response, text: string;
    signal?.throwIfAborted();
    const deadline = AbortSignal.timeout(25_000);
    const requestSignal = signal ? AbortSignal.any([deadline, signal]) : deadline;
    try {
      response = await abortable(fetch(settings.endpointUrl + path, {
        method,
        headers: { Authorization: `Bearer ${settings.apiKey}`, 'Content-Type': 'application/json' },
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
        signal: requestSignal,
        redirect: 'error',
      }), requestSignal);
      // A Wi-Fi change can interrupt the response body after fetch has already
      // resolved. Keep this inside the network boundary as well.
      text = await abortable(response.text(), requestSignal);
    } catch (error) {
      signal?.throwIfAborted();
      const cause = (error as { cause?: { code?: unknown } })?.cause?.code;
      const code = deadline.aborted ? 'REQUEST_TIMEOUT' : typeof cause === 'string' && /^[A-Z0-9_]+$/.test(cause) ? cause : 'NETWORK_ERROR';
      throw new TransportError(`[${code}] Mất kết nối hoặc quá thời gian chờ RunPod (${method}). Kết quả đã nhận vẫn được giữ.`, 0, true, method !== 'GET');
    }
    let value: any;
    try { value = JSON.parse(text); }
    catch {
      // Gateways sometimes return HTML for 502/503/429. Status reads can be
      // retried, but an inference POST must never be replayed on this evidence.
      throw new TransportError(`Endpoint trả về nội dung không phải JSON (HTTP ${response.status}). Kiểm tra đúng URL API của ứng dụng.`,
        response.status, !response.ok && transientStatus(response.status), method !== 'GET' && (response.ok || response.status === 408 || response.status >= 500));
    }
    if (!response.ok) {
      const detail = safeDetail(value?.detail ?? value?.error);
      const message = response.status === 401 || response.status === 403 ? `[HTTP ${response.status}] API key/token không hợp lệ hoặc chưa có quyền gọi endpoint này.`
        : response.status === 404 ? '[HTTP 404] Không tìm thấy tác vụ hoặc đường dẫn API trên endpoint.'
        : `RunPod trả lỗi HTTP ${response.status}${detail ? ': ' + detail.slice(0, 250) : ''}`;
      throw new TransportError(message, response.status, transientStatus(response.status), method !== 'GET' && (response.status === 408 || response.status >= 500));
    }
    return value;
  }
  function parseReply(value: any, batchId: string): BatchReply {
    if (!value || typeof value !== 'object' || !Array.isArray(value.results) || !['queued', 'running', 'completed', 'failed', 'cancelled'].includes(value.status)) {
      throw new TransportError('Kết quả không đúng giao thức Product Studio. Endpoint phải chạy Docker image của dự án này.');
    }
    if (value.batch_id !== batchId) throw new TransportError('Mã nhóm trong kết quả không khớp yêu cầu.');
    if (typeof value.model_version !== 'string' || typeof value.policy_version !== 'string' || !['real', 'mock'].includes(value.engine_mode)) throw new TransportError('Kết quả thiếu phiên bản model/quy tắc hoặc engine_mode.');
    for (const result of value.results) {
      if (!result || typeof result.image_url !== 'string' || !['ok', 'download_error', 'model_error'].includes(result.status)) throw new TransportError('Kết quả ảnh không đúng cấu trúc.');
      if (result.status === 'ok' && !['fixed', 'personalized'].includes(result.predicted_label)) throw new TransportError('Ảnh đọc thành công nhưng thiếu nhãn hợp lệ.');
    }
    return { ...value, error: safeDetail(value.error) || null };
  }
  const nativeIds = new Map<string, string>();
  const pod: Transport = {
    async info(signal) {
      const value = await request('/v1/info', 'GET', undefined, signal);
      if (value.service !== 'product-personalizer' || value.api_version !== '1') throw new TransportError('Endpoint chưa chạy đúng Docker image Product Studio API v1.');
      if (!['real', 'mock'].includes(value.engine_mode)) throw new TransportError('Endpoint thiếu engine_mode.');
      return value;
    },
    async submit(batchId, urls, saveAnnotations) {
      const value = await request('/v1/batches', 'POST', { batch_id: batchId, images: urls.map(url => ({ url })), save_annotations: saveAnnotations });
      return { remoteId: batchId, reply: parseReply(value, batchId) };
    },
    async status(batchId, signal) { return parseReply(await request('/v1/batches/' + encodeURIComponent(batchId), 'GET', undefined, signal), batchId); },
    async cancel(batchId) { await request('/v1/batches/' + encodeURIComponent(batchId) + '/cancel', 'POST'); },
    async annotation(relativeUrl, signal) {
      if (!/^\/v1\/batches\/[a-zA-Z0-9_-]+\/annotations\/[a-f0-9]+(?:\.jpg)?$/.test(relativeUrl)) throw new Error('Đường dẫn ảnh khoanh vùng không hợp lệ.');
      signal?.throwIfAborted();
      const deadline = AbortSignal.timeout(20_000);
      const requestSignal = signal ? AbortSignal.any([deadline, signal]) : deadline;
      const response = await abortable(fetch(settings.endpointUrl + relativeUrl, { headers: { Authorization: `Bearer ${settings.apiKey}` }, redirect: 'error', signal: requestSignal }), requestSignal);
      if (!response.ok) throw new Error('Không tải được ảnh khoanh vùng.');
      const bytes = Buffer.from(await abortable(response.arrayBuffer(), requestSignal));
      if (bytes.length > 8 * 1024 * 1024 || bytes[0] !== 0xff || bytes[1] !== 0xd8) throw new Error('Ảnh khoanh vùng không đúng định dạng JPEG/giới hạn dung lượng.');
      return bytes;
    },
  };
  if (settings.backendType === 'pod') return pod;

  async function nativeSubmit(input: unknown): Promise<string> {
    const response = await request('/run', 'POST', { input, policy: { executionTimeout: 1_800_000, ttl: 7_200_000 } });
    if (typeof response?.id !== 'string' || !response.id) throw new TransportError('RunPod không trả mã tác vụ.', 0, false, true);
    return response.id;
  }
  let infoJobId: string | null = null;
  return {
    async info(signal?: AbortSignal): Promise<ConnectionInfo> {
      // If polling is interrupted, keep using this same metadata job rather
      // than enqueueing a new info job every time the connection returns.
      let id = infoJobId;
      signal?.throwIfAborted();
      if (!id) {
        try { id = await nativeSubmit({ op: 'info' }); }
        catch (error) {
          // This operation only reads readiness; it carries no image workload.
          // It is safe to repeat if the network lost its initial job ID. Never
          // apply this exception to the inference POST below.
          if (error instanceof TransportError && error.retryable) {
            throw new TransportError(error.message, error.statusCode, true, false);
          }
          throw error;
        }
      }
      infoJobId = id;
      const started = Date.now();
      while (Date.now() - started < 180_000) {
        const value = await request('/status/' + encodeURIComponent(id), 'GET', undefined, signal);
        if (value.status === 'COMPLETED') {
          if (!value.output || typeof value.output.ready !== 'boolean' || !['real', 'mock'].includes(value.output.engine_mode)) throw new TransportError('Serverless worker chưa chạy đúng image của dự án.');
          infoJobId = null;
          return value.output;
        }
        if (['FAILED', 'CANCELLED', 'TIMED_OUT'].includes(value.status)) {
          infoJobId = null;
          throw new TransportError(workerFailure(value, id));
        }
        await delay(2000, signal);
      }
      throw new TransportError('Worker vẫn đang khởi động hoặc đang chờ trong hàng đợi.', 0, true);
    },
    async submit(batchId, urls, saveAnnotations) {
      const remoteId = await nativeSubmit({ op: 'infer', batch_id: batchId, images: urls.map(url => ({ url })), save_annotations: saveAnnotations });
      nativeIds.set(remoteId, batchId);
      return { remoteId };
    },
    async status(remoteId, signal) {
      const value = await request('/status/' + encodeURIComponent(remoteId), 'GET', undefined, signal);
      if (!['COMPLETED', 'FAILED', 'TIMED_OUT', 'CANCELLED', 'IN_QUEUE', 'IN_PROGRESS'].includes(value?.status)) {
        throw new TransportError('RunPod trả trạng thái tác vụ không hợp lệ; đã dừng chờ để tránh treo ứng dụng.');
      }
      if (value.status === 'COMPLETED') {
        return parseReply(value.output, nativeIds.get(remoteId) ?? value.output?.batch_id);
      }
      const progress = value.output && typeof value.output === 'object' ? value.output : {};
      return {
        batch_id: nativeIds.get(remoteId) ?? progress.batch_id ?? '',
        status: ['FAILED', 'TIMED_OUT', 'CANCELLED'].includes(value.status) ? 'failed' : value.status === 'IN_QUEUE' ? 'queued' : 'running',
        completed: Number.isInteger(progress.completed) && progress.completed >= 0 ? progress.completed : 0,
        total: Number.isInteger(progress.total) && progress.total >= 0 ? progress.total : 0,
        results: [], engine_mode: progress.engine_mode ?? '',
        model_version: progress.model_version ?? '', policy_version: progress.policy_version ?? '',
        error: ['FAILED', 'TIMED_OUT', 'CANCELLED'].includes(value.status) ? workerFailure(value, remoteId) : null,
      };
    },
    async cancel(remoteId) { await request('/cancel/' + encodeURIComponent(remoteId), 'POST'); },
  };
}
