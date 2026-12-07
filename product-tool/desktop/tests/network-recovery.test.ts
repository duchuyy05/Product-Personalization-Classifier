import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { basename, dirname, join, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import test, { type TestContext } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import type { BatchReply, Job, Settings } from '../shared/contracts.js';
import { openDatabase, type Database } from '../electron/database.js';
import { buildDataset, selectRows } from '../electron/csv.js';
import { JobManager } from '../electron/jobs.js';
import { createTransport, endpointFingerprint, TransportError } from '../electron/transport.js';
import type { JobDocument } from '../electron/types.js';

const a = 'https://example.test/a.png', b = 'https://example.test/b.png';
const settings: Settings = { endpointUrl: 'https://api.runpod.ai/v2/synthetic-recovery',
  backendType: 'serverless', apiKey: 'synthetic-only-key', batchSize: 2, saveAnnotations: false };
const fast = { pollMs: 0, initialRetryMs: 1, maxRetryMs: 3, pauseCheckMs: 1 };
const json = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status, headers: { 'content-type': 'application/json' } });
const info = { ready: true, engine_mode: 'mock', model_version: 'test-model', policy_version: 'test-policy' };
function reply(batchId: string, overrides: Partial<BatchReply> = {}): BatchReply {
  return { batch_id: batchId, status: 'completed', completed: 2, total: 2,
    engine_mode: 'mock', model_version: 'test-model', policy_version: 'test-policy',
    results: [{ image_url: a, status: 'ok', predicted_label: 'fixed' },
      { image_url: b, status: 'ok', predicted_label: 'personalized', human_face_detected: 'yes' }], ...overrides };
}
async function state(t: TestContext): Promise<Database> {
  const directory = await mkdtemp(join(tmpdir(), 'onef-recovery-test-'));
  const db = await openDatabase(join(directory, 'history.sqlite'));
  t.after(async () => {
    db.close();
    const target = resolve(directory);
    assert.equal(dirname(target).toLowerCase(), resolve(tmpdir()).toLowerCase());
    assert.ok(basename(target).startsWith('onef-recovery-test-'));
    await rm(target, { recursive: true, force: true });
  });
  return db;
}
function fixture(db: Database, batch = true): JobDocument {
  const dataset = buildDataset(Buffer.from(`Ref,art\n001,${a}\n002,${b}\n`), 'recovery.csv');
  db.putDataset(dataset);
  const input = { datasetId: dataset.id, mapping: { designColumn: 'art', thumbnailColumn: null },
    selection: { startRow: null, endRow: null, filters: [] } };
  const document: JobDocument = {
    job: { id: 'recovery-job', fileName: dataset.fileName, datasetId: dataset.id, status: 'paused',
      createdAt: new Date().toISOString(), updatedAt: new Date().toISOString(), totalRows: 2, selectedRows: 2,
      completedRows: 0, totalImages: 2, completedImages: 0, failedImages: 0, lastSourceRow: null,
      error: null, outputPath: null, engineMode: 'mock' },
    input, rows: selectRows(dataset, input), endpointFingerprint: endpointFingerprint(settings),
    modelVersion: 'test-model', policyVersion: 'test-policy', saveAnnotations: false, batchSize: 2,
  };
  db.putJob(document);
  if (batch) db.putBatch({ id: 'client-batch', jobId: document.job.id, urls: [a, b], remoteId: 'remote-job', status: 'running' });
  return document;
}
async function settled(manager: JobManager) {
  const deadline = Date.now() + 4000;
  while (manager.hasActiveJob() && Date.now() < deadline) await sleep(2);
  assert.equal(manager.hasActiveJob(), false, 'job should become idle');
}

test('known Serverless batch reconnects after more than four failures without submitting an info or inference job', async t => {
  const db = await state(t), doc = fixture(db);
  let reads = 0, posts = 0;
  t.mock.method(globalThis, 'fetch', async (url: string | URL | Request, init?: RequestInit) => {
    if (init?.method === 'POST') { posts++; throw new Error('No POST should be needed for a known batch'); }
    assert.ok(String(url).endsWith('/status/remote-job'));
    reads++;
    if (reads <= 7) throw new Error('Wi-Fi offline');
    return json({ status: 'COMPLETED', output: reply('client-batch') });
  });
  const updates: Job[] = [];
  const manager = new JobManager(db, () => settings, job => updates.push({ ...job }), undefined, fast);
  await manager.resume(doc.job.id);
  await settled(manager);
  const result = db.getJob(doc.job.id).job;
  assert.equal(result.status, 'completed');
  assert.equal(result.completedImages, 2);
  assert.equal(result.error, null);
  assert.equal(reads, 8);
  assert.equal(posts, 0);
  assert.ok(updates.some(job => job.status === 'running' && job.error?.includes('Đang chờ mạng')));
  assert.ok(db.getLogs(doc.job.id).some(log => log.message.includes('Đã kết nối lại')));
});

test('user can pause during an offline wait and resume the same saved remote batch', async t => {
  const db = await state(t), doc = fixture(db);
  let offline = true, reads = 0;
  t.mock.method(globalThis, 'fetch', async (_url: unknown, init?: RequestInit) => {
    assert.notEqual(init?.method, 'POST'); reads++;
    if (offline) throw new Error('Offline');
    return json({ status: 'COMPLETED', output: reply('client-batch') });
  });
  let manager: JobManager, pauseRequested = false;
  manager = new JobManager(db, () => settings, job => {
    if (!pauseRequested && job.error?.includes('Đang chờ mạng')) {
      pauseRequested = true;
      queueMicrotask(() => manager.pause(doc.job.id));
    }
  }, undefined, fast);
  await manager.resume(doc.job.id);
  await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'paused');
  assert.equal(db.getBatches(doc.job.id)[0].remoteId, 'remote-job');
  assert.equal(db.getResults(doc.job.id).size, 0);
  offline = false;
  await manager.resume(doc.job.id);
  await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
  assert.equal(reads, 2);
});

test('expired native result pauses without replaying POST, then requires explicit approval to resubmit', async t => {
  const db = await state(t), doc = fixture(db);
  let mode: 'expired' | 'approved' = 'expired', posts = 0;
  t.mock.method(globalThis, 'fetch', async (url: string | URL | Request, init?: RequestInit) => {
    const path = String(url);
    if (mode === 'expired') {
      assert.notEqual(init?.method, 'POST');
      return json({ error: 'not found' }, 404);
    }
    if (path.endsWith('/run')) {
      posts++;
      const input = JSON.parse(String(init?.body)).input;
      return json({ id: input.op === 'info' ? 'metadata' : 'replayed' });
    }
    if (path.endsWith('/status/metadata')) return json({ status: 'COMPLETED', output: info });
    if (path.endsWith('/status/replayed')) return json({ status: 'COMPLETED', output: reply('client-batch') });
    throw new Error('Unexpected URL');
  });
  const manager = new JobManager(db, () => settings, () => undefined, undefined, fast);
  await manager.resume(doc.job.id);
  await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'paused');
  assert.match(db.getJob(doc.job.id).job.error ?? '', /hết hạn/);
  assert.equal(db.getBatches(doc.job.id)[0].status, 'result_expired');
  assert.equal(manager.uncertainSubmission(doc.job.id), true);
  assert.equal(posts, 0);
  await assert.rejects(manager.resume(doc.job.id), /xác nhận/);
  mode = 'approved';
  await manager.resume(doc.job.id, true);
  await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
  assert.equal(posts, 2, 'one metadata job and one explicitly approved inference job');
});

test('an ambiguous inference POST never auto-retries after a lost response', async t => {
  const db = await state(t), doc = fixture(db, false);
  let inferencePosts = 0;
  t.mock.method(globalThis, 'fetch', async (url: string | URL | Request, init?: RequestInit) => {
    if (String(url).endsWith('/run')) {
      const input = JSON.parse(String(init?.body)).input;
      if (input.op === 'info') return json({ id: 'metadata' });
      inferencePosts++;
      throw new Error('Connection lost after POST');
    }
    return json({ status: 'COMPLETED', output: info });
  });
  const manager = new JobManager(db, () => settings, () => undefined, undefined, fast);
  await manager.resume(doc.job.id);
  await settled(manager);
  assert.equal(inferencePosts, 1);
  assert.equal(db.getJob(doc.job.id).job.status, 'paused');
  assert.equal(db.getBatches(doc.job.id)[0].status, 'submission_unknown');
  assert.equal(manager.uncertainSubmission(doc.job.id), true);
  await assert.rejects(manager.resume(doc.job.id), /xác nhận/);
  assert.equal(inferencePosts, 1);
});

test('initial readiness reconnects automatically even if the read-only info POST lost its ID', async t => {
  const db = await state(t), doc = fixture(db, false);
  let metadataPosts = 0, inferencePosts = 0, batchId = '';
  t.mock.method(globalThis, 'fetch', async (url: string | URL | Request, init?: RequestInit) => {
    if (String(url).endsWith('/run')) {
      const input = JSON.parse(String(init?.body)).input;
      if (input.op === 'info') {
        metadataPosts++;
        if (metadataPosts <= 2) throw new Error('Initial Wi-Fi offline');
        return json({ id: 'metadata' });
      }
      inferencePosts++; batchId = input.batch_id;
      return json({ id: 'inference' });
    }
    if (String(url).endsWith('/status/metadata')) return json({ status: 'COMPLETED', output: info });
    return json({ status: 'COMPLETED', output: reply(batchId) });
  });
  const manager = new JobManager(db, () => settings, () => undefined, undefined, fast);
  await manager.resume(doc.job.id);
  await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
  assert.equal(metadataPosts, 3);
  assert.equal(inferencePosts, 1);
});

test('network failure while reading a response body is recoverable, but auth/protocol errors are not', async t => {
  const transport = createTransport(settings);
  t.mock.method(globalThis, 'fetch', async () => ({ text: async () => { throw new Error('stream reset'); } }) as unknown as Response);
  await assert.rejects(transport.status('remote-job'), error => error instanceof TransportError && error.retryable && !error.submissionUncertain);
  await assert.rejects(transport.submit('client-batch', [a], false), error => error instanceof TransportError && error.retryable && error.submissionUncertain);
  t.mock.method(globalThis, 'fetch', async () => json({ detail: 'denied' }, 401));
  await assert.rejects(transport.status('remote-job'), error => error instanceof TransportError && !error.retryable && error.statusCode === 401);
  t.mock.method(globalThis, 'fetch', async () => json({ status: 'COMPLETED', output: { broken: true } }));
  await assert.rejects(transport.status('remote-job'), error => error instanceof TransportError && !error.retryable);
});

test('a transient non-JSON gateway response can be retried safely for status reads', async t => {
  const transport = createTransport(settings);
  t.mock.method(globalThis, 'fetch', async () => new Response('<html>gateway unavailable</html>', { status: 503 }));
  await assert.rejects(transport.status('remote-job'), error => error instanceof TransportError && error.retryable && error.statusCode === 503 && !error.submissionUncertain);
  await assert.rejects(transport.submit('client-batch', [a], false), error => error instanceof TransportError && error.retryable && error.submissionUncertain);
});

test('native metadata polling reuses its job ID after a connection interruption', async t => {
  const transport = createTransport(settings);
  let submits = 0, reads = 0;
  t.mock.method(globalThis, 'fetch', async (url: string | URL | Request) => {
    if (String(url).endsWith('/run')) { submits++; return json({ id: 'metadata' }); }
    reads++;
    if (reads === 1) throw new Error('Wi-Fi changed');
    return json({ status: 'COMPLETED', output: info });
  });
  await assert.rejects(transport.info(), error => error instanceof TransportError && error.retryable);
  assert.equal((await transport.info()).ready, true);
  assert.equal(submits, 1);
  assert.equal(reads, 2);
});

test('restart preserves saved results and does not poll or resend a fully saved batch with stale running metadata', async t => {
  const directory = await mkdtemp(join(tmpdir(), 'onef-recovery-test-'));
  const file = join(directory, 'history.sqlite');
  let db = await openDatabase(file);
  t.after(async () => {
    db.close();
    const target = resolve(directory);
    assert.equal(dirname(target).toLowerCase(), resolve(tmpdir()).toLowerCase());
    assert.ok(basename(target).startsWith('onef-recovery-test-'));
    await rm(target, { recursive: true, force: true });
  });
  const doc = fixture(db, false);
  const saved = reply('saved-batch').results[0];
  db.putResults(doc.job.id, [saved]);
  db.putBatch({ id: 'saved-batch', jobId: doc.job.id, urls: [a], remoteId: 'old-remote', status: 'running' });
  // A process can close after results persist and before batch metadata persists.
  doc.job.status = 'running'; doc.job.completedRows = 1; doc.job.completedImages = 1;
  db.putJob(doc); db.close(); db = await openDatabase(file);
  let oldReads = 0, inferencePosts = 0, pendingBatch = '';
  t.mock.method(globalThis, 'fetch', async (url: string | URL | Request, init?: RequestInit) => {
    const path = String(url);
    if (path.endsWith('/status/old-remote')) {
      oldReads++;
      return json({ error: 'Old remote result expired' }, 404);
    }
    if (path.endsWith('/run')) {
      const input = JSON.parse(String(init?.body)).input;
      if (input.op === 'info') return json({ id: 'metadata' });
      inferencePosts++; pendingBatch = input.batch_id;
      assert.deepEqual(input.images, [{ url: b }], 'never resubmit the saved image');
      return json({ id: 'new-remote' });
    }
    if (path.endsWith('/status/metadata')) return json({ status: 'COMPLETED', output: info });
    assert.ok(path.endsWith('/status/new-remote'));
    return json({ status: 'COMPLETED', output: reply(pendingBatch, { results: [reply(pendingBatch).results[1]], total: 1, completed: 1 }) });
  });
  const manager = new JobManager(db, () => settings, () => undefined, undefined, fast);
  assert.equal(db.getJob(doc.job.id).job.status, 'paused');
  assert.deepEqual(db.getResults(doc.job.id).get(a), saved);
  await manager.resume(doc.job.id);
  await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
  assert.equal(db.getJob(doc.job.id).job.completedRows, 2);
  assert.equal(oldReads, 0);
  assert.equal(inferencePosts, 1);
  assert.deepEqual(db.getResults(doc.job.id).get(a), saved);
});

test('previously completed results survive offline polling and only the pending batch is received', async t => {
  const db = await state(t), doc = fixture(db, false);
  const saved = reply('saved').results[0];
  db.putResults(doc.job.id, [saved]);
  db.putBatch({ id: 'saved', jobId: doc.job.id, urls: [a], remoteId: 'saved-remote', status: 'completed' });
  db.putBatch({ id: 'pending', jobId: doc.job.id, urls: [b], remoteId: 'pending-remote', status: 'running' });
  let reads = 0;
  t.mock.method(globalThis, 'fetch', async (url: string | URL | Request, init?: RequestInit) => {
    assert.notEqual(init?.method, 'POST');
    assert.ok(String(url).endsWith('/status/pending-remote'));
    if (++reads <= 7) throw new Error('Offline with earlier results saved');
    return json({ status: 'COMPLETED', output: reply('pending', { results: [reply('pending').results[1]], total: 1, completed: 1 }) });
  });
  let exportedWhileOffline = false;
  let manager: JobManager;
  manager = new JobManager(db, () => settings, job => {
    if (!exportedWhileOffline && job.error?.includes('Đang chờ mạng')) {
      const preview = manager.detail(doc.job.id).preview;
      assert.equal(preview[0].predicted_label, 'fixed');
      assert.equal(preview[1].predicted_label, '');
      exportedWhileOffline = true;
    }
  }, undefined, fast);
  await manager.resume(doc.job.id);
  await settled(manager);
  assert.equal(exportedWhileOffline, true);
  assert.equal(reads, 8);
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
  assert.deepEqual(db.getResults(doc.job.id).get(a), saved);
  assert.equal(db.getResults(doc.job.id).size, 2);
});

test('a job whose results are all saved can finish without any network or resubmission confirmation', async t => {
  const db = await state(t), doc = fixture(db);
  db.putResults(doc.job.id, reply('client-batch').results);
  const batch = db.getBatches(doc.job.id)[0];
  batch.status = 'result_expired'; db.putBatch(batch);
  let calls = 0;
  t.mock.method(globalThis, 'fetch', async () => { calls++; throw new Error('Network is still offline'); });
  const manager = new JobManager(db, () => settings, () => undefined, undefined, fast);
  assert.equal(manager.uncertainSubmission(doc.job.id), false);
  await manager.resume(doc.job.id);
  await settled(manager);
  assert.equal(calls, 0);
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
  assert.equal(db.getJob(doc.job.id).job.completedRows, 2);
  assert.equal(db.getBatches(doc.job.id)[0].status, 'completed');
});

test('pause stops a healthy but permanently IN_PROGRESS batch, then resumes the same remote ID', async t => {
  const db = await state(t), doc = fixture(db);
  let completed = false, reads = 0;
  t.mock.method(globalThis, 'fetch', async (_url: unknown, init?: RequestInit) => {
    assert.notEqual(init?.method, 'POST'); reads++;
    return json(completed ? { status: 'COMPLETED', output: reply('client-batch') }
      : { status: 'IN_PROGRESS', output: { completed: 0, total: 2 } });
  });
  const manager = new JobManager(db, () => settings, () => undefined, undefined, fast);
  await manager.resume(doc.job.id);
  while (!reads) await sleep(2);
  manager.pause(doc.job.id);
  await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'paused');
  assert.equal(db.getBatches(doc.job.id)[0].remoteId, 'remote-job');
  completed = true;
  await manager.resume(doc.job.id); await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
});

for (const blocked of ['fetch', 'body'] as const) test(`pause interrupts a stuck ${blocked} without waiting for request timeout`, async t => {
  const db = await state(t), doc = fixture(db);
  let started = false, complete = false;
  t.mock.method(globalThis, 'fetch', async (_url: unknown, init?: RequestInit) => {
    assert.notEqual(init?.method, 'POST'); started = true;
    if (complete) return json({ status: 'COMPLETED', output: reply('client-batch') });
    if (blocked === 'fetch') return new Promise<Response>(() => undefined);
    return { text: () => new Promise<string>(() => undefined) } as unknown as Response;
  });
  const manager = new JobManager(db, () => settings, () => undefined, undefined, fast);
  await manager.resume(doc.job.id);
  while (!started) await sleep(2);
  const before = Date.now(); manager.pause(doc.job.id); await settled(manager);
  assert.ok(Date.now() - before < 1000, 'pause must not wait for the 25-second network deadline');
  assert.equal(db.getJob(doc.job.id).job.status, 'paused');
  assert.equal(db.getBatches(doc.job.id)[0].remoteId, 'remote-job');
  complete = true; await manager.resume(doc.job.id); await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
});

test('pause during submission saves the returned native ID before stopping and never replays POST', async t => {
  const db = await state(t), doc = fixture(db, false);
  let submitted = false, posts = 0;
  let release!: (value: Response) => void;
  t.mock.method(globalThis, 'fetch', async (url: string | URL | Request, init?: RequestInit) => {
    if (String(url).endsWith('/run')) {
      const input = JSON.parse(String(init?.body)).input;
      if (input.op === 'info') return json({ id: 'metadata' });
      posts++; submitted = true;
      return new Promise<Response>(resolve => { release = resolve; });
    }
    if (String(url).endsWith('/status/metadata')) return json({ status: 'COMPLETED', output: info });
    const batch = db.getBatches(doc.job.id)[0];
    return json({ status: 'COMPLETED', output: reply(batch.id) });
  });
  const manager = new JobManager(db, () => settings, () => undefined, undefined, fast);
  await manager.resume(doc.job.id);
  while (!submitted) await sleep(2);
  manager.pause(doc.job.id); release(json({ id: 'accepted-native-id' })); await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'paused');
  assert.equal(db.getBatches(doc.job.id)[0].remoteId, 'accepted-native-id');
  assert.equal(manager.uncertainSubmission(doc.job.id), false);
  await manager.resume(doc.job.id); await settled(manager);
  assert.equal(posts, 1);
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
});

test('a stagnant batch pauses with diagnostics instead of waiting forever; resume polls it again', async t => {
  const db = await state(t), doc = fixture(db);
  let finished = false;
  t.mock.method(globalThis, 'fetch', async (_url: unknown, init?: RequestInit) => {
    assert.notEqual(init?.method, 'POST');
    return json(finished ? { status: 'COMPLETED', output: reply('client-batch') }
      : { status: 'IN_PROGRESS', output: { completed: 1, total: 2 } });
  });
  const manager = new JobManager(db, () => settings, () => undefined, undefined,
    { ...fast, pollMs: 5, maxNoProgressMs: 30, statusLogMs: 10 });
  await manager.resume(doc.job.id); await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'paused');
  assert.match(db.getJob(doc.job.id).job.error ?? '', /chưa có tiến độ mới/);
  assert.ok(db.getLogs(doc.job.id).some(log => log.message.includes('remote-job') && log.message.includes('1/2 ảnh')));
  finished = true; await manager.resume(doc.job.id); await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
});

test('persistent offline polling eventually pauses and retains the native ID', async t => {
  const db = await state(t), doc = fixture(db);
  t.mock.method(globalThis, 'fetch', async () => { throw new Error('Offline'); });
  const manager = new JobManager(db, () => settings, () => undefined, undefined, { ...fast, maxOfflineMs: 20 });
  await manager.resume(doc.job.id); await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'paused');
  assert.match(db.getJob(doc.job.id).job.error ?? '', /Mất kết nối quá lâu/);
  assert.equal(db.getBatches(doc.job.id)[0].remoteId, 'remote-job');
});

test('unknown native states are protocol errors and cannot silently become running forever', async t => {
  t.mock.method(globalThis, 'fetch', async () => json({ status: 'MALFORMED' }));
  await assert.rejects(createTransport(settings).status('remote-job'), /trạng thái tác vụ không hợp lệ/);
});

test('regular image progress resets the stall timer instead of pausing a working batch', async t => {
  const db = await state(t), doc = fixture(db);
  let reads = 0;
  t.mock.method(globalThis, 'fetch', async () => {
    reads++;
    return json(reads >= 8 ? { status: 'COMPLETED', output: reply('client-batch') }
      : { status: 'IN_PROGRESS', output: { completed: Math.floor(reads / 2), total: 5 } });
  });
  const manager = new JobManager(db, () => settings, () => undefined, undefined,
    { ...fast, pollMs: 30, maxNoProgressMs: 100 });
  await manager.resume(doc.job.id); await settled(manager);
  assert.equal(reads, 8);
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
});

test('pause also interrupts readiness polling without submitting inference', async t => {
  const db = await state(t), doc = fixture(db, false);
  let metadataReads = 0, inferencePosts = 0;
  t.mock.method(globalThis, 'fetch', async (url: string | URL | Request, init?: RequestInit) => {
    if (String(url).endsWith('/run')) {
      const input = JSON.parse(String(init?.body)).input;
      if (input.op !== 'info') inferencePosts++;
      return json({ id: 'metadata' });
    }
    metadataReads++;
    return new Promise<Response>(() => undefined);
  });
  const manager = new JobManager(db, () => settings, () => undefined, undefined, fast);
  await manager.resume(doc.job.id);
  while (!metadataReads) await sleep(2);
  manager.pause(doc.job.id); await settled(manager);
  assert.equal(db.getJob(doc.job.id).job.status, 'paused');
  assert.equal(inferencePosts, 0);
});

for (const status of ['IN_QUEUE', 'IN_PROGRESS']) test(`${status} without new progress shows a warning before auto-pause and clears it when progress returns`, async t => {
  const db = await state(t), doc = fixture(db);
  let finish = false;
  t.mock.method(globalThis, 'fetch', async (_url: unknown, init?: RequestInit) => {
    assert.notEqual(init?.method, 'POST');
    return json(finish ? { status: 'COMPLETED', output: reply('client-batch') }
      : { status, output: { completed: 0, total: 2 } });
  });
  const updates: Job[] = [];
  const manager = new JobManager(db, () => settings, job => {
    updates.push({ ...job });
    if (job.error?.includes('[WAITING_PROGRESS]')) finish = true;
  }, undefined, { ...fast, pollMs: 5, stallWarningMs: 15, statusLogMs: 10, maxNoProgressMs: 1000 });
  await manager.resume(doc.job.id); await settled(manager);
  const warning = updates.find(job => job.error?.includes('[WAITING_PROGRESS]'));
  assert.equal(warning?.status, 'running');
  assert.ok(warning?.error?.includes(status));
  assert.ok(warning?.error?.includes('remote-job'));
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
  assert.equal(db.getJob(doc.job.id).job.error, null);
  assert.ok(db.getLogs(doc.job.id).some(log => log.message.includes('[WAITING_PROGRESS]')));
});

test('network retry and fatal HTTP errors persist their cause, remote ID and saved source-row progress', async t => {
  const db = await state(t), doc = fixture(db);
  db.putResults(doc.job.id, [reply('client-batch').results[0]]);
  doc.job.completedImages = 1; doc.job.completedRows = 1; doc.job.lastSourceRow = 1; db.putJob(doc);
  let reads = 0;
  t.mock.method(globalThis, 'fetch', async () => ++reads === 1
    ? json({ error: `upstream overloaded ${settings.apiKey}` }, 503)
    : json({ error: 'Access denied' }, 401));
  const manager = new JobManager(db, () => settings, () => undefined, undefined, fast);
  await manager.resume(doc.job.id); await settled(manager);
  const job = db.getJob(doc.job.id).job, logs = db.getLogs(doc.job.id).map(log => log.message).join('\n');
  assert.equal(job.status, 'failed');
  assert.match(job.error!, /HTTP 401/);
  assert.match(job.error!, /remote-job/);
  assert.match(logs, /HTTP 503/);
  assert.match(logs, /upstream overloaded/);
  assert.match(logs, /dòng nguồn gần nhất: 1/);
  assert.match(logs, /\[JOB_STOPPED\]/);
  assert.ok(!logs.includes(settings.apiKey));
  assert.equal(db.getResults(doc.job.id).size, 1);
});

test('a stalled warning clears after partial progress even before the batch completes', async t => {
  const db = await state(t), doc = fixture(db);
  let sawWarning = false, partialRead = false, clearedWhileRunning = false;
  t.mock.method(globalThis, 'fetch', async () => {
    if (!sawWarning) return json({ status: 'IN_PROGRESS', output: { completed: 0, total: 2 } });
    if (!partialRead) { partialRead = true; return json({ status: 'IN_PROGRESS', output: { completed: 1, total: 2 } }); }
    return json({ status: 'COMPLETED', output: reply('client-batch') });
  });
  const manager = new JobManager(db, () => settings, job => {
    if (job.error?.includes('[WAITING_PROGRESS]')) sawWarning = true;
    if (sawWarning && partialRead && job.status === 'running' && job.error === null) clearedWhileRunning = true;
  }, undefined, { ...fast, pollMs: 5, stallWarningMs: 15, maxNoProgressMs: 1000 });
  await manager.resume(doc.job.id); await settled(manager);
  assert.equal(clearedWhileRunning, true);
  assert.ok(db.getLogs(doc.job.id).some(log => log.message.includes('[PROGRESS_RESUMED]')));
  assert.equal(db.getJob(doc.job.id).job.status, 'completed');
});

for (const status of ['FAILED', 'TIMED_OUT', 'CANCELLED']) test(`RunPod ${status} preserves the actual worker error and redacts keys`, async t => {
  const db = await state(t), doc = fixture(db);
  t.mock.method(globalThis, 'fetch', async () => json({ status, error: {
    error_type: 'RuntimeError', error_message: `CUDA out of memory; Bearer ${settings.apiKey}; hf_SecretToken123`,
  } }));
  const manager = new JobManager(db, () => settings, () => undefined, undefined, fast);
  await manager.resume(doc.job.id); await settled(manager);
  const job = db.getJob(doc.job.id).job, log = db.getLogs(doc.job.id).map(item => item.message).join('\n');
  assert.equal(job.status, 'failed');
  assert.ok(job.error!.includes(`[RUNPOD_${status}]`));
  assert.match(job.error!, /CUDA out of memory/);
  assert.match(job.error!, /remote-job/);
  assert.ok(!log.includes(settings.apiKey));
  assert.ok(!log.includes('hf_SecretToken123'));
});

test('an unsuccessful Resume is visible and saved without touching the remote worker', async t => {
  const db = await state(t), doc = fixture(db);
  let calls = 0;
  t.mock.method(globalThis, 'fetch', async () => { calls++; throw new Error('No network request expected'); });
  const manager = new JobManager(db, () => ({ ...settings, endpointUrl: settings.endpointUrl + '-changed' }), () => undefined);
  await assert.rejects(manager.resume(doc.job.id), /Endpoint đã thay đổi/);
  const job = db.getJob(doc.job.id).job;
  assert.equal(job.status, 'paused');
  assert.match(job.error!, /\[RESUME_BLOCKED\]/);
  assert.ok(db.getLogs(doc.job.id).some(log => log.message.includes('[RESUME_BLOCKED]') && log.message.includes('remote-job')));
  assert.equal(calls, 0);
});

test('declining resubmission leaves a persisted explanation instead of silently doing nothing', async t => {
  const db = await state(t), doc = fixture(db);
  const batch = db.getBatches(doc.job.id)[0]; batch.status = 'result_expired'; db.putBatch(batch);
  const manager = new JobManager(db, () => settings, () => undefined);
  assert.equal(manager.keepPaused(doc.job.id).status, 'paused');
  assert.ok(db.getLogs(doc.job.id).some(log => log.message.includes('[RESUME_DEFERRED]')));
  assert.equal(db.getBatches(doc.job.id)[0].remoteId, 'remote-job');
});

test('network diagnostics distinguish a DNS failure from a worker failure', async t => {
  t.mock.method(globalThis, 'fetch', async () => { throw new TypeError('fetch failed', { cause: { code: 'ENOTFOUND' } }); });
  await assert.rejects(createTransport(settings).status('remote-job'), error => error instanceof TransportError
    && error.retryable && error.message.includes('[ENOTFOUND]'));
});

test('Pod worker failure details are sanitized before being persisted', async t => {
  t.mock.method(globalThis, 'fetch', async () => json(reply('client-batch', {
    status: 'failed', error: `Worker stopped; Bearer ${settings.apiKey}`, results: [],
  })));
  const result = await createTransport({ ...settings, backendType: 'pod', endpointUrl: 'http://127.0.0.1:8123' }).status('client-batch');
  assert.match(result.error!, /Worker stopped/);
  assert.ok(!result.error!.includes(settings.apiKey));
});
