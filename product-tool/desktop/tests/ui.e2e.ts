/** Isolated desktop acceptance test: local HTTP only, no RunPod or user profile. */
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { mkdir, mkdtemp, readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { join, resolve } from 'node:path';
import { _electron, type ElectronApplication } from 'playwright-core';
import Papa from 'papaparse';
import { OUTPUT_COLUMNS } from '../shared/contracts.js';

const require = createRequire(import.meta.url);
const desktop = fileURLToPath(new URL('..', import.meta.url));
const testRoot = join(desktop, '.test-cache');
await mkdir(testRoot, { recursive: true });
const temporary = await mkdtemp(join(testRoot, 'ui-'));
const profile = join(temporary, 'profile');
const inputPath = join(temporary, 'input.csv');
const outputPath = join(temporary, 'output.csv');
const artifacts = join(desktop, 'tests', 'artifacts');
await mkdir(profile, { recursive: true });
await mkdir(artifacts, { recursive: true });
const columns = ['provider', 'title', 'thumbnail', 'designs'];
const records = [
  ['Alpha', 'One', '', 'https://example.com/one.png'],
  ['Alpha', 'Two, with comma', '', 'https://example.com/two.png'],
  ['Beta', 'Three', '', 'https://example.com/three.png'],
  ['Alpha', 'Four', '', 'https://example.com/four.png'],
  ['Beta', 'Five', '', 'https://example.com/five.png'],
];
const source = Papa.unparse({ fields: columns, data: records });
await writeFile(inputPath, source, 'utf8');
let app: ElectronApplication | undefined;
let infoCalls = 0, postCalls = 0, polls = 0;
let failNextBatch = false;
const submittedUrls: string[] = [];
let batch: Record<string, unknown> | undefined;
const info = { service: 'product-personalizer', api_version: '1', ready: true, engine_mode: 'mock',
  model_version: 'ui-test-model', policy_version: 'ui-test-policy', message: 'Local test only.' };
const server = createServer(async (request, response) => {
  response.setHeader('content-type', 'application/json');
  if (request.headers.authorization !== 'Bearer ui-test-token') {
    response.writeHead(403); response.end(JSON.stringify({ error: 'Local test authentication' })); return;
  }
  if (request.url === '/v1/info') { infoCalls++; response.end(JSON.stringify(info)); return; }
  if (request.url === '/v1/batches' && request.method === 'POST') {
    postCalls++;
    let text = ''; for await (const chunk of request) text += chunk.toString();
    const body = JSON.parse(text);
    submittedUrls.push(...body.images.map((image: { url: string }) => image.url));
    batch = { batch_id: body.batch_id, status: 'completed', completed: body.images.length, total: body.images.length,
      engine_mode: 'mock', model_version: info.model_version, policy_version: info.policy_version,
      results: body.images.map((image: { url: string }, index: number) => index === 0 ? {
        image_url: image.url, status: 'ok', predicted_label: 'personalized', text_detected: 'yes', detected_text: 'Emma',
        personal_name_detected: 'yes', detected_names: ['Emma'], eligible_names: ['Emma'], human_face_detected: 'no',
        signature_detected: 'no', ai_face_detected: 'no', religious_art_detected: 'no', note: 'MOCK TEST ONLY',
      } : { image_url: image.url, status: 'download_error', note: 'MOCK TEST ONLY: HTTP 404' }),
    };
    if (failNextBatch) batch = { ...batch, status: 'failed', results: [], completed: 0, error: 'CUDA out of memory (simulated UI test)' };
    response.end(JSON.stringify({ ...batch, status: 'running', completed: 0, results: [] })); return;
  }
  if (request.url?.startsWith('/v1/batches/') && request.method === 'GET') {
    polls++;
    if (polls === 1) { request.socket.destroy(); return; }
    response.end(JSON.stringify(batch)); return;
  }
  response.writeHead(404); response.end(JSON.stringify({ error: 'Unknown local test route' }));
});
await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
const address = server.address(); assert.ok(address && typeof address !== 'string');
const endpoint = `http://127.0.0.1:${address.port}`;
const { ELECTRON_RUN_AS_NODE: _node, ...environment } = process.env;

async function launch() {
  app = await _electron.launch({ executablePath: require('electron') as string, args: ['.'], cwd: desktop,
    env: { ...environment, PRODUCT_TOOL_TEST_USER_DATA: profile, VITE_DEV_SERVER_URL: '' }, timeout: 30_000 });
  const runtime = await app.evaluate(({ app: runtimeApp }) => runtimeApp.getPath('userData'));
  assert.equal(resolve(runtime).toLowerCase(), resolve(profile).toLowerCase());
  await app.evaluate(({ BrowserWindow, dialog }, paths) => {
    for (const window of BrowserWindow.getAllWindows()) window.webContents.setBackgroundThrottling(false);
    dialog.showOpenDialog = async () => ({ canceled: false, filePaths: [paths.inputPath] });
    dialog.showSaveDialog = async () => ({ canceled: false, filePath: paths.outputPath });
  }, { inputPath, outputPath });
  const page = await app.firstWindow(); page.setDefaultTimeout(15_000);
  await page.getByRole('heading', { name: 'Xử lý CSV', exact: true }).waitFor();
  return page;
}

try {
  let page = await launch();
  assert.equal(infoCalls, 0, 'Opening the app must not wake any GPU worker');
  await page.evaluate(() => { localStorage.setItem('product-studio.theme', 'light'); });
  await page.reload();
  await page.getByRole('heading', { name: 'Xử lý CSV', exact: true }).waitFor();
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
  await page.screenshot({ path: join(artifacts, 'desktop-020-light.png'), fullPage: true });
  await page.getByRole('button', { name: 'Chế độ tối', exact: true }).click();
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
  await page.screenshot({ path: join(artifacts, 'desktop-020-dark.png'), fullPage: true });

  await page.getByRole('button', { name: 'Kiểm tra kết nối', exact: true }).click();
  await page.getByLabel('Endpoint URL', { exact: true }).fill(endpoint);
  await page.locator('input[type="password"]').fill('ui-test-token');
  await page.locator('.batch-field input').fill('2');
  await page.getByRole('button', { name: 'Lưu & kiểm tra kết nối', exact: true }).click();
  await page.getByText('Đã kết nối chế độ mô phỏng.', { exact: false }).waitFor();
  await page.getByRole('navigation').getByRole('button', { name: 'Xử lý CSV', exact: true }).click();
  await page.getByRole('button', { name: /Chọn file CSV/ }).click();
  await page.locator('.selected-file').waitFor();
  const start = page.getByRole('button', { name: /Bắt đầu xử lý/ });
  assert.equal(await start.isDisabled(), true);
  await page.getByRole('radio', { name: /Khoảng dòng/ }).check();
  await page.getByLabel('Từ dòng', { exact: true }).fill('2');
  await page.getByLabel('Đến dòng', { exact: true }).fill('4');
  await page.getByRole('button', { name: 'Thêm điều kiện', exact: true }).click();
  await page.getByLabel('Cột bộ lọc 1', { exact: true }).selectOption('provider');
  await page.getByLabel('Điều kiện bộ lọc 1', { exact: true }).selectOption('equals');
  await page.getByLabel('Giá trị bộ lọc 1', { exact: true }).fill('Alpha');
  await page.getByRole('button', { name: 'Xem trước', exact: true }).click();
  await page.locator('.preview-stats').waitFor();
  assert.equal(await start.isEnabled(), true);
  await page.screenshot({ path: join(artifacts, 'desktop-020-selection-dark.png'), fullPage: true });
  await start.click();
  await page.locator('.job-card .status-completed').waitFor({ timeout: 45_000 });
  assert.equal(postCalls, 1, 'A network drop during polling must not resubmit inference');
  assert.ok(polls >= 2, 'Polling must automatically recover without clicking Resume');
  const jobs = await page.evaluate(() => window.productTool.listJobs());
  assert.equal(jobs[0].completedRows, 2);
  assert.equal(jobs[0].completedImages, 2);
  assert.equal(jobs[0].failedImages, 1);
  await page.locator('.job-actions').getByRole('button', { name: 'Xuất CSV', exact: true }).click();
  await page.getByRole('status').filter({ hasText: 'Đã xuất CSV:' }).waitFor();
  const exported = Papa.parse<string[]>((await readFile(outputPath, 'utf8')).replace(/^\uFEFF/, ''), { skipEmptyLines: true }).data;
  assert.deepEqual(exported[0], ['source_row_id', ...columns, ...OUTPUT_COLUMNS]);
  assert.deepEqual(exported.slice(1).map(row => row[0]), ['1', '2', '3', '4', '5']);
  for (let index = 0; index < records.length; index++) assert.deepEqual(exported[index + 1].slice(1, columns.length + 1), records[index]);
  assert.equal(await readFile(inputPath, 'utf8'), source);
  await page.screenshot({ path: join(artifacts, 'desktop-020-completed-dark.png'), fullPage: true });

  // Exercise an asynchronous worker failure on the actual UI, then a blocked
  // Resume. Both must be visible without relying on a renderer-wide exception.
  failNextBatch = true;
  await start.click();
  await page.locator('.job-card .status-failed').waitFor();
  await page.locator('.job-error').getByText('Xử lý bị gián đoạn', { exact: true }).waitFor();
  await page.locator('.job-error').getByText(/CUDA out of memory/).waitFor();
  await page.locator('.log-view').getByText(/\[JOB_STOPPED\]/).waitFor();
  const failedJob = (await page.evaluate(() => window.productTool.listJobs())).find(job => job.status === 'failed');
  assert.ok(failedJob);
  const requestsBeforeBlockedResume = postCalls;
  await page.evaluate(async () => {
    const saved = await window.productTool.getSettings();
    await window.productTool.saveSettings({ ...saved, endpointUrl: saved.endpointUrl + '/changed' });
  });
  await page.locator('.job-actions').getByRole('button', { name: 'Thử tiếp tục', exact: true }).click();
  await page.locator('.job-error').getByText('Không thể tiếp tục', { exact: true }).waitFor();
  await page.locator('.log-view').getByText(/\[RESUME_BLOCKED\]/).waitFor();
  assert.equal(postCalls, requestsBeforeBlockedResume, 'A blocked Resume must not submit another inference');
  await page.screenshot({ path: join(artifacts, 'desktop-023-resume-error-dark.png'), fullPage: true });
  await app!.close(); app = undefined;
  const callsBeforeRestart = infoCalls;
  page = await launch();
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
  await page.getByRole('navigation').getByRole('button', { name: /Lịch sử/ }).click();
  await page.locator('.history-table tbody tr').first().waitFor();
  assert.equal(await page.locator('.history-table tbody tr').count(), 2);
  assert.equal(infoCalls, callsBeforeRestart, 'Restoring theme/history must not call the GPU service');
  await page.getByRole('button', { name: 'Chế độ tối', exact: true }).click();
  await page.screenshot({ path: join(artifacts, 'desktop-020-history-light.png'), fullPage: true });
  const failedRow = page.locator('.history-table tbody tr').filter({ has: page.locator('.status-failed') });
  await failedRow.getByText('Có thông báo · nhấn Xem', { exact: true }).waitFor();
  await failedRow.getByRole('button', { name: 'Xem', exact: true }).click();
  await page.locator('.job-error').getByText('Không thể tiếp tục', { exact: true }).waitFor();
  await page.locator('.log-view').getByText(/\[RESUME_BLOCKED\]/).waitFor();
  await page.getByRole('button', { name: /Xem thêm nhật ký/ }).click();
  await page.locator('.log-view').getByText(/\[JOB_STOPPED\]/).waitFor();
  await page.screenshot({ path: join(artifacts, 'desktop-023-persisted-errors-light.png'), fullPage: true });
  // A real import/preview/job/export must share the exact URL deduplication plan.
  failNextBatch = false;
  const dedupInputPath = join(temporary, 'duplicates.csv');
  const dedupOutputPath = join(temporary, 'deduplicated-output.csv');
  const urls = ['https://example.com/dup-a.png', 'https://example.com/dup-b.png', 'https://example.com/dup-c.png'];
  const dedupRecords = [
    ['Alpha','First', '', urls[0]],
    ['Alpha','Duplicate', '', urls[0]],
    ['Alpha','New image in same row', '', urls[0]+'|'+urls[1]],
    ['Alpha','Reordered duplicate', '', urls[1]+'|'+urls[0]],
    ['Beta','Distinct design', urls[0], urls[2]],
    ['Beta','Fallback duplicate', urls[1], ''],
  ];
  const dedupSource = Papa.unparse({ fields: columns, data: dedupRecords });
  await writeFile(dedupInputPath, dedupSource, 'utf8');
  await app!.evaluate(({ dialog }, paths) => {
    dialog.showOpenDialog = async () => ({ canceled:false,filePaths:[paths.input] });
    dialog.showSaveDialog = async () => ({ canceled:false,filePath:paths.output });
  }, {input:dedupInputPath,output:dedupOutputPath});
  await page.getByRole('navigation').getByRole('button', { name:'Xử lý CSV',exact:true }).click();
  await page.evaluate(async endpoint => {
    const saved=await window.productTool.getSettings();
    await window.productTool.saveSettings({...saved,endpointUrl:endpoint});
  },endpoint);
  await page.getByRole('button',{name:'Kiểm tra kết nối',exact:true}).click();
  await page.getByRole('button', { name:/Chọn file CSV|Đổi tệp/ }).click();
  await page.locator('.selected-file').getByText('duplicates.csv', {exact:true}).waitFor();
  const dedupCheckbox=page.getByRole('checkbox', { name:/Bỏ dòng trùng link ảnh/ });
  const dedupStart=page.getByRole('button',{name:/Bắt đầu xử lý/});
  assert.equal(await dedupCheckbox.isChecked(),true);
  await page.getByRole('button',{name:'Xem trước',exact:true}).click();
  const stats=page.locator('.preview-stats > div');
  await stats.nth(1).locator('strong').getByText('3',{exact:true}).waitFor();
  assert.equal(await stats.nth(0).locator('strong').innerText(),'3');
  assert.equal(await stats.nth(2).locator('strong').innerText(),'3');
  await dedupCheckbox.uncheck();
  assert.equal(await dedupStart.isDisabled(),true,'Changing deduplication invalidates the preview');
  await page.getByRole('button',{name:'Xem trước',exact:true}).click();
  await stats.nth(0).locator('strong').getByText('6',{exact:true}).waitFor();
  assert.equal(await stats.nth(1).locator('strong').innerText(),'0');
  await dedupCheckbox.check();
  await page.getByRole('button',{name:'Xem trước',exact:true}).click();
  await stats.nth(1).locator('strong').getByText('3',{exact:true}).waitFor();
  await page.locator('.dedupe-result summary').click();
  await page.screenshot({path:join(artifacts,'desktop-024-dedup-light.png'),fullPage:true});
  const submittedBefore=submittedUrls.length, callsBefore=postCalls;
  await dedupStart.click();
  await page.locator('.job-card .status-completed').waitFor({timeout:30_000});
  assert.equal(postCalls-callsBefore,2);
  assert.deepEqual(submittedUrls.slice(submittedBefore),urls);
  await page.locator('.job-actions').getByRole('button',{name:'Xuất CSV',exact:true}).click();
  await page.getByRole('status').filter({hasText:'Đã xuất CSV:'}).waitFor();
  const dedupOutput=Papa.parse<Record<string,string>>(await readFile(dedupOutputPath,'utf8'),{header:true}).data;
  assert.deepEqual(dedupOutput.map(row=>row.source_row_id),['1','3','5']);
  assert.deepEqual(dedupOutput.map(row=>row.title),['First','New image in same row','Distinct design']);
  const latest=(await page.evaluate(()=>window.productTool.listJobs()))[0];
  assert.equal(latest.duplicateRowsRemoved,3); assert.equal(latest.selectedRows,3);
  const detail=await page.evaluate(id=>window.productTool.getJob(id),latest.id);
  assert.deepEqual(detail.preview.map(row=>row.source_row_id),['1','3','5']);
  assert.ok(detail.logs.some(row=>row.message.includes('[URL_DEDUP]')));
  assert.equal(await readFile(dedupInputPath,'utf8'),dedupSource);
  const summary = { passed: true, cloudCalls: 0, isolatedProfile: true, lightDarkToggle: true, persistedTheme: true,
    sourceRowIds: '1..5', originalCellsPreserved: true, networkDropRecovered: true, inferenceSubmissions: postCalls,
    historySurvivedRestart: true, noAutomaticWorkerWakeup: true, workerErrorVisible: true,
    blockedResumeLogged: true, errorSurvivedRestart: true, urlDeduplication:true,
    dedupRowsRemoved:3, distinctUrlsSubmitted:3, keptPartiallyNewRow:true,
    duplicateRowsExcludedFromCsv:true, sourceIdsPreservedAfterDedup:true };
  await writeFile(join(artifacts, 'desktop-020-e2e-summary.json'), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify(summary));
} finally {
  await app?.close();
  await new Promise<void>(resolve => { server.close(() => resolve()); server.closeAllConnections(); });
}
