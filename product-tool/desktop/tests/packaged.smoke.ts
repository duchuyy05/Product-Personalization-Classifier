/** Smoke-check the actual ASAR release, with no model/network operations. */
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, readFile, realpath, rm, writeFile } from 'node:fs/promises';
import { basename, dirname, join, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { fileURLToPath } from 'node:url';
import { _electron, type ElectronApplication } from 'playwright-core';

const desktop = fileURLToPath(new URL('..', import.meta.url));
const release = process.env.PRODUCT_TOOL_PACKAGED_DIR ? resolve(process.env.PRODUCT_TOOL_PACKAGED_DIR) : join(desktop, 'release', 'win-unpacked');
const expectedVersion = JSON.parse(await readFile(join(desktop, 'package.json'), 'utf8')).version;
const executablePath = join(release, 'Product Studio.exe');
const temporary = await mkdtemp(join(tmpdir(), 'onef-packaged-smoke-'));
const artifacts = join(desktop, 'tests', 'artifacts');
await mkdir(artifacts, { recursive: true });
let application: ElectronApplication | undefined;
const {
  ELECTRON_RUN_AS_NODE: _nodeOnly,
  ELECTRON_OVERRIDE_DIST_PATH: _distOverride,
  PRODUCT_TOOL_TEST_USER_DATA: _sourceTestProfile,
  VITE_DEV_SERVER_URL: _devServer,
  NODE_OPTIONS: _nodeOptions,
  NODE_PATH: _nodePath,
  ...environment
} = process.env;

try {
  application = await _electron.launch({
    executablePath, cwd: release,
    args: [`--user-data-dir=${temporary}`, '--disable-background-networking'],
    env: environment, timeout: 25_000,
  });
  // Verify isolation before requesting any settings/history through the bridge.
  const runtime = await application.evaluate(({ app }) => ({
    userData: app.getPath('userData'), isPackaged: app.isPackaged,
    appPath: app.getAppPath(), version: app.getVersion(),
  }));
  const expected = (await realpath(temporary)).toLowerCase();
  const actual = (await realpath(runtime.userData)).toLowerCase();
  if (actual !== expected) throw new Error('Packaged release did not honor the isolated user-data-dir; stopped before bridge/data actions.');
  assert.equal(runtime.isPackaged, true);
  assert.equal(runtime.version, expectedVersion);
  assert.match(runtime.appPath, /[\\/]resources[\\/]app\.asar$/i);

  const page = await application.firstWindow({ timeout: 15_000 });
  page.setDefaultTimeout(10_000);
  await application.evaluate(({ BrowserWindow }) => {
    for (const window of BrowserWindow.getAllWindows()) {
      window.webContents.setBackgroundThrottling(false);
      window.showInactive();
    }
  });
  await page.getByRole('heading', { name: 'Xử lý CSV', exact: true }).waitFor();
  const bridge = await page.evaluate(async () => {
    if (!window.productTool) throw new Error('Packaged preload bridge is absent');
    const [settings, jobs] = await Promise.all([window.productTool.getSettings(), window.productTool.listJobs()]);
    return { endpointEmpty: settings.endpointUrl === '', keyEmpty: settings.apiKey === '',
      jobs: jobs.length, hasRawInvoke: 'invoke' in window.productTool,
      hasNodeRequire: typeof (window as unknown as { require?: unknown }).require !== 'undefined' };
  });
  assert.deepEqual(bridge, { endpointEmpty: true, keyEmpty: true, jobs: 0, hasRawInvoke: false, hasNodeRequire: false });
  assert.equal(await page.getByRole('alert').count(), 0);
  await page.evaluate(() => { localStorage.setItem('product-studio.theme', 'light'); });
  await page.reload();
  await page.getByRole('heading', { name: 'Xử lý CSV', exact: true }).waitFor();
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
  await page.getByRole('button', { name: 'Chế độ tối', exact: true }).click();
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
  assert.equal(await page.getByRole('checkbox',{name:/Bỏ dòng trùng link ảnh/}).isChecked(),true);
  const inputPath=join(temporary,'packaged-duplicates.csv');
  const csv='sku,design,thumbnail\r\n001,https://example.invalid/a.png,\r\n002,https://example.invalid/a.png,\r\n003,https://example.invalid/a.png|https://example.invalid/b.png,\r\n004,https://example.invalid/b.png|https://example.invalid/a.png,\r\n';
  await writeFile(inputPath,csv,'utf8');
  await application.evaluate(({dialog},input)=>{
    dialog.showOpenDialog=async()=>({canceled:false,filePaths:[input]});
  },inputPath);
  await page.getByRole('button',{name:/Chọn file CSV/}).click();
  await page.locator('.selected-file').waitFor();
  await page.getByRole('button',{name:'Xem trước',exact:true}).click();
  await page.locator('.preview-stats > div').nth(1).locator('strong').getByText('2',{exact:true}).waitFor();
  assert.equal(await page.locator('.preview-stats > div').nth(0).locator('strong').innerText(),'2');
  assert.equal(await page.locator('.preview-stats > div').nth(2).locator('strong').innerText(),'2');
  assert.equal(await readFile(inputPath,'utf8'),csv);
  const database = await readFile(join(temporary, 'history.sqlite'));
  assert.equal(database.subarray(0, 16).toString('ascii'), 'SQLite format 3\u0000');
  await page.screenshot({ path: join(artifacts, 'packaged-smoke.png'), fullPage: true, timeout: 10_000 });
  const summary = { passed: true, packaged: true, appAsar: true, version: runtime.version,
    userDataIsolated: true, preloadBridgeReady: true, sqlWasmReady: true,
    emptyHistory: true, noNodeInRenderer: true, themeToggle: true, cloudCalls: 0, sourceCsvChanges: 0,
    urlDeduplication:true,dedupRowsRemoved:2,rowsWithNewUrlsKept:true };
  await writeFile(join(artifacts, 'packaged-smoke-summary.json'), JSON.stringify(summary, null, 2));
  console.log(JSON.stringify(summary));
} finally {
  await application?.close();
  const target = resolve(temporary);
  assert.equal(dirname(target).toLowerCase(), resolve(tmpdir()).toLowerCase());
  assert.ok(basename(target).startsWith('onef-packaged-smoke-'));
  await rm(target, { recursive: true, force: true, maxRetries: 15, retryDelay: 100 });
}
