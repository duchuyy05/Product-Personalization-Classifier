import { app, BrowserWindow, dialog, ipcMain, shell } from 'electron';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, join, basename, resolve } from 'node:path';
import { readFile, writeFile, mkdir, rename, copyFile } from 'node:fs/promises';
import { mkdirSync } from 'node:fs';
import Papa from 'papaparse';
import type { IpcMainInvokeEvent } from 'electron';
import type { JobInput, Settings } from '../shared/contracts.js';
import { openDatabase } from './database.js';
import { buildDataset, previewSelection } from './csv.js';
import { serializeOutput } from './aggregation.js';
import { SettingsStore } from './settings.js';
import { createTransport } from './transport.js';
import { JobManager } from './jobs.js';

const here = dirname(fileURLToPath(import.meta.url));
const rendererFile = join(here, '../../dist/index.html');
const devUrl = !app.isPackaged ? process.env.VITE_DEV_SERVER_URL : undefined;
let window: BrowserWindow | null = null;
// Isolate test locks as well as test files from the user's normal application.
if (!app.isPackaged && process.env.PRODUCT_TOOL_TEST_USER_DATA) {
  mkdirSync(process.env.PRODUCT_TOOL_TEST_USER_DATA, { recursive: true });
  app.setPath('userData', process.env.PRODUCT_TOOL_TEST_USER_DATA);
}
const instance = app.requestSingleInstanceLock();
if (!instance) {
  console.info('[APP_ALREADY_RUNNING] Product Studio đã có một phiên đang mở. Đang đưa cửa sổ đó ra trước; phiên mới sẽ thoát bình thường.');
  app.quit();
}
else {
  console.info('[APP_STARTING] Đang khởi động Product Studio...');
  app.on('second-instance', () => { if (window) { if (window.isMinimized()) window.restore(); window.show(); window.focus(); } });
  void app.whenReady().then(async () => {
    const dataRoot = app.getPath('userData');
    const db = await openDatabase(join(dataRoot, 'history.sqlite'));
    const settings = new SettingsStore(join(dataRoot, 'connection.json'));
    const manager = new JobManager(db, () => settings.get(), job => window?.webContents.send('job:update', job), dataRoot);
    function assertSender(event: IpcMainInvokeEvent) {
      if (event.sender !== window?.webContents || event.senderFrame !== window?.webContents.mainFrame) throw new Error('Không cho phép truy cập từ cửa sổ khác.');
      const url = event.senderFrame?.url ?? '';
      const allowed = devUrl ? new URL(url).origin === new URL(devUrl).origin : url === pathToFileURL(rendererFile).href;
      if (!allowed) throw new Error('Nguồn giao diện không hợp lệ.');
    }
    function handle(name: string, callback: (...args: any[]) => unknown) {
      ipcMain.handle(name, (event, ...args) => { assertSender(event); return callback(...args); });
    }
    const id = (value: unknown) => {
      if (typeof value !== 'string' || !/^[a-f0-9-]{20,80}$/.test(value)) throw new Error('Mã tác vụ không hợp lệ.');
      return value;
    };
    handle('settings:get', () => settings.get());
    handle('settings:save', (value: Settings) => {
      if (manager.hasActiveJob()) throw new Error('Chờ tác vụ hoàn tất hoặc tạm dừng xong trước khi đổi cấu hình kết nối.');
      return settings.save(value);
    });
    handle('connection:check', () => createTransport(settings.get()).info());
    handle('csv:import', async () => {
      const result = await dialog.showOpenDialog(window!, { title: 'Chọn file CSV sản phẩm', properties: ['openFile'], filters: [{ name: 'CSV', extensions: ['csv'] }] });
      if (result.canceled || !result.filePaths[0]) return null;
      const bytes = await readFile(result.filePaths[0]);
      const dataset = buildDataset(bytes, basename(result.filePaths[0]));
      let previousPaths: string[] = [];
      try { previousPaths = db.getDataset(dataset.id).sourcePaths ?? []; } catch { /* first import */ }
      dataset.sourcePaths = [...new Set([...previousPaths, resolve(result.filePaths[0])])];
      const folder = join(dataRoot, 'datasets', dataset.id);
      await mkdir(folder, { recursive: true });
      await writeFile(join(folder, 'input.csv'), bytes);
      db.putDataset(dataset);
      const { rows: _rows, originalColumns: _headers, sourcePaths: _paths, createdAt: _createdAt, ...view } = dataset;
      return view;
    });
    handle('selection:preview', (input: JobInput) => previewSelection(db.getDataset(id(input?.datasetId)), input));
    handle('job:start', (input: JobInput) => manager.start(input));
    handle('job:list', () => db.listJobs());
    handle('job:get', (value: string) => manager.detail(id(value)));
    handle('job:pause', (value: string) => manager.pause(id(value)));
    handle('job:resume', async (value: string) => {
      const jobId = id(value);
      let confirmed = false;
      if (manager.uncertainSubmission(jobId)) {
        const current = db.getJob(jobId);
        const result = await dialog.showMessageBox(window!, { type: 'question', title: 'Khôi phục nhóm ảnh chưa nhận kết quả',
          message: 'Cần xác nhận trước khi gửi lại nhóm ảnh chưa có kết quả.',
          detail: [current.job.error, 'RunPod có thể đã nhận hoặc đã xử lý nhóm này, nhưng app chưa nhận được kết quả hoặc kết quả đã hết hạn lưu. Kiểm tra Requests trên RunPod trước khi gửi lại. Gửi lại có thể phát sinh phí; những kết quả đã lưu vẫn được giữ nguyên.'].filter(Boolean).join('\n\n'),
          buttons: ['Giữ tạm dừng', 'Gửi lại nhóm chưa rõ trạng thái'], defaultId: 0, cancelId: 0 });
        if (result.response === 0) return manager.keepPaused(jobId);
        confirmed = true;
      }
      return manager.resume(jobId, confirmed);
    });
    handle('job:export', async (value: string) => {
      const jobId = id(value), doc = db.getJob(jobId);
      const dataset = db.getDataset(doc.job.datasetId);
      const name = basename(dataset.fileName, '.csv') + '_predictions.csv';
      const destination = await dialog.showSaveDialog(window!, { title: 'Lưu CSV kết quả', defaultPath: join(app.getPath('documents'), name), filters: [{ name: 'CSV', extensions: ['csv'] }] });
      if (destination.canceled || !destination.filePath) return null;
      const protectedPaths = [...(dataset.sourcePaths ?? []), join(dataRoot, 'datasets', dataset.id, 'input.csv')];
      if (protectedPaths.some(path => resolve(path).toLowerCase() === resolve(destination.filePath!).toLowerCase())) throw new Error('Chọn tên hoặc vị trí khác để giữ nguyên file CSV đầu vào.');
      const csv = serializeOutput(dataset, doc.rows, db.getResults(jobId), doc.excludedDuplicateRows?.map(row => row.sourceRow));
      const managed = join(dataRoot, 'jobs', jobId);
      await mkdir(managed, { recursive: true });
      await writeFile(join(managed, 'product_predictions.csv'), csv, 'utf8');
      const temporary = destination.filePath + '.product-studio.tmp';
      await writeFile(temporary, csv, 'utf8');
      await rename(temporary, destination.filePath);
      if (doc.saveAnnotations) {
        const results = db.getResults(jobId);
        const entries: { source_row: number; image_url: string; image_file: string }[] = [];
        const folder = destination.filePath.replace(/\.csv$/i, '') + '_images';
        for (const row of doc.rows) for (const url of row.urls) {
          const fileName = results.get(url)?.annotation_file;
          if (typeof fileName !== 'string' || !/^[a-f0-9]{64}\.jpg$/.test(fileName)) continue;
          await mkdir(folder, { recursive: true });
          await copyFile(join(managed, 'annotated_images', fileName), join(folder, fileName));
          entries.push({ source_row: row.sourceRow, image_url: url, image_file: fileName });
        }
        if (entries.length) await writeFile(join(folder, 'image_index.csv'), '\uFEFF' + Papa.unparse(entries), 'utf8');
      }
      doc.job.outputPath = destination.filePath;
      doc.job.updatedAt = new Date().toISOString();
      db.putJob(doc); window?.webContents.send('job:update', doc.job);
      return { path: destination.filePath };
    });
    handle('job:open-output', (value: string) => {
      const doc = db.getJob(id(value));
      if (!doc.job.outputPath) throw new Error('Hãy xuất CSV trước khi mở thư mục kết quả.');
      shell.showItemInFolder(doc.job.outputPath);
    });
    window = new BrowserWindow({
      width: 1320, height: 900, minWidth: 1040, minHeight: 740,
      title: 'Product Studio', backgroundColor: '#f5f7fa', autoHideMenuBar: true,
      webPreferences: { preload: join(here, 'preload.cjs'), contextIsolation: true, nodeIntegration: false, sandbox: true },
    });
    window.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
    window.webContents.on('will-navigate', (event, url) => {
      const valid = devUrl ? new URL(url).origin === new URL(devUrl).origin : url === pathToFileURL(rendererFile).href;
      if (!valid) event.preventDefault();
    });
    window.webContents.session.setPermissionRequestHandler((_contents, _permission, callback) => callback(false));
    window.webContents.on('render-process-gone', (_event, details) => {
      console.error(`[APP_RENDERER_STOPPED] Giao diện đã dừng: ${details.reason}, mã ${details.exitCode}.`);
    });
    window.webContents.on('did-fail-load', (_event, code, description, _url, mainFrame) => {
      if (mainFrame) console.error(`[APP_LOAD_FAILED] Không tải được giao diện: ${description} (${code}).`);
    });
    window.on('closed', () => console.info('[APP_WINDOW_CLOSED] Cửa sổ Product Studio đã đóng.'));
    window.on('close', () => { for (const job of db.listJobs()) if (['queued', 'running'].includes(job.status)) manager.pause(job.id); });
    if (devUrl) await window.loadURL(devUrl); else await window.loadFile(rendererFile);
    console.info('[APP_READY] Product Studio đã mở. Giữ cửa sổ ứng dụng để tiếp tục sử dụng.');
    app.on('will-quit', () => db.close());
  }).catch(error => {
    const message = error instanceof Error ? error.message : String(error);
    console.error('[APP_STARTUP_ERROR] ' + message);
    dialog.showErrorBox('Không thể mở Product Studio', message);
    app.quit();
  });
}
app.on('quit', (_event, code) => console.info(`[APP_EXIT] Product Studio đã thoát, mã ${code}.`));
app.on('window-all-closed', () => app.quit());
