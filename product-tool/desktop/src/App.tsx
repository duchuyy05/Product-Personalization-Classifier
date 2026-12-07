import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { ButtonHTMLAttributes, ReactNode } from 'react';
import {
  ArrowDownToLine, ArrowRight, Check, CheckCircle2, ChevronDown, ChevronRight,
  CircleAlert, Clock3, Columns3, Database, Eye, EyeOff, FileCheck2,
  FileSpreadsheet, Filter as FilterIcon, FolderOpen, History, Image,
  Layers3, Link2, ListFilter, LoaderCircle, Moon, Pause, Play, Plus, RefreshCw,
  ScanLine, Server, Settings2, ShieldCheck, SlidersHorizontal, Sun,
  Terminal, Trash2, Upload, Wifi, X,
} from 'lucide-react';
import type {
  ConnectionInfo, Dataset, Filter, Job, JobDetail, SelectionPreview, Settings,
  Mapping, ProductToolBridge, Selection,
} from '../shared/contracts';

type View = 'process' | 'history' | 'settings';
type Theme = 'light' | 'dark';
const themeStorageKey = 'product-studio.theme';

function savedTheme(): Theme {
  try {
    const saved = window.localStorage.getItem(themeStorageKey);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch { /* The interface still works when local storage is unavailable. */ }
  return typeof window.matchMedia === 'function' && window.matchMedia('(prefers-color-scheme: dark)').matches
    ? 'dark' : 'light';
}

const api = (window as unknown as { productTool?: ProductToolBridge }).productTool;
const initialSettings: Settings = {
  endpointUrl: '', apiKey: '', backendType: 'pod', batchSize: 2, saveAnnotations: true,
};
const statusNames: Record<Job['status'], string> = {
  queued: 'Đang chờ', running: 'Đang xử lý', pausing: 'Đang tạm dừng',
  paused: 'Đã tạm dừng', completed: 'Hoàn tất', failed: 'Có lỗi',
};
const operators: { value: Filter['operator']; label: string }[] = [
  { value: 'contains', label: 'Có chứa' }, { value: 'not_contains', label: 'Không chứa' },
  { value: 'equals', label: 'Bằng' }, { value: 'not_equals', label: 'Khác' },
  { value: 'in', label: 'Thuộc danh sách' }, { value: 'is_empty', label: 'Để trống' },
  { value: 'not_empty', label: 'Không để trống' },
];

function number(value: number) { return new Intl.NumberFormat('vi-VN').format(value); }
function percent(completed: number, total: number) {
  return total > 0 ? Math.min(100, Math.round((completed / total) * 100)) : 0;
}
function date(value: string) {
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : new Intl.DateTimeFormat('vi-VN', {
    day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit',
  }).format(parsed);
}
function clock(value: string) {
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleTimeString('vi-VN', { hour12: false });
}
function errorText(error: unknown) {
  let message = error instanceof Error ? error.message : String(error);
  for (let index = 0; index < 5; index += 1) {
    const cleaned = message.trim()
      .replace(/^Error invoking remote method\s+(?:'[^']*'|"[^"]*"):\s*/i, '')
      .replace(/^(?:Error|TypeError|RangeError|SyntaxError):\s*/i, '');
    if (cleaned === message) break;
    message = cleaned;
  }
  return message.trim() || 'Đã có lỗi xảy ra. Vui lòng thử lại.';
}
function isActive(status: Job['status']) { return ['queued', 'running', 'pausing'].includes(status); }
function isMock(mode?: string | null) { return mode === 'mock'; }
function issueTitle(job: Job) {
  if (job.error?.includes('[RESUME_BLOCKED]')) return 'Không thể tiếp tục';
  if (job.error?.includes('[WAITING_PROGRESS]')) return 'Chưa nhận được tiến độ mới';
  if (isActive(job.status)) return 'Đang chờ kết nối';
  return job.status === 'paused' ? 'Tác vụ đã tạm dừng' : 'Xử lý bị gián đoạn';
}
function mergeJob(jobs: Job[], incoming: Job) {
  return [incoming, ...jobs.filter((job) => job.id !== incoming.id)]
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt));
}
function guessColumn(columns: string[], choices: string[]) {
  return columns.find((column) => choices.includes(column.trim().toLowerCase())) ?? null;
}

function Button({ children, className = '', busy = false, ...props }: {
  children: ReactNode; className?: string; busy?: boolean;
} & ButtonHTMLAttributes<HTMLButtonElement>) {
  return <button type="button" className={`button ${className}`} aria-busy={busy || undefined} {...props}>
    {busy && <LoaderCircle size={16} className="spin" aria-hidden="true" />}{children}
  </button>;
}
function Status({ status }: { status: Job['status'] }) {
  return <span className={`status status-${status}`}><span />{statusNames[status]}</span>;
}
function Empty({ icon, title, children }: { icon: ReactNode; title: string; children: ReactNode }) {
  return <div className="empty-state"><div className="empty-icon">{icon}</div><h3>{title}</h3><p>{children}</p></div>;
}
function Warnings({ warnings }: { warnings: string[] }) {
  const [expanded, setExpanded] = useState(false);
  const unique = [...new Set(warnings.filter(Boolean))];
  if (!unique.length) return null;
  return <div className="inline-warning"><CircleAlert size={16} aria-hidden="true" /><div>
    <ul>{(expanded ? unique : unique.slice(0, 3)).map((warning, index) => <li key={index}>{warning}</li>)}</ul>
    {unique.length > 3 && <button className="text-button" onClick={() => setExpanded(!expanded)}>
      {expanded ? 'Thu gọn' : `Xem thêm ${unique.length - 3} lưu ý`}
    </button>}
  </div></div>;
}
function TablePreview({ rows, results = false }: { rows: Record<string, string>[]; results?: boolean }) {
  if (!rows.length) return <div className="table-empty">Chưa có dòng dữ liệu để hiển thị.</div>;
  const allColumns = [...new Set(rows.flatMap((row) => Object.keys(row)))];
  const preferred = ['source_row_id', 'title', 'predicted_label', 'text_detected', 'personal_name_detected',
    'human_face_detected', 'eligible_name_detected', 'eligible_photo_detected',
    'ai_face_detected', 'religious_art_detected', 'signature_detected', 'note'];
  const columns = results ? preferred.filter((column) => allColumns.includes(column)) : allColumns;
  const displayed = columns.length ? columns : allColumns.slice(0, 6);
  const labels: Record<string, string> = {
    source_row_id: 'Dòng nguồn', title: 'Sản phẩm', predicted_label: 'Nhãn', text_detected: 'Có chữ',
    personal_name_detected: 'Có tên riêng', human_face_detected: 'Có mặt', eligible_name_detected: 'Tên hợp lệ', eligible_photo_detected: 'Ảnh cá nhân',
    ai_face_detected: 'Mặt AI', religious_art_detected: 'Tranh tôn giáo', signature_detected: 'Chữ ký', note: 'Ghi chú',
  };
  return <div className="table-scroll"><table className="data-table"><thead><tr>
    {displayed.map((column) => <th key={column} title={column}>{results ? labels[column] ?? column : column}</th>)}
  </tr></thead><tbody>{rows.slice(0, results ? 8 : 5).map((row, index) => <tr key={index}>
    {displayed.map((column) => <td key={column} title={row[column] ?? ''}>
      {column === 'predicted_label' && row[column]
        ? <span className={`label-pill ${row[column] === 'personalized' ? 'personalized' : 'fixed'}`}>{row[column]}</span>
        : (row[column] || <span className="muted">—</span>)}
    </td>)}
  </tr>)}</tbody></table></div>;
}

export default function App() {
  const [view, setView] = useState<View>('process');
  const [theme, setTheme] = useState<Theme>(savedTheme);
  const [settings, setSettings] = useState<Settings>(initialSettings);
  const [connection, setConnection] = useState<ConnectionInfo | null>(null);
  const [dataset, setDataset] = useState<Dataset | null>(null);
  const [mapping, setMapping] = useState<Mapping>({ designColumn: null, thumbnailColumn: null });
  const [rangeMode, setRangeMode] = useState<'all' | 'range'>('all');
  const [startRow, setStartRow] = useState('1');
  const [endRow, setEndRow] = useState('');
  const [filters, setFilters] = useState<Filter[]>([]);
  const [dropDuplicateImageRows, setDropDuplicateImageRows] = useState(true);
  const [previewState, setPreviewState] = useState<{ key: string; value: SelectionPreview } | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [detail, setDetail] = useState<JobDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [showSecret, setShowSecret] = useState(false);
  const [showSourcePreview, setShowSourcePreview] = useState(false);
  const [showAllLogs, setShowAllLogs] = useState(false);

  const selection: Selection = useMemo(() => ({
    startRow: rangeMode === 'range' && startRow !== '' ? Number(startRow) : null,
    endRow: rangeMode === 'range' && endRow !== '' ? Number(endRow) : null,
    filters, dropDuplicateImageRows,
  }), [rangeMode, startRow, endRow, filters, dropDuplicateImageRows]);
  const scopeKey = JSON.stringify({ datasetId: dataset?.id, mapping, selection });
  const currentScope = useRef(scopeKey);
  currentScope.current = scopeKey;
  const preview = previewState?.key === scopeKey ? previewState.value : null;
  const selectedStatus = detail?.job.id === selectedJobId ? detail.job.status : null;
  const job = detail?.job.id === selectedJobId ? detail.job : null;
  const invalidRange = rangeMode === 'range' && (
    (startRow !== '' && (!Number.isInteger(Number(startRow)) || Number(startRow) < 1)) ||
    (endRow !== '' && (!Number.isInteger(Number(endRow)) || Number(endRow) < 1)) ||
    (startRow !== '' && endRow !== '' && Number(startRow) > Number(endRow)) ||
    (!!dataset && ((startRow !== '' && Number(startRow) > dataset.rowCount) ||
      (endRow !== '' && Number(endRow) > dataset.rowCount)))
  );
  const invalidFilter = filters.some((filter) => !filter.column ||
    (!['is_empty', 'not_empty'].includes(filter.operator) && !filter.value.trim()));
  const mapped = !!(mapping.designColumn || mapping.thumbnailColumn);
  const hasActiveJob = jobs.some((item) => isActive(item.status)) || (!!job && isActive(job.status));
  const canPreview = !!api && !!dataset && mapped && !invalidRange && !invalidFilter && !busy;
  const canStart = canPreview && !!preview && preview.selectedRows > 0 && !!connection?.ready && !hasActiveJob;
  const startReason = !api ? 'Mở ứng dụng desktop để bắt đầu xử lý.'
    : !dataset ? 'Chọn một file CSV ở bước 01.'
    : !mapped ? 'Chọn ít nhất một cột ảnh thiết kế hoặc ảnh dự phòng.'
    : invalidRange ? 'Kiểm tra lại khoảng dòng đã chọn.'
    : invalidFilter ? 'Điền đủ các điều kiện lọc trước khi xem trước.'
    : !preview ? 'Nhấn “Xem trước” ở bước 03 để xác nhận số dòng và ảnh.'
    : !preview.selectedRows ? 'Không có dòng nào trong phạm vi hiện tại. Kiểm tra khoảng dòng và bộ lọc.'
    : hasActiveJob ? 'Tạm dừng hoặc chờ tác vụ hiện tại hoàn tất trước khi tạo lượt mới.'
    : !connection?.ready ? 'Nhấn “Kiểm tra kết nối” để xác nhận worker đã sẵn sàng.'
    : '';

  useLayoutEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
    try { window.localStorage.setItem(themeStorageKey, theme); } catch { /* Nonessential preference. */ }
    const meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
    if (meta) meta.content = theme === 'dark' ? '#162127' : '#f3f4f0';
  }, [theme]);

  useEffect(() => {
    if (!api) {
      setError('Giao diện chưa kết nối với ứng dụng desktop. Hãy mở Product Studio để chọn CSV và chạy xử lý.');
      return;
    }
    let live = true;
    void Promise.all([api.getSettings(), api.listJobs()]).then(([savedSettings, savedJobs]) => {
      if (!live) return;
      setSettings(savedSettings);
      setJobs(savedJobs.sort((a, b) => b.createdAt.localeCompare(a.createdAt)));
    }).catch((failure) => { if (live) setError(errorText(failure)); });
    const unsubscribe = api.onJobUpdate((updated) => {
      if (!live) return;
      setJobs((current) => mergeJob(current, updated));
      setDetail((current) => current?.job.id === updated.id ? { ...current, job: updated } : current);
    });
    return () => { live = false; unsubscribe(); };
  }, []);

  useEffect(() => {
    if (!api || !selectedJobId) return;
    let live = true;
    let pending = false;
    const refresh = async () => {
      if (pending) return;
      pending = true;
      try {
        const loaded = await api.getJob(selectedJobId);
        if (live) { setDetail(loaded); setJobs((current) => mergeJob(current, loaded.job)); }
      } catch (failure) {
        if (live) setError(errorText(failure));
      } finally {
        pending = false;
        if (live) setDetailLoading(false);
      }
    };
    void refresh();
    const timer = !selectedStatus || isActive(selectedStatus) ? window.setInterval(() => void refresh(), 1800) : null;
    return () => { live = false; if (timer !== null) window.clearInterval(timer); };
  }, [selectedJobId, selectedStatus]);

  async function action(name: string, operation: () => Promise<void>) {
    if (busy) return;
    setBusy(name); setError(''); setNotice('');
    try { await operation(); } catch (failure) { setError(errorText(failure)); }
    finally { setBusy(null); }
  }
  function chooseJob(id: string) {
    if (selectedJobId !== id) { setDetail(null); setDetailLoading(true); }
    setSelectedJobId(id); setView('process');
  }
  async function checkConnection(saveFirst = false) {
    if (!api) return;
    if (!settings.endpointUrl.trim() || !settings.apiKey.trim()) {
      setView('settings'); setError('');
      setNotice('Nhập Endpoint URL và API key, sau đó chọn “Lưu & kiểm tra kết nối”.');
      return;
    }
    await action('connection', async () => {
      if (saveFirst) setSettings(await api.saveSettings(settings));
      const info = await api.checkConnection();
      setConnection(info);
      if (!info.ready) setError(errorText(info.message || 'Endpoint chưa sẵn sàng. Kiểm tra URL và API key trong Cài đặt.'));
      else setNotice(isMock(info.engine_mode) ? 'Đã kết nối chế độ mô phỏng. Kết quả không dùng để đánh giá model.' : 'Endpoint đã sẵn sàng xử lý.');
    });
  }
  async function importCsv() {
    if (!api) return;
    await action('import', async () => {
      const imported = await api.importCsv();
      if (!imported) return;
      setDataset(imported);
      setMapping({
        designColumn: guessColumn(imported.columns, ['designs', 'design', 'design_url', 'image_url', 'images']),
        thumbnailColumn: guessColumn(imported.columns, ['thumbnail', 'thumbnail_url', 'preview_image']),
      });
      setRangeMode('all'); setStartRow('1'); setEndRow(String(imported.rowCount));
      setFilters([]); setPreviewState(null); setShowSourcePreview(false);
    });
  }
  async function previewSelection() {
    if (!api || !dataset || !canPreview) return;
    const key = scopeKey;
    await action('preview', async () => {
      const value = await api.previewSelection({ datasetId: dataset.id, mapping, selection });
      if (currentScope.current === key) setPreviewState({ key, value });
    });
  }
  async function startJob() {
    if (!api || !dataset || !canStart) return;
    await action('start', async () => {
      const created = await api.startJob({ datasetId: dataset.id, mapping, selection });
      setJobs((current) => mergeJob(current, created)); chooseJob(created.id);
    });
  }
  async function jobAction(kind: 'pause' | 'resume' | 'export' | 'open', target: Job) {
    if (!api) return;
    await action(`${kind}-${target.id}`, async () => {
      if (kind === 'export') {
        const result = await api.exportJob(target.id);
        if (result) setNotice(`Đã xuất CSV: ${result.path}`);
      } else if (kind === 'open') await api.openOutput(target.id);
      else {
        try {
          const updated = await (kind === 'pause' ? api.pauseJob(target.id) : api.resumeJob(target.id));
          setJobs((current) => mergeJob(current, updated));
          setDetail((current) => current?.job.id === updated.id ? { ...current, job: updated } : current);
        } finally {
          // A blocked Resume can leave the status unchanged; fetch its new log
          // even when the normal active-job refresh interval is stopped.
          const loaded = await api.getJob(target.id);
          setJobs((current) => mergeJob(current, loaded.job));
          setDetail((current) => current?.job.id === loaded.job.id ? loaded : current);
        }
      }
    });
  }
  function addFilter() {
    setFilters((current) => [...current, {
      id: crypto.randomUUID(), column: dataset?.columns[0] ?? '', operator: 'contains', value: '',
    }]);
  }
  function changeFilter(id: string, patch: Partial<Filter>) {
    setFilters((current) => current.map((filter) => filter.id === id ? { ...filter, ...patch } : filter));
  }

  const title = view === 'process' ? 'Xử lý CSV' : view === 'history' ? 'Lịch sử xử lý' : 'Cài đặt';
  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><span className="brand-mark"><Layers3 size={25} /></span><div><strong>Product Studio</strong><span>Phân loại thiết kế</span></div></div>
      <div className="sidebar-label">Công việc</div>
      <nav aria-label="Điều hướng chính">
        {([
          ['process', FileSpreadsheet, 'Xử lý CSV'], ['history', History, 'Lịch sử'], ['settings', SlidersHorizontal, 'Cài đặt'],
        ] as const).map(([name, Icon, label]) => <button key={name} onClick={() => setView(name)}
          className={`nav-item ${view === name ? 'active' : ''}`} aria-label={label} aria-current={view === name ? 'page' : undefined}>
          <Icon size={19} /><span>{label}</span>{name === 'history' && jobs.length > 0 && <small>{jobs.length}</small>}
        </button>)}
      </nav>
      <div className="sidebar-footer"><span className={`connection-dot ${connection?.ready ? 'online' : ''}`} />
        <div><strong>{connection?.ready ? (isMock(connection.engine_mode) ? 'Kết nối mô phỏng' : 'Endpoint sẵn sàng') : 'Chưa sẵn sàng'}</strong>
          <span>{connection?.ready ? settings.backendType : 'Kiểm tra trong Cài đặt'}</span></div>
        <Server size={17} />
      </div>
    </aside>

    <main className="workspace">
      <header className="page-header"><div><h1>{title}</h1>
        <p>{view === 'process' ? 'Chọn dữ liệu, khoanh phạm vi và theo dõi từng ảnh.' : view === 'history'
          ? 'Tiếp tục công việc và tải lại kết quả đã xử lý.' : 'Kết nối endpoint và điều chỉnh cách xử lý.'}</p></div>
        <div className="header-actions"><button type="button" className="theme-toggle" aria-label="Chế độ tối" aria-pressed={theme === 'dark'}
          title={theme === 'dark' ? 'Chuyển sang giao diện sáng' : 'Chuyển sang giao diện tối'}
          onClick={() => setTheme((current) => current === 'dark' ? 'light' : 'dark')}>
          {theme === 'dark' ? <Moon size={16} aria-hidden="true" /> : <Sun size={16} aria-hidden="true" />}<span>{theme === 'dark' ? 'Tối' : 'Sáng'}</span>
        </button><span className={`endpoint-state ${connection?.ready ? 'ready' : ''}`}><Wifi size={14} />
          {connection?.ready ? (isMock(connection.engine_mode) ? 'Mô phỏng' : 'Đã kết nối') : 'Chưa kết nối'}</span>
          <Button className="button-secondary" disabled={!api || !!busy} busy={busy === 'connection'} onClick={() => void checkConnection()}>
            {busy !== 'connection' && <RefreshCw size={15} />}Kiểm tra kết nối
          </Button></div>
      </header>

      {(isMock(connection?.engine_mode) || isMock(job?.engineMode)) && <div className="mode-notice is-mock">
        <ShieldCheck size={17} /><span><strong>Đang dùng mô phỏng.</strong>{' '}
          Chế độ mock chỉ kiểm tra luồng xử lý, không dùng kết quả để đánh giá độ chính xác.</span>
      </div>}
      {error && <div className="message message-error" role="alert"><CircleAlert size={18} /><span>{error}</span><button aria-label="Đóng thông báo lỗi" onClick={() => setError('')}><X size={16} /></button></div>}
      {notice && <div className="message message-success" role="status"><CheckCircle2 size={18} /><span>{notice}</span><button aria-label="Đóng thông báo" onClick={() => setNotice('')}><X size={16} /></button></div>}

      {view === 'process' && <div className="processing-grid">
        <div className="form-stack">
          <section className="card">
            <div className="section-heading"><span className="step-number">01</span><div><h2>Dữ liệu đầu vào</h2><p>Giữ nguyên dữ liệu gốc, bổ sung kết quả vào CSV mới.</p></div></div>
            {!dataset ? <button className="upload-zone" disabled={!api || !!busy} onClick={() => void importCsv()}>
              <span className="upload-icon">{busy === 'import' ? <LoaderCircle size={25} className="spin" /> : <Upload size={25} />}</span>
              <strong>Chọn file CSV</strong><span>Chọn tệp từ máy tính để bắt đầu</span><small>CSV · hỗ trợ tiếng Việt</small>
            </button> : <>
              <div className="selected-file"><span className="file-icon"><FileSpreadsheet size={25} /></span><div className="file-info"><strong title={dataset.fileName}>{dataset.fileName}</strong>
                <span>{number(dataset.rowCount)} dòng <span>·</span> {dataset.columns.length} cột</span></div>
                <Button className="button-quiet" disabled={!!busy} busy={busy === 'import'} onClick={() => void importCsv()}>Đổi tệp</Button>
              </div>
              <div className="mapping-grid">
                <label className="field"><span><Image size={14} />Cột ảnh thiết kế</span><div className="select-wrap"><select value={mapping.designColumn ?? ''} disabled={!!busy}
                  onChange={(event) => setMapping((current) => ({ ...current, designColumn: event.target.value || null }))}>
                  <option value="">Không dùng</option>{dataset.columns.map((column) => <option key={column}>{column}</option>)}
                </select><ChevronDown size={15} /></div></label>
                <label className="field"><span><Image size={14} />Cột ảnh dự phòng</span><div className="select-wrap"><select value={mapping.thumbnailColumn ?? ''} disabled={!!busy}
                  onChange={(event) => setMapping((current) => ({ ...current, thumbnailColumn: event.target.value || null }))}>
                  <option value="">Không dùng</option>{dataset.columns.map((column) => <option key={column}>{column}</option>)}
                </select><ChevronDown size={15} /></div></label>
              </div>
              <p className={`field-hint ${!mapped ? 'hint-error' : ''}`}>{mapped ? 'Ảnh dự phòng chỉ dùng khi ảnh thiết kế bị thiếu hoặc là placeholder.' : 'Chọn ít nhất một cột chứa link ảnh.'}</p>
              <Warnings warnings={dataset.warnings} />
              <button className="source-preview-toggle" onClick={() => setShowSourcePreview(!showSourcePreview)} aria-expanded={showSourcePreview}>
                <Columns3 size={15} />Mẫu dữ liệu đầu vào<ChevronRight size={15} className={showSourcePreview ? 'rotate' : ''} />
              </button>
              {showSourcePreview && <TablePreview rows={dataset.preview} />}
            </>}
          </section>

          <section className={`card ${!dataset ? 'inactive-card' : ''}`}>
            <div className="section-heading"><span className="step-number">02</span><div><h2>Phạm vi xử lý</h2><p>Chạy toàn bộ hoặc chọn đúng các dòng cần kiểm tra.</p></div></div>
            <fieldset className="scope-choices" disabled={!dataset || !!busy}>
              <legend className="sr-only">Chọn phạm vi dòng</legend>
              <label className={`scope-choice ${rangeMode === 'all' ? 'chosen' : ''}`}><input type="radio" name="scope" checked={rangeMode === 'all'} onChange={() => setRangeMode('all')} />
                <div><strong>Tất cả các dòng</strong><span>{dataset ? `${number(dataset.rowCount)} dòng trong tệp` : 'Toàn bộ dữ liệu CSV'}</span></div><Database size={19} />
              </label>
              <label className={`scope-choice ${rangeMode === 'range' ? 'chosen' : ''}`}><input type="radio" name="scope" checked={rangeMode === 'range'} onChange={() => setRangeMode('range')} />
                <div><strong>Khoảng dòng</strong><span>Tự chọn điểm bắt đầu và kết thúc</span></div><ListFilter size={19} />
              </label>
            </fieldset>
            {rangeMode === 'range' && <div className="range-fields"><label className="field"><span>Từ dòng</span><input type="number" min={1} max={dataset?.rowCount} step={1} value={startRow} disabled={!dataset || !!busy} onChange={(event) => setStartRow(event.target.value)} placeholder="1" /></label>
              <span className="range-arrow"><ArrowRight size={16} /></span><label className="field"><span>Đến dòng</span><input type="number" min={1} max={dataset?.rowCount} step={1} value={endRow} disabled={!dataset || !!busy} onChange={(event) => setEndRow(event.target.value)} placeholder={dataset ? String(dataset.rowCount) : 'Dòng cuối'} /></label>
            </div>}
            <p className={`field-hint ${invalidRange ? 'hint-error' : ''}`}>{invalidRange ? 'Khoảng dòng cần là số nguyên trong tệp, và dòng cuối không nhỏ hơn dòng đầu.' : 'Dòng 1 là dòng dữ liệu đầu tiên, không tính hàng tiêu đề.'}</p>
            <div className="filter-heading"><span><FilterIcon size={15} />Bộ lọc theo cột <small>AND</small></span>
              <Button className="button-quiet button-small" disabled={!dataset || !!busy} onClick={addFilter}><Plus size={15} />Thêm điều kiện</Button>
            </div>
            {filters.length === 0 ? <div className="filter-placeholder">Không có bộ lọc. Mọi dòng trong phạm vi đều được chọn.</div> : <div className="filter-list">
              {filters.map((filter, index) => <div className="filter-row" key={filter.id}>
                <span className="filter-index">{index + 1}</span>
                <select aria-label={`Cột bộ lọc ${index + 1}`} value={filter.column} disabled={!!busy} onChange={(event) => changeFilter(filter.id, { column: event.target.value })}>
                  {dataset?.columns.map((column) => <option key={column}>{column}</option>)}
                </select>
                <select aria-label={`Điều kiện bộ lọc ${index + 1}`} value={filter.operator} disabled={!!busy} onChange={(event) => changeFilter(filter.id, { operator: event.target.value as Filter['operator'] })}>
                  {operators.map((operator) => <option key={operator.value} value={operator.value}>{operator.label}</option>)}
                </select>
                {['is_empty', 'not_empty'].includes(filter.operator) ? <span className="no-filter-value">Không cần giá trị</span> : <input aria-label={`Giá trị bộ lọc ${index + 1}`} value={filter.value} disabled={!!busy}
                  onChange={(event) => changeFilter(filter.id, { value: event.target.value })} placeholder={filter.operator === 'in' ? 'Giá trị 1, giá trị 2' : 'Nhập giá trị…'} />}
                <button className="icon-button delete-filter" aria-label={`Xóa bộ lọc ${index + 1}`} disabled={!!busy} onClick={() => setFilters((current) => current.filter((item) => item.id !== filter.id))}><Trash2 size={16} /></button>
              </div>)}
              <p className="field-hint">Chỉ chọn các dòng đáp ứng tất cả điều kiện. Danh sách giá trị phân tách bằng dấu phẩy.</p>
            </div>}
            <div className="dedupe-setting">
              <label><input type="checkbox" checked={dropDuplicateImageRows} disabled={!dataset || !!busy}
                onChange={(event) => setDropDuplicateImageRows(event.target.checked)} />
                <span><strong>Bỏ dòng trùng link ảnh</strong><small>Giữ dòng đầu và mọi dòng còn link ảnh mới. Chỉ so sánh URL, không so sánh nội dung ảnh.</small></span>
              </label>
              <p>Áp dụng trong phạm vi và bộ lọc đã chọn, theo link model sẽ đọc: ưu tiên ảnh thiết kế, thiếu mới dùng ảnh dự phòng. Dòng bị loại không có trong CSV kết quả.</p>
            </div>
          </section>

          <section className={`card preview-card ${!dataset ? 'inactive-card' : ''}`}>
            <div className="section-heading"><span className="step-number">03</span><div><h2>Kiểm tra trước khi chạy</h2><p>Đếm số dòng và ảnh trong phạm vi đã chọn.</p></div>
              <Button className="button-secondary button-small" disabled={!canPreview} busy={busy === 'preview'} onClick={() => void previewSelection()}>
                {busy !== 'preview' && <Eye size={15} />}Xem trước
              </Button>
            </div>
            {preview ? <>
              <div className="preview-stats dedupe-stats">
                <div><span>Dòng sẽ xử lý</span><strong>{number(preview.selectedRows)}</strong><small>Từ {number(preview.matchedRows)} dòng đã chọn</small></div>
                <div><span>Dòng trùng đã bỏ</span><strong>{number(preview.duplicateRows)}</strong><small>{dropDuplicateImageRows ? 'Giữ số dòng nguồn gốc' : 'Đang tắt lọc trùng'}</small></div>
                <div><span>Ảnh không trùng</span><strong>{number(preview.uniqueImages)}</strong><small>Trong phạm vi chọn</small></div>
                <div className={preview.rowsWithoutImages > 0 ? 'stat-warning' : ''}><span>Dòng thiếu ảnh</span><strong>{number(preview.rowsWithoutImages)}</strong><small>Sẽ ghi chú trong kết quả</small></div>
              </div>
              {preview.duplicateRows > 0 && <div className="dedupe-result" role="status">
                <p>Đã loại {number(preview.duplicateRows)} dòng trùng toàn bộ link ảnh. CSV kết quả giữ các cột gốc và số dòng nguồn để đối chiếu.</p>
                <details><summary>Xem {preview.duplicateExamples.length} dòng trùng mẫu</summary>
                  <ul>{preview.duplicateExamples.map(row => <li key={row.sourceRow}>Dòng {number(row.sourceRow)} trùng link đã có ở dòng {row.duplicateOf.map(number).join(', ')}.</li>)}</ul>
                </details>
              </div>}
              <Warnings warnings={preview.warnings} />
            </> : <div className="preview-placeholder"><ScanLine size={23} /><span>{dataset ? 'Nhấn “Xem trước” sau khi chọn cột ảnh và phạm vi.' : 'Chọn một file CSV để kiểm tra dữ liệu.'}</span></div>}
            <div className="start-footer"><div className="export-assurance"><span className="tiny-check"><Check size={12} /></span><span>Xuất CSV mới, giữ các cột dữ liệu gốc.</span></div>
              <div className="start-action"><Button className="button-primary" disabled={!canStart} busy={busy === 'start'}
                aria-describedby={startReason ? 'start-guide start-reason' : 'start-guide'} onClick={() => void startJob()}>
                {busy !== 'start' && <Play size={16} fill="currentColor" />}Bắt đầu xử lý<ArrowRight size={16} />
              </Button><small id="start-guide">(Ấn “Xem trước” trước khi bắt đầu)</small></div>
            </div>
            {startReason && <p id="start-reason" className="start-reason" role="status"><CircleAlert size={14} aria-hidden="true" />{startReason}</p>}
          </section>
        </div>

        <aside className="job-column">
          <section className="card job-card"><div className="card-title"><h2><span className="live-dot" />Tiến độ xử lý</h2>{job && <Status status={job.status} />}</div>
            {detailLoading && !job ? <div className="loading-state"><LoaderCircle size={25} className="spin" /><span>Đang tải công việc…</span></div> : !job ? <Empty icon={<ScanLine size={31} />} title="Sẵn sàng khi bạn cần">Tiến độ từng ảnh và kết quả sẽ xuất hiện tại đây.</Empty> : <>
              <div className="job-file"><FileSpreadsheet size={18} /><strong title={job.fileName}>{job.fileName}</strong></div>
              <div className="job-meta"><span><Clock3 size={13} />{date(job.createdAt)}</span><span className={`engine-chip ${isMock(job.engineMode) ? 'mock' : ''}`}>{job.engineMode || 'Chờ engine'}</span></div>
              <div className="progress-block"><div><span>Dòng sản phẩm</span><strong>{number(job.completedRows)} <small>/ {number(job.selectedRows)}</small></strong></div>
                <div className="progress-track"><span style={{ width: `${percent(job.completedRows, job.selectedRows)}%` }} /></div></div>
              <div className="progress-block image-progress"><div><span>Ảnh đã xử lý</span><strong>{number(job.completedImages)} <small>/ {number(job.totalImages)}</small></strong></div>
                <div className="progress-track"><span style={{ width: `${percent(job.completedImages, job.totalImages)}%` }} /></div></div>
              <div className="job-metrics"><div><span>Dòng gần nhất</span><strong>{job.lastSourceRow !== null ? `#${number(job.lastSourceRow)}` : '—'}</strong></div><div><span>Ảnh lỗi</span><strong className={job.failedImages > 0 ? 'error-number' : ''}>{number(job.failedImages)}</strong></div><div><span>Hoàn thành</span><strong>{percent(job.completedRows, job.selectedRows)}<small>%</small></strong></div></div>
              {job.error && <div className={`job-error ${isActive(job.status) ? 'job-waiting' : ''}`} role={isActive(job.status) ? 'status' : 'alert'}><CircleAlert size={18} /><div><strong>{issueTitle(job)}</strong><p>{errorText(job.error)}</p><small>Thông báo được lưu trong lịch sử và nhật ký của lần chạy này.</small></div></div>}
              <div className="job-actions">
                {(job.status === 'running' || job.status === 'queued' || job.status === 'pausing') && <Button className="button-secondary" disabled={!!busy || job.status === 'pausing'} busy={busy === `pause-${job.id}`} onClick={() => void jobAction('pause', job)}><Pause size={15} />{job.status === 'pausing' ? 'Đang tạm dừng…' : 'Tạm dừng'}</Button>}
                {(job.status === 'paused' || job.status === 'failed') && <Button className="button-primary" disabled={!!busy} busy={busy === `resume-${job.id}`} onClick={() => void jobAction('resume', job)}><Play size={15} />{job.status === 'failed' ? 'Thử tiếp tục' : 'Tiếp tục'}</Button>}
                <Button className="button-secondary" disabled={!!busy || job.completedRows === 0} busy={busy === `export-${job.id}`} onClick={() => void jobAction('export', job)}><ArrowDownToLine size={15} />Xuất CSV</Button>
              </div>
              {job.outputPath && <button className="open-output" disabled={!!busy} onClick={() => void jobAction('open', job)}><FolderOpen size={15} />Mở thư mục kết quả<ArrowRight size={14} /></button>}
            </>}
          </section>
          <section className="card log-card"><div className="card-title"><h2><Terminal size={16} />Nhật ký xử lý</h2><span className="small-muted">Lưu trên máy</span></div>
            <div className="log-view" aria-live="polite" aria-label="Nhật ký xử lý">
              {detail?.logs.length ? (showAllLogs ? detail.logs : detail.logs.slice(-9)).map((line, index) => <div className={`log-line ${/\[(JOB_STOPPED|RESUME_BLOCKED)\]/.test(line.message) ? 'log-error' : /\[(WAITING_PROGRESS|NETWORK_RETRY)\]/.test(line.message) ? 'log-warning' : ''}`} key={`${line.at}-${index}`}><time>{clock(line.at)}</time><span>{line.message}</span></div>) : <div className="log-placeholder"><span>›</span> Chờ công việc bắt đầu<span className="cursor" /></div>}
            </div>
            {!!detail?.logs.length && <button className="text-button log-toggle" onClick={() => setShowAllLogs(!showAllLogs)}>{showAllLogs ? 'Thu gọn nhật ký' : 'Xem thêm nhật ký (tối đa 150 mục gần nhất)'}</button>}
          </section>
          <div className="policy-note"><ShieldCheck size={17} /><div><strong>Kiểm tra cùng kết quả</strong><p>Ảnh không đọc được sẽ có ghi chú. Nhãn fixed hoặc personalized chỉ được đưa ra khi có ảnh xử lý thành công.</p></div></div>
        </aside>
        {!!detail?.preview.length && <section className="card results-card"><div className="card-title"><h2><FileCheck2 size={17} />Kết quả gần đây</h2><span className="small-muted">Tối đa 8 dòng · xuất CSV để xem đầy đủ</span></div><TablePreview rows={detail.preview} results /></section>}
      </div>}

      {view === 'history' && <section className="card history-card"><div className="card-title"><div><h2>Các lần xử lý</h2><p>{number(jobs.length)} công việc được lưu trên máy</p></div>
        <Button className="button-secondary button-small" disabled={!api || !!busy} busy={busy === 'refresh-history'} onClick={() => void action('refresh-history', async () => { if (api) setJobs(await api.listJobs()); })}><RefreshCw size={15} />Làm mới</Button>
      </div>
        {!jobs.length ? <Empty icon={<History size={31} />} title="Chưa có lịch sử">Các lần chạy sẽ được lưu tại đây để bạn tiếp tục hoặc xuất lại kết quả.</Empty> : <div className="table-scroll"><table className="history-table"><thead><tr><th>Tệp CSV</th><th>Trạng thái</th><th>Dòng đã xử lý</th><th>Ảnh</th><th>Bắt đầu</th><th><span className="sr-only">Thao tác</span></th></tr></thead><tbody>
          {jobs.map((item) => <tr key={item.id}><td><div className="history-file"><span><FileSpreadsheet size={19} /></span><div><strong title={item.fileName}>{item.fileName}</strong><small>{isMock(item.engineMode) ? 'Mô phỏng · không dùng đánh giá model' : item.engineMode || 'Chưa nhận engine'}</small></div></div></td><td><Status status={item.status} />{item.error && <small className="table-failed" title={errorText(item.error)}>Có thông báo · nhấn Xem</small>}</td>
            <td><strong>{number(item.completedRows)}</strong><span className="muted"> / {number(item.selectedRows)}</span><div className="mini-progress"><span style={{ width: `${percent(item.completedRows, item.selectedRows)}%` }} /></div>{!!item.duplicateRowsRemoved && <small className="muted">Bỏ {number(item.duplicateRowsRemoved)} dòng trùng</small>}</td>
            <td><span>{number(item.completedImages)} <span className="muted">/ {number(item.totalImages)}</span></span>{item.failedImages > 0 && <small className="table-failed">{number(item.failedImages)} ảnh lỗi</small>}</td><td className="date-cell">{date(item.createdAt)}</td>
            <td><div className="row-actions">{(item.status === 'paused' || item.status === 'failed') && <button className="icon-button" aria-label={`${item.status === 'failed' ? 'Thử tiếp tục' : 'Tiếp tục'} ${item.fileName}`} title={item.status === 'failed' ? 'Thử tiếp tục' : 'Tiếp tục'} disabled={!!busy || jobs.some((other) => isActive(other.status))} onClick={() => void jobAction('resume', item)}><Play size={16} /></button>}<Button className="button-quiet button-small" onClick={() => chooseJob(item.id)}>Xem<ChevronRight size={15} /></Button><button className="icon-button" aria-label={`Xuất CSV ${item.fileName}`} title="Xuất CSV" disabled={!!busy || !item.completedRows} onClick={() => void jobAction('export', item)}><ArrowDownToLine size={17} /></button></div></td>
          </tr>)}
        </tbody></table></div>}
      </section>}

      {view === 'settings' && <div className="settings-grid"><section className="card settings-card"><div className="section-heading"><span className="settings-icon"><Server size={20} /></span><div><h2>Kết nối model</h2><p>Ứng dụng desktop gửi ảnh qua endpoint đã cấu hình.</p></div></div>
        <div className="field"><span id="backend-label">Loại backend</span><div className="backend-options" role="radiogroup" aria-labelledby="backend-label">{([['pod', 'Pod', 'Endpoint chạy thường trực'], ['serverless', 'Serverless', 'Gọi theo từng tác vụ']] as const).map(([type, label, hint]) => <label key={type} className={`backend-choice ${settings.backendType === type ? 'chosen' : ''}`}><input type="radio" name="backend" checked={settings.backendType === type} disabled={!!busy} onChange={() => setSettings((current) => ({ ...current, backendType: type }))} /><div><strong>{label}</strong><span>{hint}</span></div></label>)}</div></div>
        <label className="field"><span><Link2 size={14} />Endpoint URL</span><input type="url" value={settings.endpointUrl} disabled={!!busy} placeholder="https://endpoint-cua-ban" spellCheck={false} onChange={(event) => setSettings((current) => ({ ...current, endpointUrl: event.target.value }))} /></label>
        <label className="field"><span>API key</span><div className="secret-field"><input type={showSecret ? 'text' : 'password'} value={settings.apiKey} disabled={!!busy} autoComplete="off" spellCheck={false} placeholder="Nhập API key của endpoint" onChange={(event) => setSettings((current) => ({ ...current, apiKey: event.target.value }))} /><button type="button" className="icon-button" aria-label={showSecret ? 'Ẩn API key' : 'Hiện API key'} onClick={() => setShowSecret(!showSecret)}>{showSecret ? <EyeOff size={17} /> : <Eye size={17} />}</button></div></label>
        <div className="settings-divider" />
        <div className="settings-subheading"><Settings2 size={17} /><h3>Tùy chọn xử lý</h3></div>
        <label className="field batch-field"><span>Số ảnh gửi mỗi lượt</span><input type="number" min={1} max={64} step={1} value={settings.batchSize} disabled={!!busy} onChange={(event) => setSettings((current) => ({ ...current, batchSize: Number(event.target.value) }))} /><small className="field-hint">Giới hạn số ảnh trong một yêu cầu gửi đến endpoint.</small></label>
        <label className="toggle-row"><div><strong>Lưu ảnh khoanh vùng</strong><span>Giữ ảnh minh họa tọa độ tên và khuôn mặt khi có kết quả hợp lệ.</span></div><input type="checkbox" className="switch-input" checked={settings.saveAnnotations} disabled={!!busy} onChange={(event) => setSettings((current) => ({ ...current, saveAnnotations: event.target.checked }))} /><span className="switch" aria-hidden="true" /></label>
        <div className="settings-actions"><Button className="button-secondary" disabled={!api || !!busy || !Number.isInteger(settings.batchSize) || settings.batchSize < 1 || settings.batchSize > 64} busy={busy === 'save-settings'} onClick={() => void action('save-settings', async () => { if (api) { setSettings(await api.saveSettings(settings)); setNotice('Đã lưu cài đặt.'); setConnection(null); } })}>Lưu cài đặt</Button>
          <Button className="button-primary" disabled={!api || !!busy || !Number.isInteger(settings.batchSize) || settings.batchSize < 1 || settings.batchSize > 64} busy={busy === 'connection'} onClick={() => void checkConnection(true)}>{busy !== 'connection' && <Wifi size={16} />}Lưu & kiểm tra kết nối</Button></div>
      </section>
      <aside className="settings-aside"><section className="card connection-card"><div className="connection-card-icon"><Server size={25} /></div><h2>Trạng thái endpoint</h2><span className={`connection-summary ${connection?.ready ? 'ready' : ''}`}><span className="connection-dot" />{connection?.ready ? 'Sẵn sàng' : 'Chưa xác nhận kết nối'}</span>
        <dl><div><dt>Engine</dt><dd>{connection?.engine_mode || '—'}</dd></div><div><dt>Model</dt><dd>{connection?.model_version || '—'}</dd></div><div><dt>Chính sách</dt><dd>{connection?.policy_version || '—'}</dd></div>{!!connection?.gpu_devices?.length && <div><dt>GPU</dt><dd>{connection.gpu_devices.map((device) => typeof device === 'string' ? device : JSON.stringify(device)).join(', ')}</dd></div>}</dl>
        {connection?.message && <p className="connection-message">{errorText(connection.message)}</p>}
      </section><div className="settings-help"><ShieldCheck size={19} /><div><strong>Kiểm tra trước khi chạy nhiều</strong><p>Thử một khoảng nhỏ để kiểm tra nhãn, tọa độ và tốc độ. Xác nhận engine đang dùng model thật trước khi đánh giá kết quả.</p></div></div></aside>
      </div>}
      <footer className="workspace-footer"><span>Product Studio <span>·</span> CSV → phân tích ảnh → kết quả</span><span><span className="footer-dot" />Dữ liệu và tiến độ được lưu bởi ứng dụng desktop</span></footer>
    </main>
  </div>;
}
