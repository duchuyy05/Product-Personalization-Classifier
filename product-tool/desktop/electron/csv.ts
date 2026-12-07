import Papa from 'papaparse';
import { createHash } from 'node:crypto';
import type { DuplicateImageRow, JobInput, SelectionPreview } from '../shared/contracts.js';
import { OUTPUT_COLUMNS } from '../shared/contracts.js';
import type { SelectedRow, StoredDataset } from './types.js';

const missing = (value: string) => ['', 'na', 'nan', 'none', 'null', 'n/a', 'undefined'].includes(value.trim().toLowerCase());
const normalized = (value: string) => value.trim().toLocaleLowerCase('vi');

export function parseCsv(bytes: Buffer, _fileName = 'input.csv') {
  if (!bytes.length) throw new Error('File CSV rỗng.');
  if (bytes.length > 50 * 1024 * 1024) throw new Error('Bản đầu hỗ trợ CSV tối đa 50 MB. Hãy chia file lớn thành các phần.');
  const warnings: string[] = [];
  let text: string;
  if (bytes[0] === 0xff && bytes[1] === 0xfe) text = new TextDecoder('utf-16le').decode(bytes);
  else if (bytes[0] === 0xfe && bytes[1] === 0xff) text = new TextDecoder('utf-16be').decode(bytes);
  else {
    try { text = new TextDecoder('utf-8', { fatal: true }).decode(bytes); }
    catch {
      text = new TextDecoder('windows-1258').decode(bytes);
      warnings.push('File không phải UTF-8; đang đọc theo Windows-1258. Kiểm tra chữ trong bản xem trước, hoặc lưu CSV UTF-8 rồi nhập lại.');
    }
  }
  text = text.replace(/^\uFEFF/, '');
  const parsed = Papa.parse<string[]>(text, { dynamicTyping: false, skipEmptyLines: false });
  const fatal = parsed.errors.filter(e => e.code !== 'UndetectableDelimiter');
  if (fatal.length) throw new Error('CSV lỗi cấu trúc: ' + fatal.slice(0, 3).map(e => e.message).join('; '));
  const records = parsed.data;
  if (/[\r\n]$/.test(text) && records.at(-1)?.length === 1 && records.at(-1)?.[0] === '') records.pop();
  const originalColumns = records.shift() ?? [];
  if (!originalColumns.length || originalColumns.every(c => !c.trim())) throw new Error('CSV không có tiêu đề cột hợp lệ.');
  const columns = originalColumns.map((column, index) => column.trim() ? column : `Unnamed:${index}`);
  if (originalColumns.some(c => !c.trim())) warnings.push('Có cột không tên; dùng tên Unnamed:n trong ứng dụng và giữ nguyên tiêu đề gốc khi xuất CSV.');
  if (new Set(columns.map(normalized)).size !== columns.length) throw new Error('CSV có tên cột trùng nhau. Hãy đổi tên để có thể chọn cột chính xác.');
  const collision = columns.filter(c => (OUTPUT_COLUMNS as readonly string[]).includes(normalized(c)));
  if (collision.length) throw new Error('Cột đầu vào trùng cột kết quả: ' + collision.join(', ') + '. Hãy đổi tên cột cũ trước khi chạy.');
  if (columns.some(column => normalized(column) === 'source_row_id')) {
    warnings.push('Cột source_row_id có sẵn sẽ được giữ dưới tên input_source_row_id (thêm hậu tố nếu trùng) khi xuất. Cột source_row_id mới đánh số dòng gốc từ 1 đến hết.');
  }
  if (!records.length) throw new Error('CSV chỉ có tiêu đề, chưa có dòng dữ liệu.');
  if (records.length > 200_000) throw new Error('Bản đầu hỗ trợ tối đa 200.000 dòng mỗi file.');
  const rows = records.map((values, i) => {
    if (values.length === 1 && values[0] === '') values = columns.map(() => '');
    if (values.length !== columns.length) throw new Error(`Dòng dữ liệu ${i + 1} có ${values.length} ô nhưng tiêu đề có ${columns.length} cột. Kiểm tra dấu phân cách/dấu ngoặc kép.`);
    return Object.fromEntries(columns.map((key, j) => [key, values[j]]));
  });
  return { columns, originalColumns, rows, warnings };
}

export function buildDataset(bytes: Buffer, fileName: string): StoredDataset {
  const parsed = parseCsv(bytes, fileName);
  return { ...parsed, id: createHash('sha256').update(bytes).digest('hex'), fileName,
    rowCount: parsed.rows.length, preview: parsed.rows.slice(0, 5), createdAt: new Date().toISOString() };
}

export function splitImageUrls(value: string): { urls: string[]; notes: string[] } {
  const urls: string[] = [], notes: string[] = [];
  for (let raw of value.split('|')) {
    if (missing(raw)) continue;
    raw = raw.trim().replace(/^(https?):\/(?!\/)/i, '$1://').replaceAll(' ', '%20');
    try {
      const parsed = new URL(raw);
      if (!['http:', 'https:'].includes(parsed.protocol) || !parsed.hostname || parsed.username || parsed.password) throw new Error();
      if (!urls.includes(raw)) urls.push(raw);
    } catch { notes.push('URL ảnh không hợp lệ: ' + raw.slice(0, 160)); }
  }
  return { urls, notes };
}

function candidateRows(dataset: StoredDataset, input: JobInput): SelectedRow[] {
  if (!input || input.datasetId !== dataset.id) throw new Error('Không tìm thấy dữ liệu đầu vào.');
  const { designColumn, thumbnailColumn } = input.mapping;
  if (!designColumn && !thumbnailColumn) throw new Error('Chọn ít nhất một cột design hoặc thumbnail.');
  for (const column of [designColumn, thumbnailColumn]) if (column && !dataset.columns.includes(column)) throw new Error('Cột ảnh không tồn tại: ' + column);
  const { startRow, endRow, filters } = input.selection;
  const from = startRow ?? 1, to = endRow ?? dataset.rowCount;
  if (![from, to].every(Number.isInteger) || from < 1 || to > dataset.rowCount || from > to) throw new Error(`Khoảng dòng phải nằm trong 1–${dataset.rowCount} và dòng bắt đầu không vượt dòng kết thúc.`);
  if (!Array.isArray(filters) || filters.length > 30) throw new Error('Chỉ hỗ trợ tối đa 30 điều kiện lọc.');
  const operators = ['equals', 'not_equals', 'contains', 'not_contains', 'in', 'is_empty', 'not_empty'];
  for (const f of filters) if (!dataset.columns.includes(f.column) || !operators.includes(f.operator)) throw new Error('Điều kiện lọc chưa hợp lệ.');
  return dataset.rows.flatMap((cells, i) => {
    const sourceRow = i + 1;
    if (sourceRow < from || sourceRow > to) return [];
    const matches = filters.every(f => {
      const left = normalized(cells[f.column]), right = normalized(f.value ?? '');
      switch (f.operator) {
        case 'equals': return left === right;
        case 'not_equals': return left !== right;
        case 'contains': return left.includes(right);
        case 'not_contains': return !left.includes(right);
        case 'in': return (f.value ?? '').split(/[,;\n]/).map(normalized).includes(left);
        case 'is_empty': return left === '';
        case 'not_empty': return left !== '';
      }
    });
    if (!matches) return [];
    const design = designColumn ? cells[designColumn] : '';
    const useThumbnail = missing(design);
    let imageValue = useThumbnail ? (thumbnailColumn ? cells[thumbnailColumn] : '') : design;
    const notes: string[] = [];
    if (useThumbnail && !missing(imageValue)) notes.push('Thiếu design, dùng thumbnail làm ảnh đầu vào');
    if (!useThumbnail) {
      try {
        if (new URL(imageValue).hostname.endsWith('teepublic.com') && !imageValue.includes('|')) {
          const fragment = dataset.columns.filter(c => /^unnamed:\s*\d+$/i.test(c.trim())).map(c => cells[c]).find(v => /^s_\d+\.jpg$/.test(v));
          if (fragment) { imageValue += ',' + fragment; notes.push('Ghép phần URL TeePublic bị tách cột'); }
        }
      } catch { /* validation below produces the user-facing note */ }
      for (const column of dataset.columns.filter(c => /^unnamed:\s*\d+$/i.test(c.trim()))) {
        for (const recovered of cells[column].match(/https?:\/\/[^\s;|]+/g) ?? []) {
          if (!imageValue.split('|').includes(recovered)) {
            imageValue += '|' + recovered;
            notes.push('Thu hồi URL ảnh từ cột dư không tên');
          }
        }
      }
    }
    const parsed = splitImageUrls(imageValue);
    notes.push(...parsed.notes);
    if (!parsed.urls.length) notes.push('Không có URL ảnh hợp lệ để phân loại');
    return [{ sourceRow, cells, urls: parsed.urls, notes }];
  });
}

export function planSelection(dataset: StoredDataset, input: JobInput) {
  const candidates = candidateRows(dataset, input);
  const enabled = input.selection.dropDuplicateImageRows;
  if (enabled !== undefined && typeof enabled !== 'boolean') throw new Error('Tùy chọn bỏ dòng trùng chưa hợp lệ.');
  const rows: SelectedRow[] = [], duplicates: DuplicateImageRow[] = [];
  // Compare exactly the URL strings selected for inference. Do not compare
  // image pixels, remove query parameters, or fold path/query letter case.
  // A row without a valid URL is never considered a duplicate of another blank.
  const firstOwner = new Map<string, number>();
  for (const row of candidates) {
    if (enabled && row.urls.length && row.urls.every(url => firstOwner.has(url))) {
      duplicates.push({ sourceRow: row.sourceRow,
        duplicateOf: [...new Set(row.urls.map(url => firstOwner.get(url)!))] });
      continue;
    }
    rows.push(row);
    for (const url of row.urls) if (!firstOwner.has(url)) firstOwner.set(url, row.sourceRow);
  }
  return { rows, duplicates, matchedRows: candidates.length };
}

export function selectRows(dataset: StoredDataset, input: JobInput): SelectedRow[] {
  return planSelection(dataset, input).rows;
}

export function previewSelection(dataset: StoredDataset, input: JobInput): SelectionPreview {
  const { rows, duplicates, matchedRows } = planSelection(dataset, input);
  const warnings: string[] = [];
  if (!rows.length) warnings.push('Không có dòng nào khớp phạm vi và điều kiện lọc.');
  const rowsWithoutImages = rows.filter(r => !r.urls.length).length;
  if (rowsWithoutImages) warnings.push(`${rowsWithoutImages} dòng không có URL ảnh hợp lệ; sẽ để trống nhãn và ghi note.`);
  return { selectedRows: rows.length, totalRows: dataset.rowCount,
    uniqueImages: new Set(rows.flatMap(r => r.urls)).size, rowsWithoutImages, warnings,
    matchedRows, duplicateRows: duplicates.length, duplicateExamples: duplicates.slice(0, 10) };
}
