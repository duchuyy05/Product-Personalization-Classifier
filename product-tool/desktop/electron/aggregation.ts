import Papa from 'papaparse';
import type { ImageResult } from '../shared/contracts.js';
import { OUTPUT_COLUMNS } from '../shared/contracts.js';
import type { SelectedRow, StoredDataset } from './types.js';

const unique = (values: string[]) => [...new Set(values.filter(Boolean))];
const sourceRowIdColumn = 'source_row_id';
const normalizedColumn = (value: string) => value.trim().toLocaleLowerCase('vi');

function exportInputColumns(dataset: StoredDataset) {
  const used = new Set([sourceRowIdColumn, ...OUTPUT_COLUMNS, ...dataset.columns].map(normalizedColumn));
  return dataset.columns.map((inputKey, index) => {
    let outputKey = inputKey;
    let label = dataset.originalColumns?.[index] ?? inputKey;
    if (normalizedColumn(inputKey) === sourceRowIdColumn) {
      let suffix = 1;
      outputKey = 'input_source_row_id';
      while (used.has(normalizedColumn(outputKey))) outputKey = `input_source_row_id_${++suffix}`;
      used.add(normalizedColumn(outputKey));
      label = outputKey;
    }
    return { inputKey, outputKey, label };
  });
}

const stringList = (value: unknown): string[] => {
  if (typeof value === 'string') { try { value = JSON.parse(value); } catch { return value ? [String(value)] : []; } }
  if (!Array.isArray(value)) return [];
  return value.map(v => typeof v === 'string' ? v : (v && typeof v === 'object' && 'text' in v ? String(v.text) : '')).filter(Boolean);
};
export function aggregateProduct(urls: string[], results: Map<string, ImageResult>, notes: string[] = []): Record<string, string> {
  const values = Object.fromEntries(OUTPUT_COLUMNS.map(c => [c, '']));
  const available = urls.map(url => results.get(url)).filter((r): r is ImageResult => Boolean(r));
  const good = available.filter(r => r.status === 'ok');
  const failed = available.length - good.length, pending = urls.length - available.length;
  const messages = [...notes, ...available.map(r => r.note ?? '').filter(Boolean)];
  const signals = ['text_detected', 'personal_name_detected', 'human_face_detected', 'signature_detected', 'ai_face_detected', 'religious_art_detected'];
  for (const key of signals) {
    const yes = good.some(r => r[key] === 'yes');
    values[key] = yes ? 'yes' : (good.length && !pending ? 'no' : '');
  }
  const positive = good.some(r => r.predicted_label === 'personalized');
  values.predicted_label = positive ? 'personalized' : (good.length && !pending ? 'fixed' : '');
  values.detected_text = unique(good.map(r => r.detected_text ?? '')).join('\n\n').slice(0, 100);
  values.detected_names = JSON.stringify(unique(good.flatMap(r => stringList(r.detected_names))));
  values.eligible_names = JSON.stringify(unique(good.flatMap(r => stringList(r.eligible_names))));
  if (!good.length) { values.detected_names = ''; values.eligible_names = ''; }
  if (!urls.length) messages.push('Không có URL ảnh hợp lệ để phân loại');
  else if (!good.length && !pending) messages.push('Không đọc được ảnh để phân loại');
  if (failed) messages.push(`${failed} ảnh không đọc được; kết quả dựa trên phần ảnh đọc được`);
  if (pending) messages.push(`Còn ${pending} ảnh chưa xử lý`);
  values.note = unique(messages).join(' | ');
  return values;
}

export function exportRecords(dataset: StoredDataset, selected: SelectedRow[], results: Map<string, ImageResult>, excludedSourceRows: number[] = []): Record<string, string>[] {
  const lookup = new Map(selected.map(row => [row.sourceRow, row]));
  const excluded = new Set(excludedSourceRows);
  const inputColumns = exportInputColumns(dataset);
  return dataset.rows.flatMap((cells, index) => {
    if (excluded.has(index + 1)) return [];
    const selectedRow = lookup.get(index + 1);
    const output = selectedRow ? aggregateProduct(selectedRow.urls, results, selectedRow.notes)
      : { ...Object.fromEntries(OUTPUT_COLUMNS.map(c => [c, ''])), note: 'Ngoài phạm vi được chọn cho lần chạy này' };
    const originalCells = Object.fromEntries(inputColumns.map(column => [column.outputKey, cells[column.inputKey] ?? '']));
    return [{ [sourceRowIdColumn]: String(index + 1), ...originalCells, ...output }];
  });
}
export function serializeOutput(dataset: StoredDataset, selected: SelectedRow[], results: Map<string, ImageResult>, excludedSourceRows: number[] = []): string {
  const records = exportRecords(dataset, selected, results, excludedSourceRows);
  const inputColumns = exportInputColumns(dataset);
  const columns = [sourceRowIdColumn, ...inputColumns.map(column => column.outputKey), ...OUTPUT_COLUMNS];
  const headers = [sourceRowIdColumn, ...inputColumns.map(column => column.label), ...OUTPUT_COLUMNS];
  return '\uFEFF' + Papa.unparse({ fields: headers, data: records.map(row => columns.map(c => row[c] ?? '')) }, { newline: '\r\n' });
}
