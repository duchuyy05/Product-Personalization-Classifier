import assert from 'node:assert/strict';
import test from 'node:test';
import Papa from 'papaparse';
import { exportRecords, serializeOutput } from '../electron/aggregation.js';
import { buildDataset, selectRows } from '../electron/csv.js';
import { OUTPUT_COLUMNS, type ImageResult, type JobInput } from '../shared/contracts.js';

const fixed = (url: string): ImageResult => ({ image_url: url, status: 'ok', predicted_label: 'fixed', note: '' });

function inputFor(dataset: ReturnType<typeof buildDataset>, extra: Partial<JobInput['selection']> = {}): JobInput {
  return { datasetId: dataset.id, mapping: { designColumn: 'design', thumbnailColumn: null },
    selection: { startRow: null, endRow: null, filters: [], ...extra } };
}

test('source_row_id follows all original data rows, including rows outside range and filters', () => {
  const dataset = buildDataset(Buffer.from('sku,brand,design\r\n0001,B,https://example.com/a.png\r\n0002,A,https://example.com/b.png\r\n0003,B,https://example.com/c.png\r\n0004,A,https://example.com/d.png\r\n'), 'source.csv');
  const request = inputFor(dataset, { startRow: 2, endRow: 4,
    filters: [{ id: 'filter', column: 'brand', operator: 'equals', value: 'A' }] });
  const selected = selectRows(dataset, request).reverse();
  const results = new Map<string, ImageResult>([
    ['https://example.com/b.png', fixed('https://example.com/b.png')],
    ['https://example.com/d.png', { image_url: 'https://example.com/d.png', status: 'download_error', note: 'HTTP 403' }],
  ]);
  const records = exportRecords(dataset, selected, results);
  assert.deepEqual(records.map(row => row.source_row_id), ['1', '2', '3', '4']);
  assert.deepEqual(records.map(row => row.sku), ['0001', '0002', '0003', '0004']);
  assert.equal(records[1].predicted_label, 'fixed');
  assert.equal(records[0].predicted_label, '');
  assert.match(records[2].note, /Ngoài phạm vi/);
  assert.match(records[3].note, /403/);
  assert.equal(Object.keys(records[0])[0], 'source_row_id');
});

test('CSV exports one generated identifier column and preserves original headers and quoted source cells', () => {
  const source = '\uFEFFSKU,design,Notes,\r\n0001,https://example.com/a.png,"one, two",NA\r\n0002,,"line one\r\nline two",null\r\n';
  const dataset = buildDataset(Buffer.from(source), 'quoted.csv');
  const selected = selectRows(dataset, inputFor(dataset));
  const output = serializeOutput(dataset, selected, new Map());
  const rows = Papa.parse<string[]>(output.slice(1)).data;
  assert.ok(output.startsWith('\uFEFF'));
  assert.deepEqual(rows[0], ['source_row_id', 'SKU', 'design', 'Notes', '', ...OUTPUT_COLUMNS]);
  assert.equal(rows[0].filter(value => value === 'source_row_id').length, 1);
  assert.deepEqual(rows.slice(1).map(row => row[0]), ['1', '2']);
  assert.deepEqual(rows[1].slice(1, 5), ['0001', 'https://example.com/a.png', 'one, two', 'NA']);
  assert.deepEqual(rows[2].slice(1, 5), ['0002', '', 'line one\r\nline two', 'null']);
  assert.equal(OUTPUT_COLUMNS.length, 11, 'Model fields do not gain a row-identifier field');
});

test('existing source_row_id values are preserved under an explicit export alias', () => {
  const dataset = buildDataset(Buffer.from('source_row_id,design\r\n000042,https://example.com/a.png\r\nNA,https://example.com/b.png\r\n'), 'with-id.csv');
  const original = structuredClone(dataset.rows);
  assert.ok(dataset.warnings.some(message => message.includes('input_source_row_id')));
  const selected = selectRows(dataset, inputFor(dataset));
  const records = exportRecords(dataset, selected, new Map());
  assert.deepEqual(records.map(row => row.source_row_id), ['1', '2']);
  assert.deepEqual(records.map(row => row.input_source_row_id), ['000042', 'NA']);
  assert.deepEqual(dataset.rows, original, 'Export must not mutate the stored source data');
  const rows = Papa.parse<string[]>(serializeOutput(dataset, selected, new Map()).slice(1)).data;
  assert.deepEqual(rows[0].slice(0, 3), ['source_row_id', 'input_source_row_id', 'design']);
});

test('source identifier aliases avoid existing names using case-insensitive unique suffixes', () => {
  const dataset = buildDataset(Buffer.from(' Source_Row_ID ,INPUT_SOURCE_ROW_ID,input_source_row_id_2,design\r\nold-id,keep-1,keep-2,https://example.com/a.png\r\n'), 'collision.csv');
  const output = exportRecords(dataset, selectRows(dataset, inputFor(dataset)), new Map())[0];
  assert.equal(output.source_row_id, '1');
  assert.equal(output.input_source_row_id_3, 'old-id');
  assert.equal(output.INPUT_SOURCE_ROW_ID, 'keep-1');
  assert.equal(output.input_source_row_id_2, 'keep-2');
  const headers = Papa.parse<string[]>(serializeOutput(dataset, [], new Map()).slice(1)).data[0];
  assert.equal(new Set(headers.map(header => header.trim().toLowerCase())).size, headers.length);
});

test('datasets restored from history without originalColumns also export stable source row identifiers', () => {
  const dataset = buildDataset(Buffer.from('design\r\nhttps://example.com/a.png\r\nhttps://example.com/b.png\r\n'), 'legacy.csv');
  delete dataset.originalColumns;
  const rows = Papa.parse<string[]>(serializeOutput(dataset, [], new Map()).slice(1)).data;
  assert.deepEqual(rows[0].slice(0, 2), ['source_row_id', 'design']);
  assert.deepEqual(rows.slice(1).map(row => row[0]), ['1', '2']);
});
