import { safeStorage } from 'electron';
import { existsSync, readFileSync, writeFileSync, renameSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { randomUUID } from 'node:crypto';
import type { Settings } from '../shared/contracts.js';
import { validateSettings } from './transport.js';

const defaults: Settings = { endpointUrl: '', apiKey: '', backendType: 'pod', batchSize: 32, saveAnnotations: false };
export class SettingsStore {
  constructor(private filePath: string) {}
  get(): Settings {
    if (!existsSync(this.filePath)) return { ...defaults };
    const record = JSON.parse(readFileSync(this.filePath, 'utf8'));
    let apiKey = '';
    if (record.encryptedKey && safeStorage.isEncryptionAvailable()) {
      try { apiKey = safeStorage.decryptString(Buffer.from(record.encryptedKey, 'base64')); } catch { /* another Windows user cannot decrypt this key */ }
    }
    return { ...defaults, endpointUrl: record.endpointUrl ?? '', backendType: record.backendType ?? 'pod',
      batchSize: record.batchSize ?? 32, saveAnnotations: Boolean(record.saveAnnotations), apiKey };
  }
  save(value: Settings): Settings {
    const settings = validateSettings(value);
    if (!safeStorage.isEncryptionAvailable()) throw new Error('Windows chưa cung cấp bộ lưu khóa an toàn. Chưa lưu API key; kiểm tra tài khoản Windows rồi mở lại ứng dụng.');
    const { apiKey, ...publicSettings } = settings;
    const record = { ...publicSettings, encryptedKey: safeStorage.encryptString(apiKey).toString('base64') };
    mkdirSync(dirname(this.filePath), { recursive: true });
    const temp = this.filePath + '.' + randomUUID() + '.tmp';
    writeFileSync(temp, JSON.stringify(record, null, 2));
    renameSync(temp, this.filePath);
    return settings;
  }
}
