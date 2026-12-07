import { contextBridge, ipcRenderer } from 'electron';

const invoke = (channel: string, ...args: unknown[]) => ipcRenderer.invoke(channel, ...args);
contextBridge.exposeInMainWorld('productTool', {
  getSettings: () => invoke('settings:get'),
  saveSettings: (value: unknown) => invoke('settings:save', value),
  checkConnection: () => invoke('connection:check'),
  importCsv: () => invoke('csv:import'),
  previewSelection: (input: unknown) => invoke('selection:preview', input),
  startJob: (input: unknown) => invoke('job:start', input),
  listJobs: () => invoke('job:list'),
  getJob: (id: string) => invoke('job:get', id),
  pauseJob: (id: string) => invoke('job:pause', id),
  resumeJob: (id: string) => invoke('job:resume', id),
  exportJob: (id: string) => invoke('job:export', id),
  openOutput: (id: string) => invoke('job:open-output', id),
  onJobUpdate: (callback: (job: unknown) => void) => {
    const listener = (_event: unknown, job: unknown) => callback(job);
    ipcRenderer.on('job:update', listener);
    return () => { ipcRenderer.removeListener('job:update', listener); };
  },
});
