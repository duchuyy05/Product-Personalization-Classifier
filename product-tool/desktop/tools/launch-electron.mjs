import { createRequire } from 'node:module';
import { spawn } from 'node:child_process';

const require = createRequire(import.meta.url);
const env = { ...process.env };
delete env.ELECTRON_RUN_AS_NODE;
const child = spawn(require('electron'), ['.'], { stdio: 'inherit', env });
child.on('exit', (code, signal) => {
  if (signal) {
    console.error(`[ELECTRON_STOPPED] Tiến trình ứng dụng bị dừng bởi ${signal}.`);
    process.exit(1);
  }
  if (code === 0) {
    console.info('[ELECTRON_EXIT] Ứng dụng đã kết thúc bình thường. Nếu bạn vừa đóng cửa sổ hoặc đã có phiên khác đang mở thì đây là hành vi bình thường.');
  } else {
    console.error(`[ELECTRON_ERROR] Ứng dụng thoát với mã ${code ?? 'không xác định'}. Xem thông báo phía trên để biết nguyên nhân.`);
  }
  process.exit(code ?? 1);
});
child.on('error', error => { console.error(error.message); process.exit(1); });
