"""Input limits: real PNG parsing, bounded preprocessing, and cache upgrades."""
from __future__ import annotations

import io
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
import warnings
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.engine import PersistentEngine
from backend.service import BatchService
from backend.settings import Settings


def header_only_png(width, height):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", b"") + chunk(b"IEND", b"")


class ImageLimitTests(unittest.TestCase):
    def test_default_limits_and_environment_overrides(self):
        cfg = Settings()
        self.assertEqual(cfg.max_download_mb, 100)
        self.assertEqual(cfg.max_source_pixels, 250_000_000)
        self.assertEqual(cfg.download_deadline_seconds, 30)
        self.assertEqual(cfg.read_timeout_seconds, 8)
        with patch.dict(os.environ, {"APP_MODE": "serverless", "WORKER_MODE": "mock",
                                    "WORKER_MAX_DOWNLOAD_MB": "150", "WORKER_MAX_SOURCE_PIXELS": "300000000",
                                    "WORKER_DOWNLOAD_DEADLINE_SECONDS": "45", "WORKER_READ_TIMEOUT_SECONDS": "10"}):
            actual = Settings.from_env()
            actual.validate(http=False)
            self.assertEqual(actual.image_limits(), {"max_download_mb": 150, "max_source_pixels": 300_000_000,
                                                     "download_deadline_seconds": 45, "read_timeout_seconds": 10})

    def test_invalid_limits_are_rejected_at_startup(self):
        for changes in ({"max_download_mb": 0}, {"max_download_mb": 513}, {"max_source_pixels": 0},
                        {"max_source_pixels": 500_000_001}, {"read_timeout_seconds": 0},
                        {"read_timeout_seconds": float("nan")}, {"download_deadline_seconds": 1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(Settings(), **changes).validate(http=False)

    def test_pillow_accepts_200_megapixel_header_without_allocating_image(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS):
            engine = PersistentEngine(Settings(data_dir=Path(directory), worker_mode="mock"))
            engine.initialize()
            try:
                self.assertEqual(Image.MAX_IMAGE_PIXELS, 250_000_000)
                self.assertEqual(engine.ctx.cfg.max_source_pixels, 250_000_000)
                self.assertEqual(engine.ctx.cfg.max_download_mb, 100)
                self.assertEqual(engine.ctx.cfg.prepared_max_side, 1600)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    # Opening only reads headers: no 200-million-pixel buffer.
                    with Image.open(io.BytesIO(header_only_png(20_000, 10_000))) as image:
                        self.assertEqual(image.size, (20_000, 10_000))
                    with self.assertRaises(Image.DecompressionBombWarning):
                        Image.open(io.BytesIO(header_only_png(26_000, 10_000)))
            finally:
                engine.close()

    def test_large_decodes_are_serialized_while_small_decodes_overlap(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS):
            engine = PersistentEngine(Settings(data_dir=Path(directory), worker_mode="mock"))
            engine.initialize()
            try:
                for dimensions, expected in (((10_000, 10_000), 1), ((100, 100), 3)):
                    lock = threading.Lock()
                    active = peak = 0
                    start = threading.Barrier(3)
                    entered = threading.Barrier(3) if expected == 3 else None
                    def decode(_):
                        nonlocal active, peak
                        start.wait(timeout=2)
                        with engine.ctx.decode_guard(*dimensions):
                            with lock:
                                active += 1
                                peak = max(peak, active)
                            if entered is not None:
                                entered.wait(timeout=2)
                            else:
                                time.sleep(.01)
                            with lock:
                                active -= 1
                    with ThreadPoolExecutor(max_workers=3) as pool:
                        list(pool.map(decode, range(3)))
                    self.assertEqual(peak, expected)
            finally:
                engine.close()

    def _check_limit_cache_upgrade(self, before, after, payload):
        calls = []
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def raise_for_status(self): pass
            def iter_content(self, size):
                for start in range(0, len(payload), size):
                    yield payload[start:start + size]
        class Session:
            def get(self, url, **kwargs):
                calls.append(url)
                return Response()
        url = "https://example.com/large-image.png"
        with tempfile.TemporaryDirectory() as directory, patch.object(Image, "MAX_IMAGE_PIXELS", Image.MAX_IMAGE_PIXELS):
            previous_identity = previous_url_cache = None
            for index, options in enumerate((before, after)):
                cfg = Settings(data_dir=Path(directory), worker_mode="mock", app_mode="serverless", **options)
                engine = PersistentEngine(cfg, session_factory=Session)
                service = BatchService(cfg, engine=engine)
                service.start()
                try:
                    self.assertTrue(service.wait_ready(timeout=4)["ready"])
                    service.submit(f"limits-{index}", [{"url": url}])
                    result = service.wait(f"limits-{index}", timeout=4)
                    item = result["results"][0]
                    self.assertEqual(item["status"], "download_error" if index == 0 else "ok")
                    if index == 0:
                        previous_identity, previous_url_cache = engine.policy_version, engine.ctx.url_dir
                    else:
                        self.assertNotEqual(engine.policy_version, previous_identity)
                        self.assertNotEqual(engine.ctx.url_dir, previous_url_cache)
                        self.assertTrue(previous_url_cache.is_dir())
                        self.assertEqual(service.info()["image_input_limits"], cfg.image_limits())
                        service.submit("same-higher-limits", [{"url": url}])
                        self.assertEqual(service.wait("same-higher-limits", timeout=4)["results"][0]["status"], "ok")
                        self.assertEqual(calls, [url, url])
                finally:
                    service.close()

    def test_raising_byte_limit_reprocesses_cached_size_error_once(self):
        image = io.BytesIO()
        Image.new("RGB", (64, 48), "blue").save(image, format="PNG")
        # PNG permits trailing bytes. A small decoded image can exercise a real
        # 1 MiB transfer limit without allocating a huge synthetic pixel buffer.
        payload = image.getvalue() + b"\0" * (1024 * 1024)
        self._check_limit_cache_upgrade({"max_download_mb": 1}, {"max_download_mb": 2}, payload)

    def test_raising_pixel_limit_reprocesses_cached_pixel_error_once(self):
        image = io.BytesIO()
        Image.new("RGB", (64, 48), "blue").save(image, format="PNG")
        self._check_limit_cache_upgrade({"max_source_pixels": 2000}, {"max_source_pixels": 4000}, image.getvalue())


if __name__ == "__main__":
    unittest.main()
