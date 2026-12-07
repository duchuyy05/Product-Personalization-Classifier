"""Regression for HTTPS virtual hosts and the two URL-error cache layers."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.engine import PersistentEngine
from backend.security import IMAGE_TRANSPORT_VERSION, PublicImageSession, UnsafeURL
from backend.service import BatchService
from backend.settings import Settings
from backend.store import BatchStore


class WireSocket:
    def __init__(self, *, status=200, location=None):
        self.sent = bytearray()
        self.closed = False
        extra = f"Location: {location}\r\n" if location else ""
        self.response = f"HTTP/1.1 {status} Test\r\n{extra}Content-Length: 3\r\n\r\nPNG".encode("ascii")

    def sendall(self, data):
        self.sent.extend(data)

    def makefile(self, *args, **kwargs):
        return io.BytesIO(self.response)

    def settimeout(self, timeout):
        pass

    def close(self):
        self.closed = True


class ImageTransportTests(unittest.TestCase):
    def test_wire_host_headers_use_scheme_default_ports(self):
        for url, host, port, tls in (
            ("https://cdn.printway.io/local/image.png?download=yes", "cdn.printway.io", 443, True),
            ("https://example.com:443/a", "example.com", 443, True),
            ("https://example.com:8443/a", "example.com:8443", 8443, True),
            ("http://example.com/a", "example.com", 80, False),
            ("http://example.com:8080/a", "example.com:8080", 8080, False),
            ("https://b\u00fccher.example/a", "xn--bcher-kva.example", 443, True),
        ):
            with self.subTest(url=url):
                wire = WireSocket()
                with patch("backend.security.socket.create_connection", return_value=wire) as connect, \
                     patch("backend.security.ssl.create_default_context") as context:
                    context.return_value.wrap_socket.return_value = wire
                    with PublicImageSession(resolver=lambda *args: ["8.8.8.8"]).get(url) as response:
                        response.raise_for_status()
                        self.assertEqual(b"".join(response.iter_content(16)), b"PNG")
                    headers = wire.sent.decode("ascii").split("\r\n")
                    self.assertIn("Host: " + host, headers)
                    self.assertEqual(sum(line.lower().startswith("host:") for line in headers), 1)
                    self.assertEqual(connect.call_args.args[0], ("8.8.8.8", port))
                    if tls:
                        self.assertEqual(context.return_value.wrap_socket.call_args.kwargs["server_hostname"], host.split(":")[0])
                    else:
                        context.assert_not_called()
                    self.assertTrue(wire.closed)

    def test_redirect_checks_each_host_and_preserves_https_host_format(self):
        wires = [WireSocket(status=302, location="https://images.example.com/final.png"), WireSocket()]
        with patch("backend.security.socket.create_connection", side_effect=wires), \
             patch("backend.security.ssl.create_default_context") as context:
            context.return_value.wrap_socket.side_effect = lambda sock, **kwargs: sock
            with PublicImageSession(resolver=lambda *args: ["8.8.8.8"]).get("https://example.com/start") as response:
                self.assertEqual(response.response.status, 200)
        self.assertIn(b"\r\nHost: example.com\r\n", wires[0].sent)
        self.assertIn(b"\r\nHost: images.example.com\r\n", wires[1].sent)
        self.assertTrue(all(wire.closed for wire in wires))

    def test_redirect_to_private_network_still_rejected(self):
        wire = WireSocket(status=302, location="http://127.0.0.1/private")
        with patch("backend.security.socket.create_connection", return_value=wire) as connect, \
             patch("backend.security.ssl.create_default_context") as context:
            context.return_value.wrap_socket.return_value = wire
            with self.assertRaises(UnsafeURL):
                PublicImageSession(resolver=lambda *args: ["8.8.8.8"]).get("https://example.com/start")
            self.assertEqual(connect.call_count, 1)

    def test_upgrade_bypasses_legacy_false_404_in_both_caches(self):
        image = io.BytesIO()
        Image.new("RGB", (40, 30), "blue").save(image, format="PNG")
        payload = image.getvalue()
        calls = []

        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def raise_for_status(self): pass
            def iter_content(self, size): yield payload

        class Session:
            def get(self, url, **kwargs):
                calls.append(url)
                return Response()

        url = "https://example.com/previously-false-404.png"
        with tempfile.TemporaryDirectory() as directory:
            cfg = Settings(data_dir=Path(directory), worker_mode="mock", app_mode="serverless")
            engine = PersistentEngine(cfg, session_factory=Session)
            old_policy = engine.policy_version.split("-" + IMAGE_TRANSPORT_VERSION)[0]
            legacy_error = {"image_url": url, "status": "download_error", "predicted_label": "",
                            "note": "Image server returned HTTP 404"}
            old_url_dir = Path(directory) / "engine/shared/urls"
            old_url_dir.mkdir(parents=True)
            old_file = old_url_dir / (hashlib.sha256(url.encode()).hexdigest() + ".json")
            old_file.write_text(json.dumps(legacy_error), encoding="utf-8")
            old_store = BatchStore(Path(directory) / "batches.sqlite3")
            old_store.open()
            try:
                old_info = {"model_version": engine.model_version, "policy_version": old_policy, "engine_mode": "mock"}
                old_store.create("before-upgrade", [url], False, old_info)
                old_store.save_result("before-upgrade", legacy_error)
                old_store.set_status("before-upgrade", "completed")
            finally:
                old_store.close()
            service = BatchService(cfg, engine=engine)
            service.start()
            try:
                self.assertTrue(service.wait_ready(timeout=4)["ready"])
                self.assertEqual(engine.ctx.url_dir, old_url_dir / IMAGE_TRANSPORT_VERSION / engine.input_profile)
                self.assertTrue(old_file.exists(), "Upgrade must not delete old history/cache")
                service.submit("after-upgrade", [{"url": url}])
                result = service.wait("after-upgrade", timeout=4)
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["results"][0]["status"], "ok")
                self.assertEqual(result["results"][0]["engine_mode"], "mock")
                self.assertEqual(calls, [url])
                service.submit("cached-after-upgrade", [{"url": url}])
                self.assertEqual(service.wait("cached-after-upgrade", timeout=4)["status"], "completed")
                self.assertEqual(calls, [url], "Successful new transport results must still be cached")
                self.assertEqual(service.info()["image_transport_version"], IMAGE_TRANSPORT_VERSION)
            finally:
                service.close()


if __name__ == "__main__":
    unittest.main()
