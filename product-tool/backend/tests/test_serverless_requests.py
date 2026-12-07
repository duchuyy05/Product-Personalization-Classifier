"""Run with unittest; no GPU, network, model weights or RunPod credentials needed."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.serverless import handle_job
from backend.service import BatchService
from backend.settings import Settings
from backend.store import BatchConflict


URL = "https://example.com/product.jpg"


class ProbeService:
    settings = SimpleNamespace(info_wait_seconds=0.01)

    def __init__(self, state="loading"):
        self.state = state
        self.submissions = []
        self.waits = []

    def info(self):
        return {"service": "product-personalizer", "ready": self.state == "ready",
                "status": self.state, "engine_mode": "real", "message": "actual engine state"}

    def wait_ready(self, timeout):
        self.waits.append(timeout)
        return self.info()

    def submit(self, batch_id, images, save_annotations):
        self.submissions.append((batch_id, images, save_annotations))
        return {"batch_id": batch_id, "status": "completed", "results": []}


class FakeEngine:
    mode, model_version, policy_version, gpu_devices = "mock", "request-test", "request-test", []

    def __init__(self):
        self.calls = []

    def initialize(self):
        pass

    def process(self, urls, save_annotations, on_result, cancelled):
        self.calls.append(list(urls))
        for url in urls:
            on_result({"image_url": url, "status": "ok", "predicted_label": "fixed",
                       "engine_mode": "mock", "note": "TEST FIXTURE ONLY; no real inference"})

    def close(self):
        pass


class ServerlessRequestTests(unittest.TestCase):
    def test_console_defaults_report_actual_state_without_inference(self):
        for body in ({}, {"prompt": "Hello, world!"}, {"message": "Hello"}):
            for state in ("loading", "ready", "failed"):
                with self.subTest(body=body, state=state):
                    service = ProbeService(state)
                    result = handle_job({"input": body}, service=service)
                    self.assertEqual(result["status"], state)
                    self.assertEqual(result["ready"], state == "ready")
                    self.assertIs(result["inference_performed"], False)
                    self.assertEqual(result["request_kind"], "help")
                    self.assertEqual(result["message"], "actual engine state")
                    self.assertIn("request_examples", result)
                    self.assertNotIn("results", result)
                    self.assertEqual(service.submissions, [])
                    self.assertEqual(service.waits, [])

    def test_missing_input_is_a_console_probe(self):
        result = handle_job({"id": "console-job"}, service=ProbeService())
        self.assertIs(result["inference_performed"], False)

    def test_explicit_info_preserves_desktop_wait_behavior(self):
        service = ProbeService("ready")
        result = handle_job({"input": {"op": "info"}}, service=service)
        self.assertTrue(result["ready"])
        self.assertEqual(service.waits, [service.settings.info_wait_seconds])
        self.assertEqual(service.submissions, [])

    def test_explicit_help_does_not_wait_or_submit(self):
        service = ProbeService()
        result = handle_job({"input": {"op": "help"}}, service=service)
        self.assertEqual(result["request_kind"], "help")
        self.assertEqual(service.waits, [])
        self.assertEqual(service.submissions, [])

    def test_existing_desktop_infer_request_is_unchanged(self):
        service = ProbeService("ready")
        result = handle_job({"input": {"op": "infer", "batch_id": "desktop-1",
                                       "images": [{"url": URL}], "save_annotations": False}}, service=service)
        self.assertEqual(result["batch_id"], "desktop-1")
        self.assertEqual(service.submissions, [("desktop-1", [{"url": URL}], False)])

    def test_string_url_list_is_normalized(self):
        service = ProbeService()
        handle_job({"input": {"batch_id": "manual", "images": [URL, {"url": URL + "?v=2"}]}}, service=service)
        self.assertEqual(service.submissions[0][1], [{"url": URL}, {"url": URL + "?v=2"}])

    def test_missing_batch_id_uses_stable_safe_runpod_job_id(self):
        service = ProbeService()
        for job_id in ("job/with unsafe characters", "job/with unsafe characters", "another-job"):
            handle_job({"id": job_id, "input": {"images": [URL]}}, service=service)
        ids = [entry[0] for entry in service.submissions]
        self.assertEqual(ids[0], ids[1])
        self.assertNotEqual(ids[0], ids[2])
        self.assertRegex(ids[0], r"^runpod-[a-f0-9]{32}$")

    def test_incomplete_inference_never_becomes_a_status_probe(self):
        for body in ({"op": "infer"}, {"batch_id": "lost-images"}, {"save_annotations": True},
                     {"image_urls": [URL]}, {"prompt": "test", "batch_id": "lost-images"}):
            with self.subTest(body=body), patch("backend.serverless.get_service") as startup:
                with self.assertRaisesRegex(ValueError, "input.images"):
                    handle_job({"input": body})
                startup.assert_not_called()

    def test_invalid_images_rejected_before_model_startup(self):
        for images in (None, URL, {}, [], [None], [10], [{}], [{"url": None}], [" "],
                       [{"url": "x" * 8193}], [URL] * 129):
            with self.subTest(images=str(images)[:80]), patch("backend.serverless.get_service") as startup:
                with self.assertRaisesRegex(ValueError, "input.images"):
                    handle_job({"input": {"batch_id": "invalid", "images": images}})
                startup.assert_not_called()

    def test_invalid_top_level_request_rejected_before_startup(self):
        for job in (None, [], {"input": None}, {"input": URL}, {"input": []}, {"input": {"op": "unknown"}}):
            with self.subTest(job=job), patch("backend.serverless.get_service") as startup:
                with self.assertRaises(ValueError):
                    handle_job(job)
                startup.assert_not_called()

    def test_invalid_annotation_option_rejected(self):
        for option in ("false", 0, None):
            with self.subTest(option=option), patch("backend.serverless.get_service") as startup:
                with self.assertRaisesRegex(ValueError, "save_annotations"):
                    handle_job({"input": {"batch_id": "invalid", "images": [URL], "save_annotations": option}})
                startup.assert_not_called()

    def test_manual_inference_needs_client_id_or_runpod_id(self):
        with self.assertRaisesRegex(ValueError, "batch_id"):
            handle_job({"input": {"images": [URL]}}, service=ProbeService())

    def test_invalid_batch_ids_rejected_before_service_lookup(self):
        for batch_id in (None, "", 1, "../unsafe", "x" * 129):
            with self.subTest(batch_id=batch_id), patch("backend.serverless.get_service") as startup:
                with self.assertRaisesRegex(ValueError, "batch_id"):
                    handle_job({"input": {"batch_id": batch_id, "images": [URL]}})
                startup.assert_not_called()

    def test_actual_service_preserves_idempotence_and_conflicts(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = FakeEngine()
            service = BatchService(Settings(data_dir=Path(directory), worker_mode="mock", app_mode="serverless"), engine=engine)
            service.start()
            try:
                self.assertTrue(service.wait_ready(timeout=2)["ready"])
                request = {"id": "repeat-job", "input": {"images": [URL]}}
                first = handle_job(request, service=service)
                second = handle_job(request, service=service)
                self.assertEqual(first["status"], "completed")
                self.assertEqual(first["completed"], 1)
                self.assertEqual(second["results"], first["results"])
                self.assertEqual(engine.calls, [[URL]])
                with self.assertRaises(BatchConflict):
                    handle_job({"id": "repeat-job", "input": {"images": [URL + "?changed=1"]}}, service=service)
            finally:
                service.close()


if __name__ == "__main__":
    unittest.main()
