from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from contextlib import nullcontext

from .security import IMAGE_TRANSPORT_VERSION, PublicImageSession, checked_url


PUBLIC_FIELDS = [
    "text_detected", "detected_text", "personal_name_detected", "detected_names", "eligible_names",
    "human_face_detected", "signature_detected", "ai_face_detected", "religious_art_detected",
    "predicted_label", "note",
]
MOCK_NOTICE = "MOCK TEST ONLY: no OCR or vision model was run; these are fixture results."


def core_path() -> Path:
    for parent in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
        path = parent / "multimodel_product_core.py"
        if path.is_file():
            return path
    raise RuntimeError("multimodel_product_core.py is missing from the worker image")


def load_core():
    name = "multimodel_product_core"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, core_path())
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def public_result(result: dict, mode: str) -> dict:
    status = result.get("status", "model_error")
    if status not in {"ok", "download_error", "model_error"}:
        raise RuntimeError("Engine returned a non-terminal image status")
    answer = {field: result.get(field, [] if field in {"detected_names", "eligible_names"} else "")
              for field in PUBLIC_FIELDS}
    for field in ["detected_names", "eligible_names"]:
        if not isinstance(answer[field], list):
            raise RuntimeError(f"Engine result field {field} must be an array")
    if status != "ok":
        answer["predicted_label"] = ""
    elif answer["predicted_label"] not in {"fixed", "personalized"}:
        raise RuntimeError("Engine returned an invalid successful label")
    answer.update(image_url=result["image_url"], status=status, engine_mode=mode,
                  needs_review=result.get("needs_review", "yes" if status != "ok" else "no"))
    if mode == "mock":
        answer["note"] = MOCK_NOTICE + (" " + answer["note"] if answer["note"] else "")
    for key in ["content_key", "annotation_key", "annotation_url", "decision_reason"]:
        if result.get(key):
            answer[key] = result[key]
    return answer


class PersistentEngine:
    """Weights live for the process lifetime; BatchService serializes access.

    Core's dataset-independent feature context is shared intentionally. It is
    never replaced by a per-HTTP-request context bound to old model workers.
    """

    def __init__(self, settings, *, session_factory=None, worker_factory=None):
        self.settings = settings
        self.mode = settings.worker_mode
        digest = hashlib.sha256(core_path().read_bytes() + (Path(__file__).parent / "requirements.txt").read_bytes()).hexdigest()
        self.model_version = "mock-fixture-v1" if self.mode == "mock" else "multimodel-core-" + digest[:16]
        self.policy_version = "mock-only-v1" if self.mode == "mock" else "name-face-or-body-review-v4-" + digest[:12]
        self.transport_version = IMAGE_TRANSPORT_VERSION
        self.input_limits = settings.image_limits()
        self.input_profile = "limits-" + hashlib.sha256(
            json.dumps(self.input_limits, sort_keys=True).encode("utf-8")).hexdigest()[:10]
        # SQLite caches terminal URL failures as well as predictions. Keep model
        # identity/features unchanged, but do not reuse decisions from the old
        # downloader that emitted false CDN 404 responses.
        self.policy_version += "-" + self.transport_version + "-" + self.input_profile
        self.policy_version += "-body-" + ("on" if settings.body_enabled else "off")
        self.large_decode_slot = threading.BoundedSemaphore(1)
        self.gpu_devices: list[str] = []
        self.session_factory, self.worker_factory = session_factory, worker_factory
        self.core, self.ctx, self.workers = None, None, []
        self.torch, self.cuda_ids = None, []
        self.last_batch_metrics = None
        self.cancel_check = lambda: False
        self.annotations_dir = settings.data_dir / "engine" / "annotations"

    def initialize(self) -> None:
        core = self.core = load_core()
        owner = self

        class ServiceContext(core.RunContext):
            def expired(self):
                return owner.cancel_check()

            def decode_guard(self, width, height):
                return owner.large_decode_slot if width * height > 32_000_000 else nullcontext()

        cfg = core.Config(input_dir=str(self.settings.data_dir), output_root=str(self.settings.data_dir / "engine"),
            require_gpu=self.mode == "real", max_gpus=self.settings.max_gpus,
            keep_prepared_images=False, draw_annotations=False, create_zip=False,
            run_budget_minutes=None, max_estimated_full_minutes=None,
            body_enabled=self.settings.body_enabled,
            max_download_mb=self.settings.max_download_mb, max_source_pixels=self.settings.max_source_pixels,
            download_deadline=self.settings.download_deadline_seconds, read_timeout=self.settings.read_timeout_seconds)
        # One engine/config owns this worker process. Set Pillow's documented
        # guard once at startup to the same finite source-pixel ceiling; otherwise
        # its lower default rejects a valid large image before our explicit check.
        core.Image.MAX_IMAGE_PIXELS = cfg.max_source_pixels
        # Core feature caches must change with the same source/dependency identity
        # exposed to clients, not just the outer SQLite decision-cache version.
        cfg.version += "-api-" + self.model_version
        self.ctx = ServiceContext(cfg, hashlib.sha256(b"persistent-http-worker-v1").hexdigest())
        # ImageStore caches failures independently of the model/policy signature.
        # Use a transport namespace instead of deleting user history or letting
        # a cached false 404 bypass the corrected downloader.
        self.ctx.url_dir = self.ctx.url_dir / self.transport_version / self.input_profile
        self.ctx.url_dir.mkdir(parents=True, exist_ok=True)
        self.annotations_dir.mkdir(parents=True, exist_ok=True)
        if self.worker_factory is not None:
            self.workers = self.worker_factory(self.ctx)
        elif self.mode == "mock":
            from PIL import Image

            class MockWorker:
                def process(self, items):
                    features = []
                    for item in items:
                        # Real CPU decoding is exercised, but no detection is claimed.
                        with Image.open(item["prepared_path"]) as image:
                            image.load()
                            width, height = image.size
                        features.append({"content_key": item["content_key"], "status": "ok", "ocr": [],
                            "faces": [], "style_scores": {}, "width": width, "height": height,
                            "worker": "mock-cpu", "feature_signature": owner.ctx.feature_signature})
                    return features

            self.workers = [MockWorker()]
            self.ctx.log("[MOCK_ONLY] " + MOCK_NOTICE)
        else:
            import cv2
            import torch
            cv2.setNumThreads(1)
            torch.set_num_threads(2)
            ids = list(range(min(self.settings.max_gpus, torch.cuda.device_count())))
            if not ids:
                raise RuntimeError("Real worker requires a CUDA GPU; no mock fallback is permitted")
            self.torch, self.cuda_ids = torch, ids
            self.gpu_devices = [f"cuda:{index} ({torch.cuda.get_device_name(index)})" for index in ids]
            assets = core.prepare_assets(self.ctx)
            for index in ids:
                self.workers.append(core.ModelBundle(self.ctx, assets, f"cuda:{index}"))
            self._warmup()

    def gpu_memory(self) -> list[dict]:
        if self.torch is None:
            return []
        readings = []
        for index in self.cuda_ids:
            try:
                readings.append({"device": f"cuda:{index}",
                    "allocated_bytes": self.torch.cuda.memory_allocated(index),
                    "reserved_bytes": self.torch.cuda.memory_reserved(index),
                    "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(index),
                    "peak_reserved_bytes": self.torch.cuda.max_memory_reserved(index),
                    "total_bytes": self.torch.cuda.get_device_properties(index).total_memory})
            except Exception:
                # Readiness and inference must not fail because optional telemetry failed.
                pass
        return readings

    def _warmup(self):
        import numpy as np
        from PIL import Image, ImageDraw
        image = Image.new("RGB", (320, 160), "white")
        ImageDraw.Draw(image).text((40, 60), "EMILY", fill="black")
        for worker in self.workers:
            worker.ocr.recognize([np.asarray(image)[:, :, ::-1].copy()])
            worker.style_scores([image], "global")
            worker.detect_faces(image)
            if worker.body is not None:
                worker.body.detect_batch([image])
            worker.human_names(["Sarah and Noah"])
            worker.ai_scores([image])

    def annotation_file(self, key: str) -> Path | None:
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            return None
        path = self.annotations_dir / (key + ".jpg")
        return path if path.is_file() else None

    def process(self, urls: list[str], save_annotations: bool, on_result, cancelled) -> None:
        core, owner = self.core, self
        if self.ctx is None or not self.workers:
            raise RuntimeError("Engine is not initialized")
        self.cancel_check = cancelled
        batch_started = time.monotonic()
        if self.torch is not None:
            for index in self.cuda_ids:
                self.torch.cuda.reset_peak_memory_stats(index)

        class SafeStore(core.ImageStore):
            def session(self):
                if not hasattr(self.local, "safe_session"):
                    self.local.safe_session = owner.session_factory() if owner.session_factory else PublicImageSession(
                        deadline_seconds=self.cfg.download_deadline, max_bytes=self.cfg.max_download_mb * 1024 * 1024)
                return self.local.safe_session

            def prepare(self, url):
                try:
                    checked_url(url)
                except ValueError as error:
                    return {"image_url": url, "status": "download_error", "source": "invalid_url",
                            "note": "Image URL was rejected: " + str(error)}
                force_image = False
                if save_annotations:
                    cached = core.read_json(self.url_path(url))
                    key = cached.get("content_key") if cached else None
                    force_image = bool(key and self.ctx.cached_feature(key)
                        and not (self.ctx.prepared_dir / (key + ".png")).is_file()
                        and owner.annotation_file(key) is None)
                return super().prepare(url, force_image=force_image)

        class APIPipeline(core.Pipeline):
            def annotation_link(self, key):
                return ""  # HTTP artifacts are separate from core's Kaggle export paths.

            def publish(self, prepared, feature, source):
                if save_annotations and feature.get("status") == "ok":
                    from PIL import Image
                    destination = owner.annotations_dir / (prepared["content_key"] + ".jpg")
                    if not destination.is_file():
                        with Image.open(prepared["prepared_path"]) as image:
                            core.draw_raw_boxes(image.convert("RGB"), feature, destination)
                super().publish(prepared, feature, source)

            def record(self, result):
                if save_annotations and owner.annotation_file(result.get("content_key", "")):
                    result = {**result, "annotation_key": result["content_key"]}
                super().record(result)
                on_result(public_result(result, owner.mode))

        pipeline = APIPipeline(self.ctx, self.workers)
        pipeline.store = SafeStore(self.ctx)
        try:
            pipeline.run_urls(urls, "HTTP_BATCH")
        finally:
            pipeline.close()
            self.cancel_check = lambda: False
            self.last_batch_metrics = {"elapsed_seconds": round(time.monotonic() - batch_started, 3),
                "requested_urls": len(urls), "completed_urls": len(pipeline.results),
                "gpu_memory": self.gpu_memory(), "stats": dict(pipeline.stats)}
            try:
                core.atomic_json(self.settings.data_dir / "runtime_metrics.json", self.last_batch_metrics)
                self.ctx.log("[HTTP_BATCH_METRICS] " + core.json_text(self.last_batch_metrics))
            except OSError:
                pass

    def close(self) -> None:
        # No per-batch deletion or reloading of model weights.
        self.workers.clear()

