from __future__ import annotations

import queue
import re
import threading
import time

from . import API_VERSION, SERVICE_NAME, WORKER_VERSION
from .engine import PersistentEngine
from .store import BatchStore, TERMINAL


class BatchService:
    def __init__(self, settings, *, engine=None):
        self.settings = settings
        self.engine = engine or PersistentEngine(settings)
        self.store = BatchStore(settings.data_dir / "batches.sqlite3")
        self.queue = queue.Queue()
        self.stopping = threading.Event()
        self.condition = threading.Condition()
        self.state = "starting"
        self.message = "Worker initialization has not started"
        self.thread = None
        self.started = False

    def info(self) -> dict:
        answer = {"service": SERVICE_NAME, "api_version": API_VERSION, "worker_version": WORKER_VERSION,
                  "engine_mode": self.engine.mode,
                  "ready": self.state == "ready", "status": self.state,
                  "model_version": self.engine.model_version, "policy_version": self.engine.policy_version,
                  "message": self.message}
        if self.engine.gpu_devices:
            answer["gpu_devices"] = self.engine.gpu_devices
        if hasattr(self.engine, "transport_version"):
            answer["image_transport_version"] = self.engine.transport_version
        if hasattr(self.engine, "input_limits"):
            answer["image_input_limits"] = self.engine.input_limits
        if hasattr(self.engine, "gpu_memory"):
            answer["gpu_memory"] = self.engine.gpu_memory()
        if getattr(self.engine, "last_batch_metrics", None) is not None:
            answer["last_batch_metrics"] = self.engine.last_batch_metrics
        return answer

    def start(self):
        if self.started:
            return
        self.store.open()
        interrupted = self.store.recover_interrupted()
        self.started = True
        self.state, self.message = "loading", "Loading pinned model weights and startup checks"
        for batch_id in interrupted:
            saved = self.store.get(batch_id)
            if any(saved[k] != self.info()[k] for k in ["model_version", "policy_version", "engine_mode"]):
                self.store.set_status(batch_id, "failed", "Worker model/policy version changed; submit the remaining images using a new batch_id")
            else:
                self.queue.put(batch_id)
        self.thread = threading.Thread(target=self._worker, name="product-engine", daemon=True)
        self.thread.start()

    def _notify(self):
        with self.condition:
            self.condition.notify_all()

    def _worker(self):
        try:
            self.engine.initialize()
            self.state = "ready"
            self.message = "MOCK TEST ONLY: no real model predictions" if self.engine.mode == "mock" else "Pinned models are loaded"
        except BaseException as error:
            with self.condition:
                self.state, self.message = "failed", f"Engine initialization failed: {type(error).__name__}: {str(error)[:800]}"
                while True:
                    try:
                        batch_id = self.queue.get_nowait()
                    except queue.Empty:
                        break
                    self.store.set_status(batch_id, "failed", self.message)
                    self.queue.task_done()
            self._notify()
            return
        self._notify()
        while not self.stopping.is_set():
            try:
                batch_id = self.queue.get(timeout=.2)
            except queue.Empty:
                continue
            try:
                saved = self.store.get(batch_id)
                if saved["status"] in TERMINAL:
                    continue
                self.store.set_status(batch_id, "running")
                request = self.store.request(batch_id)
                already = {item["image_url"] for item in saved["results"]}
                todo = []
                for item in request["images"]:
                    if item["url"] in already:
                        continue
                    cached = self.store.cached(item["url"], self.info())
                    annotation_ok = (not request["save_annotations"] or cached and cached.get("annotation_key")
                                     and self.engine.annotation_file(cached["annotation_key"]))
                    if cached and annotation_ok:
                        self._save(batch_id, cached, request["save_annotations"])
                    else:
                        todo.append(item["url"])
                cancelled = lambda: self.stopping.is_set() or self.store.is_cancelled(batch_id)
                if todo and not cancelled():
                    self.engine.process(todo, request["save_annotations"],
                        lambda result: self._save(batch_id, result, request["save_annotations"]), cancelled)
                current = self.store.get(batch_id)
                if self.store.is_cancelled(batch_id):
                    self.store.set_status(batch_id, "cancelled")
                elif current["completed"] == current["total"]:
                    self.store.set_status(batch_id, "completed")
                elif self.stopping.is_set():
                    self.store.set_status(batch_id, "queued", "Worker is shutting down; unfinished images will resume after restart")
                else:
                    self.store.set_status(batch_id, "failed", "Engine stopped before every image returned a terminal result")
            except BaseException as error:
                self.store.set_status(batch_id, "failed", f"{type(error).__name__}: {str(error)[:1200]}")
            finally:
                self.queue.task_done()
                self._notify()

    def _save(self, batch_id, result, annotations):
        result = dict(result)
        if not annotations:
            result.pop("annotation_key", None)
            result.pop("annotation_url", None)
        elif result.get("annotation_key"):
            result["annotation_url"] = f"/v1/batches/{batch_id}/annotations/{result['annotation_key']}"
        self.store.save_result(batch_id, result)
        self._notify()

    def submit(self, batch_id: str, images: list[dict], save_annotations=False) -> dict:
        if not isinstance(batch_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", batch_id) is None:
            raise ValueError("batch_id must be 1-128 safe ASCII letters/digits/._- characters")
        if not 1 <= len(images) <= 128:
            raise ValueError("A batch must contain 1-128 images")
        urls = []
        for item in images:
            url = item.get("url")
            if not isinstance(url, str) or not 1 <= len(url) <= 8192:
                raise ValueError("Every image needs a nonempty URL string of at most 8192 characters")
            if url not in urls:
                urls.append(url)
        with self.condition:
            if self.state == "failed":
                raise RuntimeError(self.message)
            saved, created = self.store.create(batch_id, urls, bool(save_annotations), self.info())
            if created:
                self.queue.put(batch_id)
        return saved

    def get(self, batch_id):
        return self.store.get(batch_id)

    def cancel(self, batch_id):
        result = self.store.cancel(batch_id)
        self._notify()
        return result

    def wait(self, batch_id, timeout=None):
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            with self.condition:
                result = self.get(batch_id)
                if result["status"] in TERMINAL:
                    return result
                remaining = deadline - time.monotonic() if deadline is not None else .5
                if remaining <= 0:
                    return result
                self.condition.wait(min(.5, remaining))

    def wait_ready(self, timeout=240):
        deadline = time.monotonic() + timeout
        with self.condition:
            while self.state in {"starting", "loading"}:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return {**self.info(), "message": f"Models are still loading after {timeout:g}s; query info again"}
                self.condition.wait(min(.5, remaining))
            return self.info()

    def close(self, timeout=20):
        self.stopping.set()
        self.state, self.message = "stopping", "Worker is shutting down; unfinished batches remain durable"
        if self.thread is not None:
            self.thread.join(timeout=timeout)
        if self.thread is None or not self.thread.is_alive():
            self.engine.close()
            self.store.close()
        # If a CUDA call has not returned, leave SQLite open for the worker thread.
        # Process termination/restart recovery will safely requeue unfinished work.
