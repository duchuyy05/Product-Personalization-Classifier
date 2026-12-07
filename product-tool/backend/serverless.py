"""Native RunPod queue adapter. RunPod authenticates native API keys upstream."""
from __future__ import annotations

import base64
import hashlib
import io
import re
import threading

from .service import BatchService
from .settings import Settings


_service = None
_lock = threading.Lock()


def get_service():
    global _service
    with _lock:
        if _service is None:
            settings = Settings.from_env()
            settings.validate(http=False)  # Native RunPod auth is NOT WORKER_API_TOKEN.
            _service = BatchService(settings)
            _service.start()
        return _service


def inline_annotations(result: dict, service, max_total_bytes=6 * 1024 * 1024) -> dict:
    """Native queue results cannot use a Pod HTTP URL; return bounded JPEG bytes."""
    from PIL import Image
    result = {**result, "results": [dict(item) for item in result["results"]]}
    used = 0
    for item in result["results"]:
        item.pop("annotation_url", None)
        key = item.get("annotation_key")
        path = service.engine.annotation_file(key) if key else None
        if path is None:
            continue
        with Image.open(path) as source:
            preview = source.convert("RGB")
            preview.thumbnail((1200, 1200))
        output = io.BytesIO()
        preview.save(output, format="JPEG", quality=85)
        payload = base64.b64encode(output.getvalue()).decode("ascii")
        if used + len(payload) <= max_total_bytes:
            item["annotation_base64"] = payload
            used += len(payload)
        else:
            item["note"] = (item.get("note", "") + " | Annotation omitted: inline result limit reached; use a smaller batch.").strip(" |")
    return result


def _parse_request(job: dict):
    """Keep console probes separate from inference; validate before service lookup."""
    if not isinstance(job, dict):
        raise ValueError('Request must be an object, e.g. {"input":{"op":"info"}}')
    body = job.get("input", {})
    if not isinstance(body, dict):
        raise ValueError('input must be an object. To check the worker send {"input":{"op":"info"}}')
    if "op" not in body and set(body).issubset({"prompt", "message", "text"}):
        # RunPod's console can submit an empty/default prompt test. Report actual
        # readiness and usage, without claiming an image was processed.
        return "help", None, None, False
    op = body.get("op", "infer")
    if op in ("info", "help"):
        return op, None, None, False
    if op != "infer":
        raise ValueError('Supported input.op values: info, help, infer. Check readiness with {"input":{"op":"info"}}')
    images = body.get("images")
    if not isinstance(images, list) or not 1 <= len(images) <= 128:
        raise ValueError('input.images must contain 1-128 images, e.g. [{"url":"https://your-site/image.jpg"}]. '
                         'For a status check use {"input":{"op":"info"}} instead.')
    normalized_images = []
    for index, item in enumerate(images):
        url = item if isinstance(item, str) else item.get("url") if isinstance(item, dict) else None
        if not isinstance(url, str) or not url.strip() or len(url) > 8192:
            raise ValueError(f'input.images[{index}] needs a nonempty URL string or {{"url":"https://your-site/image.jpg"}} '
                             '(maximum URL length: 8192 characters).')
        normalized_images.append({"url": url})
    save_annotations = body.get("save_annotations", False)
    if not isinstance(save_annotations, bool):
        raise ValueError("input.save_annotations must be true or false (a JSON boolean)")
    if "batch_id" in body:
        batch_id = body["batch_id"]
    else:
        job_id = job.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise ValueError("input.batch_id is required when the RunPod job has no id")
        # Console jobs already have a unique RunPod id. Hash it into the same
        # safe identifier format used by the desktop; retries keep the same id.
        batch_id = "runpod-" + hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:32]
    if not isinstance(batch_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", batch_id) is None:
        raise ValueError("input.batch_id must be 1-128 safe ASCII letters/digits/._- characters")
    return "infer", batch_id, normalized_images, save_annotations


def _request_help(service):
    return {
        **service.info(),
        "request_kind": "help",
        "inference_performed": False,
        "request_message": "Chưa gửi ảnh: request này chỉ xem trạng thái và hướng dẫn, không dự đoán nhãn. "
                           "Để xử lý ảnh, gửi input.op=infer và input.images, hoặc chọn CSV trong ứng dụng Windows.",
        "request_examples": {
            "check_status": {"input": {"op": "info"}},
            "infer": {"input": {"op": "infer", "batch_id": "test-image-001",
                                "images": [{"url": "https://your-site/replace-with-real-image.jpg"}],
                                "save_annotations": False}},
        },
    }


def handle_job(job: dict, *, service=None, progress=None):
    op, batch_id, images, save_annotations = _parse_request(job)
    service = service if service is not None else get_service()
    if op == "help":
        return _request_help(service)
    if op == "info":
        # Desktop info waits for cold startup; console probes above respond
        # immediately with actual loading/ready/failed state and usage examples.
        return service.wait_ready(timeout=service.settings.info_wait_seconds)
    result = service.submit(batch_id, images, save_annotations)
    last_progress = None
    while result["status"] in {"queued", "running"}:
        current = (result["status"], result["completed"])
        if progress is not None and current != last_progress:
            try:
                progress(job, {"batch_id": batch_id, "status": result["status"],
                               "completed": result["completed"], "total": result["total"]})
            except Exception:
                pass  # Progress delivery is advisory, never a reason to rerun inference.
            last_progress = current
        result = service.wait(batch_id, timeout=1)
    return inline_annotations(result, service) if save_annotations else result


def run():
    import runpod
    get_service()
    runpod.serverless.start({"handler": lambda job: handle_job(job, progress=runpod.serverless.progress_update)})

