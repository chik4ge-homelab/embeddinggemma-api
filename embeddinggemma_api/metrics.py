"""Prometheus metrics for embedding requests. Labels have bounded values."""

import time
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REGISTRY = CollectorRegistry()
REQUESTS = Counter(
    "embeddinggemma_requests_total", "Completed embedding requests", ["status", "modality"], registry=REGISTRY
)
IN_PROGRESS = Gauge(
    "embeddinggemma_requests_in_progress", "Embedding requests currently in progress", registry=REGISTRY
)
DURATION = Histogram(
    "embeddinggemma_request_duration_seconds", "Embedding request duration", ["modality"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30), registry=REGISTRY,
)
QUEUE = Histogram(
    "embeddinggemma_queue_duration_seconds", "Time waiting for inference", ["modality"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10), registry=REGISTRY,
)
INFERENCE = Histogram(
    "embeddinggemma_inference_duration_seconds", "Embedding inference duration", ["modality"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30), registry=REGISTRY,
)
BATCH = Histogram(
    "embeddinggemma_batch_size", "Items per successful embedding request", ["modality"],
    buckets=(1, 2, 4, 8, 16, 32, 64, 128), registry=REGISTRY,
)

# Export zero-valued series before the first request, including on low-traffic instances.
for modality in ("text", "image", "mixed"):
    REQUESTS.labels(status="200", modality=modality)
    DURATION.labels(modality=modality)
    QUEUE.labels(modality=modality)
    INFERENCE.labels(modality=modality)
    BATCH.labels(modality=modality)
DURATION.labels(modality="unknown")
for status in ("400", "500", "502", "503"):
    REQUESTS.labels(status=status, modality="unknown")


def record_request(status: int, modality: str, elapsed: float) -> None:
    REQUESTS.labels(status=str(status), modality=modality).inc()
    DURATION.labels(modality=modality).observe(elapsed)


def record_work(modality: str, batch_size: int, queue_ms: float, inference_ms: float) -> None:
    BATCH.labels(modality=modality).observe(batch_size)
    QUEUE.labels(modality=modality).observe(queue_ms / 1000)
    INFERENCE.labels(modality=modality).observe(inference_ms / 1000)


def install_fastapi_metrics(application: Any) -> None:
    from fastapi import Request
    from fastapi.responses import Response

    @application.get("/metrics", include_in_schema=False)
    async def metrics_endpoint():
        return Response(generate_latest(REGISTRY), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @application.middleware("http")
    async def metrics_middleware(request: Request, call_next):
        if request.method != "POST" or request.url.path != "/v1/embeddings":
            return await call_next(request)
        started = time.monotonic()
        status = 500
        IN_PROGRESS.inc()
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            record_request(status, getattr(request.state, "modality", "unknown"), time.monotonic() - started)
            IN_PROGRESS.dec()
