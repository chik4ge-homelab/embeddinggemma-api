import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from embeddinggemma_api import metrics
from embeddinggemma_api.openvino_server import EmbeddingHandler


class FakeRuntime:
    ready = True
    device = "GPU"

    def __init__(self):
        from threading import Semaphore

        self.request_semaphore = Semaphore(1)

    def encode(self, items, input_type):
        return [[0.0] * 768 for _ in items]


def test_openvino_metrics():
    handler = type("TestHandler", (EmbeddingHandler,), {"runtime": FakeRuntime()})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    before = metrics.REGISTRY.get_sample_value(
        "embeddinggemma_requests_total", {"status": "200", "modality": "text"}
    ) or 0
    try:
        payload = json.dumps({"model": "embeddinggemma-2", "input": "hello"}).encode()
        request = Request(base + "/v1/embeddings", data=payload)
        with urlopen(request, timeout=5) as response:
            assert response.status == 200
        try:
            urlopen(Request(base + "/v1/embeddings", data=b'{}'), timeout=5)
        except HTTPError as error:
            assert error.code == 400
        else:
            raise AssertionError("invalid request unexpectedly succeeded")
        with urlopen(base + "/metrics", timeout=5) as response:
            assert response.headers["Content-Type"].startswith("text/plain")
            body = response.read().decode()
        assert 'embeddinggemma_requests_total{modality="text",status="200"}' in body
        assert 'embeddinggemma_requests_total{modality="unknown",status="400"}' in body
        assert 'embeddinggemma_inference_duration_seconds_count{modality="text"}' in body
        assert 'embeddinggemma_batch_size_count{modality="text"}' in body
        assert metrics.REGISTRY.get_sample_value(
            "embeddinggemma_requests_total", {"status": "200", "modality": "text"}
        ) == before + 1
        assert metrics.REGISTRY.get_sample_value("embeddinggemma_requests_in_progress") == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
