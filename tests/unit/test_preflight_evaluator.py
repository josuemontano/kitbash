import json

import httpx
import pytest

from kitbash.config import EvaluationConfig
from kitbash.services.preflight import probe_evaluator

CONFIG = EvaluationConfig(model="clef-flash", base_url="http://clef.test", timeout_s=5)


def client(handler) -> httpx.Client:
    return httpx.Client(base_url=CONFIG.base_url, transport=httpx.MockTransport(handler))


def test_reachable_evaluator_passes():
    def handler(request):
        question = next(iter(json.loads(request.content)["questions"]))
        return httpx.Response(200, json={
            "model": "clef-flash", "answers": {question: {"type": "noul", "noul": 0.99}},
            "usage": {"input_tokens": 1, "output_tokens": 0},
        })

    assert probe_evaluator(CONFIG, client(handler)) is None


@pytest.mark.parametrize("handler, expected", [
    (lambda request: httpx.Response(404), "download the local Clef-Flash model"),
    (lambda request: (_ for _ in ()).throw(httpx.ConnectError("refused")), "failed during transport"),
])
def test_unavailable_evaluator_is_reported_before_any_work(handler, expected):
    problem = probe_evaluator(CONFIG, client(handler))
    assert problem and "clef-flash" in problem and expected in problem


def test_unusable_answer_is_reported():
    def handler(request):
        return httpx.Response(200, json={"model": "clef-flash", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}})

    assert "unusable answer" in probe_evaluator(CONFIG, client(handler))
