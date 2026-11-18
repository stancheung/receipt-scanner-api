"""Offline tests for the VLM fallback client (both service styles).

A tiny in-process HTTP server stands in for each service so nothing external
is required; every test asserts on what the fake actually received, which also
pins the wire protocols.
"""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

from receipt_extractor.config import VLMConfig
from receipt_extractor.vlm.fallback import VLMFallback


def _fake_image(tmp_path):
    path = tmp_path / "receipt.jpg"
    Image.new("RGB", (80, 60), "white").save(path)
    return path


class _Handler(BaseHTTPRequestHandler):
    # class-level config set per test
    mode = "xiaomi_json"
    response_format_supported = True   # openai mode: False => 400 on response_format
    requests: list = []

    def log_message(self, *args):  # silence stderr spam
        pass

    def _send(self, code: int, obj) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        type(self).requests.append(("GET", self.path, b""))
        if self.path.endswith("/health"):
            self._send(200, {"status": "ok"})
        elif self.path.endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": "GLM-OCR"}]})
        else:
            self._send(404, {})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        type(self).requests.append((self.command, self.path, body))
        mode = type(self).mode
        if self.path.endswith("/ocr"):  # xiaomi protocol
            if mode == "xiaomi_json":
                self._send(200, {"json": {"shop_name": "WALMART", "subtotal": "5.11"}})
            elif mode == "xiaomi_stringified":
                self._send(200, {"raw": '{"shop_name": "STR", "subtotal": "9.99"}'})
            elif mode == "xiaomi_cjk_label":
                # the bug being fixed: a Chinese receipt makes the model answer
                # with the *label* for a money field
                self._send(200, {"json": {"shop_name": "华润万家", "subtotal": "小计"}})
            elif mode == "xiaomi_currency_decorated":
                self._send(200, {"json": {"shop_name": "SHOP", "subtotal": "¥1,234.50"}})
            else:
                self._send(200, {"json": "not-a-dict"})
            return
        if self.path.endswith("/chat/completions"):  # openai style
            payload = json.loads(body)
            if payload.get("response_format") and not type(self).response_format_supported:
                self._send(400, {"error": "response_format json_schema is not supported"})
                return
            image_parts = [c for c in payload["messages"][0]["content"] if c["type"] == "image_url"]
            assert image_parts and image_parts[0]["image_url"]["url"].startswith("data:image/")
            answer = {
                "openai_plain": '{"shop_name": "COSTCO", "subtotal": "85.61"}',
                "openai_fenced": '```json\n{"shop_name": "SPAR", "subtotal": "338.16"}\n```',
                "openai_prose": 'Sure! Here you go:\n{"shop_name": "WINCO", "subtotal": "121.92"}\nHope that helps.',
                "openai_cjk_label": '{"shop_name": "华润万家", "subtotal": "总计"}',
                "openai_sentence": '{"shop_name": "SHOP", "subtotal": "the subtotal is 45.44"}',
                "openai_numeric": '{"shop_name": "SHOP", "subtotal": 45.44}',
            }[mode]
            self._send(200, {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]})
            return
        self._send(404, {})


@pytest.fixture()
def server():
    _Handler.requests = []
    _Handler.response_format_supported = True
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    thread.join(timeout=2)


# ---------------------------------------------------------------------------
# xiaomi style (regression: unchanged behaviour)
# ---------------------------------------------------------------------------

def test_xiaomi_extract_and_health(server, tmp_path):
    _Handler.mode = "xiaomi_json"
    vlm = VLMFallback(VLMConfig(base_url=server, style="xiaomi"))
    assert vlm.available()
    result = vlm.extract(_fake_image(tmp_path), ["shop_name", "subtotal"])
    assert result.ok
    assert result.fields == {"shop_name": "WALMART", "subtotal": "5.11"}
    # multipart really carried the image bytes under field name "image"
    posts = [r for r in _Handler.requests if r[0] == "POST"]
    assert posts and b'name="image"' in posts[0][2]


def test_xiaomi_stringified_json_still_parsed(server, tmp_path):
    _Handler.mode = "xiaomi_stringified"
    vlm = VLMFallback(VLMConfig(base_url=server))
    result = vlm.extract(_fake_image(tmp_path), ["shop_name"])
    assert result.fields == {"shop_name": "STR"}


def test_xiaomi_non_json_is_error(server, tmp_path):
    _Handler.mode = "garbage"
    vlm = VLMFallback(VLMConfig(base_url=server))
    result = vlm.extract(_fake_image(tmp_path), ["shop_name"])
    assert not result.ok and "not JSON" in result.error


# ---------------------------------------------------------------------------
# openai style (llama-server / any vision chat endpoint)
# ---------------------------------------------------------------------------

def _openai_config(server):
    return VLMConfig(style="openai", base_url=server + "/v1", model="GLM-OCR")


def test_openai_extract_plain_json(server, tmp_path):
    _Handler.mode = "openai_plain"
    vlm = VLMFallback(_openai_config(server))
    assert vlm.available()          # probes /models, not /health
    result = vlm.extract(_fake_image(tmp_path), ["shop_name", "subtotal"])
    assert result.ok
    assert result.fields == {"shop_name": "COSTCO", "subtotal": "85.61"}
    sent = json.loads([r for r in _Handler.requests if r[0] == "POST"][-1][2])
    assert sent["model"] == "GLM-OCR"
    # prompt asked for exactly the requested fields
    text_part = sent["messages"][0]["content"][0]["text"]
    assert '"shop_name"' in text_part and '"subtotal"' in text_part
    # image went as a base64 data URL
    url = sent["messages"][0]["content"][1]["image_url"]["url"]
    base64.b64decode(url.split(",", 1)[1])  # must be valid base64


@pytest.mark.parametrize("mode", ["openai_fenced", "openai_prose"])
def test_openai_tolerates_markdown_and_prose(server, tmp_path, mode):
    _Handler.mode = mode
    vlm = VLMFallback(_openai_config(server))
    result = vlm.extract(_fake_image(tmp_path), ["shop_name", "subtotal"])
    assert result.ok
    expected = {"openai_fenced": ("SPAR", "338.16"), "openai_prose": ("WINCO", "121.92")}[mode]
    assert result.fields == {"shop_name": expected[0], "subtotal": expected[1]}


def test_openai_degrades_when_schema_rejected(server, tmp_path):
    _Handler.mode = "openai_plain"
    _Handler.response_format_supported = False      # any response_format -> 400
    vlm = VLMFallback(_openai_config(server))
    result = vlm.extract(_fake_image(tmp_path), ["shop_name", "subtotal"])
    assert result.ok                                 # landed on the plain attempt
    assert result.fields["shop_name"] == "COSTCO"
    posts = [r for r in _Handler.requests if r[1].endswith("/chat/completions")]
    formats = [json.loads(b).get("response_format") is not None for _, _, b in posts]
    assert formats[:2] == [True, True] and formats[-1] is False   # schema -> object -> plain


def test_openai_empty_completion_retries_once_then_gives_up(server, tmp_path):
    """Empty content means 'bad format for this server' when it came back fast;
    the client must degrade to a plain attempt - but only once per failure."""
    calls: list[bool] = []   # True if the request carried response_format

    original = _Handler.do_POST

    def patched(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        type(self).requests.append(("POST", self.path, body))
        payload = json.loads(body)
        has_rf = payload.get("response_format") is not None
        calls.append(has_rf)
        if has_rf:
            self._send(200, {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]})
        else:
            self._send(200, {"choices": [{"message": {"content": '{"shop_name": "OK", "subtotal": "2.50"}'}}]})

    mode_old = _Handler.mode
    _Handler.mode = "openai_plain"
    _Handler.do_POST = patched
    try:
        vlm = VLMFallback(_openai_config(server))
        result = vlm.extract(_fake_image(tmp_path), ["shop_name"], timeout_s=60)
    finally:
        _Handler.do_POST = original
        _Handler.mode = mode_old
    assert result.ok and result.fields["shop_name"] == "OK"
    # json_schema -> empty (fast) -> json_object -> empty (fast) -> plain -> ok
    assert calls == [True, True, False]


def test_openai_slow_empty_completion_does_not_retry(server, tmp_path):
    """A slow empty answer already burned budget; retrying would triple the
    cost.  Fail instead (mirrors the resolver's documented policy)."""
    import time as _t
    calls: list[int] = []

    original = _Handler.do_POST

    def patched(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        type(self).requests.append(("POST", self.path, body))
        calls.append(1)
        _t.sleep(3.2)                      # crosses the 3 s slow-success guard
        self._send(200, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]})

    _Handler.do_POST = patched
    try:
        vlm = VLMFallback(_openai_config(server))
        result = vlm.extract(_fake_image(tmp_path), ["shop_name"], timeout_s=60)
    finally:
        _Handler.do_POST = original
    assert not result.ok and "empty completion" in result.error
    assert len(calls) == 1                 # exactly one HTTP attempt, no re-burn


def test_openai_empty_fields_dropped(server, tmp_path, monkeypatch):
    def patched(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        type(self).requests.append(("POST", self.path, b""))
        if self.path.endswith("/chat/completions"):
            self._send(200, {"choices": [{"message": {"content": '{"shop_name": "", "subtotal": "5.00"}'}}]})
            return
        self._send(404, {})

    monkeypatch.setattr(_Handler, "do_POST", patched)
    vlm = VLMFallback(_openai_config(server))
    result = vlm.extract(_fake_image(tmp_path), ["shop_name", "subtotal"])
    assert "shop_name" not in result.fields          # empty answers are not answers
    assert result.fields["subtotal"] == "5.00"


# ---------------------------------------------------------------------------
# kind validation: money fields must come back as a bare amount
# ---------------------------------------------------------------------------

def test_money_answer_rejects_cjk_label_xiaomi(server, tmp_path):
    """A Chinese receipt makes the model answer with the *label* for a money
    field - that must be rejected instead of replacing the number."""
    from receipt_extractor.vlm.fallback import VLMFallback

    _Handler.mode = "xiaomi_cjk_label"
    cfg = VLMConfig(style="xiaomi", base_url=server)
    vlm = VLMFallback(cfg)
    result = vlm.extract(
        _fake_image(tmp_path), ["shop_name", "subtotal"],
        field_kinds={"shop_name": "merchant", "subtotal": "money"},
    )
    assert result.ok
    assert "subtotal" not in result.fields      # the number must not be replaced
    assert result.rejected.get("subtotal") == "小计"
    assert result.fields["shop_name"] == "华润万家"   # non-money untouched


def test_money_answer_rejects_cjk_label_openai(server, tmp_path):
    from receipt_extractor.vlm.fallback import VLMFallback

    _Handler.mode = "openai_cjk_label"
    vlm = VLMFallback(_openai_config(server))
    result = vlm.extract(
        _fake_image(tmp_path), ["shop_name", "subtotal"],
        field_kinds={"shop_name": "merchant", "subtotal": "money"},
    )
    assert result.ok
    assert "subtotal" not in result.fields
    assert result.rejected.get("subtotal") == "总计"


def test_money_answer_rejects_sentence_with_number(server, tmp_path):
    """'the subtotal is 45.44' is not an amount - the requested format is a
    bare number, no prose around it."""
    from receipt_extractor.vlm.fallback import VLMFallback

    _Handler.mode = "openai_sentence"
    vlm = VLMFallback(_openai_config(server))
    result = vlm.extract(
        _fake_image(tmp_path), ["subtotal"],
        field_kinds={"subtotal": "money"},
    )
    assert result.ok
    assert "subtotal" not in result.fields
    assert "subtotal" in result.rejected


def test_money_answer_accepts_bare_number(server, tmp_path):
    """A numeric JSON value (not string) is fine and normalised to 2dp."""
    from receipt_extractor.vlm.fallback import VLMFallback

    _Handler.mode = "openai_numeric"
    vlm = VLMFallback(_openai_config(server))
    result = vlm.extract(
        _fake_image(tmp_path), ["shop_name", "subtotal"],
        field_kinds={"shop_name": "merchant", "subtotal": "money"},
    )
    assert result.ok
    assert result.fields["subtotal"] == "45.44"
    assert "subtotal" not in result.rejected


def test_money_answer_accepts_currency_decorated(server, tmp_path):
    """'¥1,234.50' is humanised, stripped of decoration and normalised."""
    from receipt_extractor.vlm.fallback import VLMFallback

    _Handler.mode = "xiaomi_currency_decorated"
    vlm = VLMFallback(VLMConfig(style="xiaomi", base_url=server))
    result = vlm.extract(
        _fake_image(tmp_path), ["subtotal"],
        field_kinds={"subtotal": "money"},
    )
    assert result.ok
    assert result.fields["subtotal"] == "1234.50"


def test_text_field_keeps_full_answer_even_in_money_schema(server, tmp_path):
    """Validation must be kind-aware: a plain-text field is never coerced."""
    from receipt_extractor.vlm.fallback import VLMFallback

    _Handler.mode = "openai_cjk_label"
    vlm = VLMFallback(_openai_config(server))
    result = vlm.extract(
        _fake_image(tmp_path), ["shop_name"],
        field_kinds={"shop_name": "text"},
    )
    assert result.fields["shop_name"] == "华润万家"


# ---------------------------------------------------------------------------
# config plumbing
# ---------------------------------------------------------------------------

def test_vlm_style_from_env(monkeypatch):
    monkeypatch.setenv("RECEIPT_VLM_STYLE", "openai")
    monkeypatch.setenv("RECEIPT_VLM_BASE_URL", "http://host:8732/v1/")
    monkeypatch.setenv("RECEIPT_VLM_MODEL", "minicpm-v")
    cfg = VLMConfig.from_env()
    assert cfg.style == "openai"
    assert cfg.base_url == "http://host:8732/v1"     # trailing slash stripped
    assert cfg.model == "minicpm-v"


def test_pipeline_builds_vlm_with_config_style():
    """The pipeline's lazily built VLM client must carry PipelineConfig.vlm."""
    from receipt_extractor.config import PipelineConfig
    from receipt_extractor.pipeline import ReceiptPipeline

    cfg = PipelineConfig()
    cfg.vlm = VLMConfig(style="openai", base_url="http://example:9/v1", model="m")
    pipeline = ReceiptPipeline(cfg)
    assert pipeline.vlm.config.style == "openai"
    assert pipeline.vlm.config.model == "m"
