"""Offline tests for the HTTP API surface (fake engine, no models, no network).

Drives ``create_app()`` exactly like the server does, but with the pipeline's
engine/resolver/VLM doubles injected, so every endpoint behaviour - upload
shapes, field selection, error paths - is verified without RapidOCR.
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from conftest import FakeEngine, ZARA_TOKENS
from receipt_extractor.api import DEFAULT_FIELDS, create_app
from receipt_extractor.config import PipelineConfig
from receipt_extractor.pipeline import ReceiptPipeline


def _config() -> PipelineConfig:
    cfg = PipelineConfig()
    cfg.llm.enabled = False
    cfg.vlm.enabled = False
    return cfg


@pytest.fixture()
def client() -> TestClient:
    pipeline = ReceiptPipeline(config=_config(), engine=FakeEngine(ZARA_TOKENS))
    return TestClient(create_app(pipeline=pipeline))


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (700, 1200), "white").save(buf, format="PNG")
    return buf.getvalue()


def test_health_reports_the_configuration(client):
    payload = client.get("/health").json()
    assert payload["status"] == "ok"
    assert payload["engine"] == "rapidocr_onnx"
    assert payload["llm_enabled"] is False
    assert payload["vlm_enabled"] is False


def test_multipart_upload_returns_every_field(client):
    response = client.post("/extract", files={"image": ("zara.png", _png(), "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert tuple(body["fields"]) == DEFAULT_FIELDS
    fields = body["fields"]
    assert fields["shop_name"]["value"] == "ZARA"
    assert fields["shop_name"]["resolver"] == "heuristic"
    assert fields["shop_name"]["confidence"] >= 0.70
    assert fields["subtotal"]["value"] == "284.20"
    assert fields["subtotal"]["confidence"] >= 0.55
    assert fields["total"]["value"] == "284.20"
    assert fields["total"]["confidence"] >= 0.55
    assert body["image"] == "zara.png"
    assert body["engine"] == "fake"
    assert "total_ms" in body["timings_ms"]
    assert body["warnings"]


def test_raw_body_upload_works_too(client):
    response = client.post(
        "/extract", content=_png(), headers={"Content-Type": "image/png"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["image"] is None
    assert body["fields"]["shop_name"]["value"] == "ZARA"


def test_fields_subset_is_honoured_in_order(client):
    response = client.post(
        "/extract",
        files={"image": ("z.png", _png(), "image/png")},
        data={"fields": "total subtotal"},
    )
    assert response.status_code == 200
    assert tuple(response.json()["fields"]) == ("total", "subtotal")


def test_fields_query_parameter_on_raw_body(client):
    response = client.post(
        "/extract",
        content=_png(),
        headers={"Content-Type": "image/png"},
        params={"fields": "subtotal"},
    )
    assert response.status_code == 200
    assert tuple(response.json()["fields"]) == ("subtotal",)


def test_unknown_field_is_refused(client):
    response = client.post(
        "/extract", files={"image": ("z.png", _png(), "image/png")}, data={"fields": "tax"}
    )
    assert response.status_code == 400
    assert "unsupported field" in response.json()["detail"]


def test_multipart_without_an_image_part_is_refused(client):
    response = client.post("/extract", files={"photo": ("z.png", _png(), "image/png")})
    assert response.status_code == 400


def test_empty_upload_is_refused(client):
    response = client.post("/extract", files={"image": ("z.png", b"", "image/png")})
    assert response.status_code == 400


def test_unreadable_image_is_a_400_not_a_500(client):
    response = client.post(
        "/extract", files={"image": ("z.png", b"definitely not an image", "image/png")}
    )
    assert response.status_code == 400
    assert "unreadable image" in response.json()["detail"]


def test_unreadable_image_does_not_leak_a_server_path(client):
    # str(UnidentifiedImageError) names the temp file the server wrote
    detail = client.post(
        "/extract", files={"image": ("z.png", b"nope", "image/png")}
    ).json()["detail"]
    assert "Temp" not in detail and "tmp" not in detail


def test_truncated_image_is_a_client_error_not_a_500(client):
    # a cut-off PNG only fails while PIL decodes it -> OSError
    response = client.post(
        "/extract", files={"image": ("z.png", _png()[:60], "image/png")}
    )
    assert response.status_code == 400
    assert "unreadable image" in response.json()["detail"]


def test_wrong_suffix_is_refused_early(client):
    response = client.post("/extract", files={"image": ("z.txt", _png(), "text/plain")})
    assert response.status_code == 400


def test_fields_are_case_sensitive(client):
    response = client.post(
        "/extract", files={"image": ("z.png", _png(), "image/png")}, data={"fields": "TOTAL"}
    )
    assert response.status_code == 400
    assert "unsupported field" in response.json()["detail"]


def test_a_field_with_no_candidate_is_null_and_unresolved():
    """A blank page: every field null, confidence 0.0, resolver 'unresolved'."""
    blank = io.BytesIO()
    Image.new("RGB", (400, 600), "white").save(blank, format="PNG")
    engine = FakeEngine([])
    pipeline = ReceiptPipeline(config=_config(), engine=engine)
    client = TestClient(create_app(pipeline=pipeline))
    response = client.post(
        "/extract", files={"image": ("blank.png", blank.getvalue(), "image/png")}
    )
    assert response.status_code == 200
    fields = response.json()["fields"]
    assert set(fields) == set(DEFAULT_FIELDS)
    for name, field in fields.items():
        assert field == {"value": None, "confidence": 0.0, "resolver": "unresolved"}


def test_openapi_documents_the_extract_body(client):
    """The dual multipart/raw body must be in the schema (/docs relies on it)."""
    schema = client.get("/openapi.json").json()
    post = schema["paths"]["/extract"]["post"]
    assert post["requestBody"]["required"] is True
    content = post["requestBody"]["content"]
    assert "image" in content["multipart/form-data"]["schema"]["properties"]
    assert "application/octet-stream" in content
    assert {"200", "400", "409", "413"} <= set(post["responses"])
    assert post["operationId"] == "extractReceipt"
    assert "ExtractResponse" in schema["components"]["schemas"]


def test_every_openapi_reference_resolves(client):
    """A dangling $ref makes /docs render an error; walk them all."""
    schema = client.get("/openapi.json").json()
    refs: list[str] = []

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "$ref" and isinstance(value, str):
                    refs.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(schema)
    assert refs, "the schema should reference its component models"
    for ref in refs:
        assert ref.startswith("#/"), f"external ref not allowed: {ref}"
        node: object = schema
        for part in ref[2:].split("/"):
            assert isinstance(node, dict) and part in node, f"dangling ref: {ref}"
            node = node[part]
