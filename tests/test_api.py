from dataclasses import replace

from conftest import SAMPLES, image_bytes, read_log
from fastapi.testclient import TestClient

from snapdetect.api import create_app


def post_image(client, data: bytes, name: str = "photo.png", headers=None):
    return client.post(
        "/detect", files={"file": (name, data, "image/png")}, headers=headers
    )


def test_detect_returns_detections(client):
    response = post_image(client, image_bytes())
    assert response.status_code == 200
    body = response.json()
    assert body["image_width"] == 64 and body["image_height"] == 48
    assert body["model_id"] == "fake-detector"
    assert [d["label"] for d in body["detections"]] == ["cat"]
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_request_id_from_caller_is_reused(client):
    response = post_image(client, image_bytes(), headers={"X-Request-ID": "abc-123"})
    assert response.headers["X-Request-ID"] == "abc-123"
    assert response.json()["request_id"] == "abc-123"


def test_unsafe_request_id_is_replaced(client):
    response = post_image(client, image_bytes(), headers={"X-Request-ID": "a b\n"})
    assert response.headers["X-Request-ID"] != "a b\n"
    assert len(response.headers["X-Request-ID"]) == 32


def test_text_file_named_jpg_is_rejected(client, detector):
    data = (SAMPLES / "not_an_image.jpg").read_bytes()
    response = post_image(client, data, name="not_an_image.jpg")
    assert response.status_code == 400
    assert detector.calls == 0  # the model never sees bad input


def test_unsupported_format_is_rejected(client, detector):
    response = post_image(client, image_bytes(fmt="GIF"), name="anim.gif")
    assert response.status_code == 415
    assert detector.calls == 0


def test_file_over_byte_limit_is_rejected(detector, settings):
    small = replace(settings, max_upload_bytes=1000)
    with TestClient(create_app(detector=detector, settings=small)) as client:
        response = post_image(client, image_bytes(size=(400, 400)))
    assert response.status_code == 413
    assert detector.calls == 0


def test_image_over_pixel_limit_is_rejected(detector, settings):
    small = replace(settings, max_pixels=100 * 100)
    with TestClient(create_app(detector=detector, settings=small)) as client:
        response = post_image(client, image_bytes(size=(101, 100)))
    assert response.status_code == 413
    assert detector.calls == 0


def test_every_request_written_one_log_line(client, settings):
    post_image(client, image_bytes(), headers={"X-Request-ID": "good-1"})
    post_image(client, b"not an image", headers={"X-Request-ID": "bad-1"})
    ok, error = read_log(settings.log_path)
    assert ok["request_id"] == "good-1" and ok["status"] == "ok"
    assert ok["labels"] == ["cat"] and ok["n_detections"] == 1
    assert ok["latency_ms"] >= 0
    assert error["request_id"] == "bad-1" and error["status"] == "error"
    assert error["error"] == "NotAnImage"
