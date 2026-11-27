"""Web UI front door: a Gradio page that calls the same DetectionService."""

import uuid
from pathlib import Path

import gradio as gr
from fastapi import FastAPI

from snapdetect.service import InputError


def build_ui(app: FastAPI) -> gr.Blocks:
    def run(image_path: str | None):
        if image_path is None:
            raise gr.Error("Upload an image or take a photo first.")
        request_id = "ui-" + uuid.uuid4().hex[:12]
        try:
            result = app.state.service.detect_bytes(
                Path(image_path).read_bytes(), request_id
            )
        except InputError as exc:
            raise gr.Error(str(exc)) from exc
        boxes = [
            (
                (
                    round(d.box.x_min),
                    round(d.box.y_min),
                    round(d.box.x_max),
                    round(d.box.y_max),
                ),
                f"{d.label} {d.score:.2f}",
            )
            for d in result.detections
        ]
        return (image_path, boxes), result.model_dump()

    with gr.Blocks(title="SnapDetect") as demo:
        gr.Markdown("# SnapDetect\nUpload a photo or use the webcam.")
        with gr.Row():
            # image_in = gr.Image(
            #     type="filepath", sources=["upload", "webcam"], label="Input"
            # )

            upload_in = gr.File(type="filepath", label="Upload")
            webcam_in = gr.Image(type="filepath", sources=["webcam"], label="Webcam")

            # image_out = gr.AnnotatedImage(label="Detections")
        with gr.Row():
            upload_button = gr.Button("Detect uploaded file", variant="primary")
            webcam_button = gr.Button("Detect Webcam photo")

        image_out = gr.AnnotatedImage(label="Detections")
        json_out = gr.JSON(label="API response")

        upload_button.click(run, inputs=upload_in, outputs=[image_out, json_out])
        webcam_button.click(run, inputs=webcam_in, outputs=[image_out, json_out])
        return demo
