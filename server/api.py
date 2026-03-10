from __future__ import annotations

import time

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

from .detector import HelmetDetector
from .settings import AppConfig

app = FastAPI(title="YOLO11 Helmet Detection API", version="2.0.0")
config = AppConfig()
detector = HelmetDetector(config)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "YOLO11 Helmet Detection API is running"}


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model_path": config.model_path,
        "device": config.device,
        "classes": detector.names,
        "save_results_dir": str(config.save_results_dir),
    }


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    save_result: bool = Form(default=False),
) -> JSONResponse:
    try:
        content = await file.read()
        image = detector.decode_upload(content)
        payload = detector.predict_image(image)
        result_image_bytes = payload.pop("result_image_bytes")

        if save_result:
            ts = int(time.time() * 1000)
            base_name = (file.filename or "result").rsplit(".", 1)[0]
            raw_path = config.save_results_dir / f"{ts}_{base_name}_raw.jpg"
            rendered_path = config.save_results_dir / f"{ts}_{base_name}_rendered.jpg"
            detector.save_image_bytes(content, raw_path)
            rendered_path.write_bytes(result_image_bytes)
            payload["saved_raw_path"] = str(raw_path)
            payload["saved_rendered_path"] = str(rendered_path)

        return JSONResponse(content=payload)
    except Exception as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
