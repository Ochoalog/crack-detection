from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from src.inference import predict_image, resolve_model_path

app = FastAPI(
    title="Crack Detection API",
    description="API para detectar trincas e fissuras em paredes a partir de imagens.",
    version="1.0.0",
)


@app.get("/health")
def healthcheck() -> dict:
    model_path = resolve_model_path()
    return {
        "status": "ok",
        "model_path": str(model_path),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    confidence: float = Query(0.25, ge=0.05, le=0.95),
    include_image: bool = Query(False),
) -> dict:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Envie um arquivo de imagem valido.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Arquivo vazio.")

    prediction = predict_image(
        image_bytes=image_bytes,
        confidence=confidence,
        include_annotated_base64=include_image,
    )
    prediction.pop("annotated_image", None)
    return prediction