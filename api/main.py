from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse
from PIL import Image
from contextlib import asynccontextmanager
import io
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.append('../src')
from schemas import HealthResponse
from services import load_model
from inference import show_result

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model("../best_model_resnet.pt")
    yield

app = FastAPI(
    title="Nike Shoe Classifier",
    description="Классификатор кроссовок Nike",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health", response_model=HealthResponse)
async def health():
    return {"status": "ok"}


@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...)):
    contents = await file.read()
    image    = Image.open(io.BytesIO(contents)).convert("RGB")
    buf, _   = show_result(image, app.state.model)
    return StreamingResponse(buf, media_type="image/png")