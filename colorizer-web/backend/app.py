import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.staticfiles import StaticFiles

from inference import build_model, colorize_bytes

PROJECT_ROOT = Path(os.environ.get("COLORIZER_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
FRONTEND_DIST = PROJECT_ROOT / "colorizer-web" / "frontend" / "dist"
SIMPLE_STATIC = PROJECT_ROOT / "colorizer-web" / "static"

app = FastAPI(
    title="Image Colorization",
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5000,http://127.0.0.1:5000",
    ).split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model = None
_device = None


def get_device():
    global _device
    if _device is None:
        import torch

        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device


def get_model():
    global _model
    if _model is None:
        _model = build_model(PROJECT_ROOT, get_device())
    return _model


@app.on_event("startup")
def startup():
    get_model()
    if not FRONTEND_DIST.is_dir() and not SIMPLE_STATIC.is_dir():
        print("\n[colorizer] No web UI folder found. Add colorizer-web/static or build the React app.\n")


@app.get("/api/health")
def health():
    return {"status": "ok", "project_root": str(PROJECT_ROOT)}


def _looks_like_image(file: UploadFile) -> bool:
    ct = (file.content_type or "").lower()
    if ct.startswith("image/"):
        return True
    name = (file.filename or "").lower()
    return name.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"))


@app.post("/api/colorize")
async def colorize(file: UploadFile = File(...)):
    if not _looks_like_image(file):
        raise HTTPException(400, "Expected an image file")
    data = await file.read()
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(413, "Image too large (max 25MB)")
    try:
        out = colorize_bytes(get_model(), data, get_device())
    except Exception as e:
        raise HTTPException(500, f"Colorization failed: {e}") from e
    return Response(content=out, media_type="image/png")


if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
elif SIMPLE_STATIC.is_dir():
    app.mount("/", StaticFiles(directory=str(SIMPLE_STATIC), html=True), name="static_ui")
else:

    @app.get("/", include_in_schema=False)
    def frontend_placeholder():
        return JSONResponse(
            {
                "error": "no_web_ui",
                "help": "Add colorizer-web/static (bundled) or install Node.js and run npm run build in colorizer-web/frontend.",
            }
        )


def main():
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), reload=False)


if __name__ == "__main__":
    main()
