"""
ZERO-TEXT API SERVER
FastAPI backend powering the Interactive 2D/3D Visual Galaxy and Multi-modal Search System.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import base64
import io
import mimetypes
import shutil
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from PIL import Image

from pipeline import BASE_DIR, DATA_DIR, SAMPLE_DIR, SKETCHES_DIR, get_engine

app = FastAPI(
    title="ZeroText API",
    description="Multimodal Visual Galaxy Explorer & Semantic Search System",
    version="3.0.0",
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = get_engine()


# Request schemas
class HybridSearchRequest(BaseModel):
    query: str
    clip_weight: Optional[float] = None
    ocr_weight: Optional[float] = None
    colour_weight: Optional[float] = None
    auto_weights: bool = True
    cluster_filter: Optional[int] = None
    top_k: int = 50


class SketchSearchRequest(BaseModel):
    sketch_data: str  # Base64 data URL e.g. "data:image/png;base64,..."
    top_k: int = 25
    text_hint: str = ""  # Optional text hint to bridge sketch→photo domain gap
    is_canvas_sketch: Optional[bool] = None


class ColorSearchRequest(BaseModel):
    hex: str
    top_k: int = 25


class SimilarSearchRequest(BaseModel):
    filename: str
    top_k: int = 15


class ImageProbeRequest(BaseModel):
    image_data: str  # Base64 data URL
    filename: Optional[str] = "dropped_image.png"
    top_k: int = 15


class DirectoryIndexRequest(BaseModel):
    directory_path: str
    recursive: bool = True


class FileUploadItem(BaseModel):
    filename: str
    data: str  # Base64 data URL


class UploadPayload(BaseModel):
    files: List[FileUploadItem]


class FeedbackRequest(BaseModel):
    search_type: str  # "text" or "sketch"
    feedback: str  # "positive" (yes) or "negative" (no)
    filename: str  # Target image filename
    query: Optional[str] = ""
    sketch_data: Optional[str] = ""
    text_hint: Optional[str] = ""
    score: Optional[float] = None
    cluster: Optional[int] = None
    session_id: Optional[str] = None


# -----------------------------------------------------------------
# API ENDPOINTS
# -----------------------------------------------------------------

@app.get("/api/status")
def get_status():
    status = engine.get_system_status()
    status["model_ready"] = engine.model_ready
    status["turbo_mode"] = getattr(engine, "turbo_mode", False)
    return status


@app.post("/api/turbo")
def toggle_turbo_mode(enabled: Optional[bool] = None):
    new_state = engine.toggle_turbo_mode(enabled)
    return {
        "turbo_mode": new_state,
        "message": f"Turbo Mode (INT8 Quantized Offline Inference) {'enabled' if new_state else 'disabled'}"
    }


@app.post("/api/browse/folder")
def browse_local_folder():
    """
    Opens the native Windows/OS folder picker dialog so the user
    can click and choose any folder without manual typing.
    """
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected_dir = filedialog.askdirectory(title="Select Folder to Index in ZeroText")
        root.destroy()
        if selected_dir:
            return {"status": "ok", "directory": os.path.normpath(selected_dir)}
        return {"status": "cancelled", "directory": ""}
    except Exception as e:
        return {"status": "error", "message": str(e), "directory": ""}


@app.get("/api/benchmark")
def get_benchmark_results():
    """Returns the latest benchmark report metrics."""
    for name in ["BENCHMARK_REPORT.json", "detailed_benchmark.json"]:
        report_path = BASE_DIR / name
        if report_path.exists():
            try:
                with open(report_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                continue
    return {"status": "not_run", "message": "Benchmark report not generated yet."}


@app.get("/api/benchmark/pdf")
def get_benchmark_pdf():
    """Serves the generated BENCHMARK_REPORT.pdf."""
    pdf_path = BASE_DIR / "BENCHMARK_REPORT.pdf"
    if pdf_path.exists():
        return FileResponse(pdf_path, media_type="application/pdf", filename="BENCHMARK_REPORT.pdf")
    raise HTTPException(status_code=404, detail="Benchmark PDF not generated yet.")


@app.get("/api/images")
def get_images():
    return engine.get_all_images()


@app.get("/api/image/{filename}")
def get_image(filename: str):
    path_str = engine.get_image_path(filename)
    path = Path(path_str)
    if not path.exists():
        alt_path = SAMPLE_DIR / filename
        if alt_path.exists():
            path = alt_path
        else:
            alt_sketch = SKETCHES_DIR / filename
            if alt_sketch.exists():
                path = alt_sketch
            else:
                raise HTTPException(status_code=404, detail=f"Image {filename} not found.")

    mime_type, _ = mimetypes.guess_type(str(path))
    return FileResponse(path, media_type=mime_type or "image/jpeg")


@app.delete("/api/image/{filename}")
def delete_image(filename: str):
    success = engine.delete_image(filename)
    if not success:
        raise HTTPException(status_code=404, detail=f"Image {filename} not found or could not be deleted.")
    return {"status": "ok", "message": f"Image {filename} deleted successfully.", "filename": filename}


@app.get("/api/search/recommend_weights")
def get_recommended_weights(query: str):
    """
    Analyzes query and dynamically decides recommended scoring weights.
    Satisfies: 'recommended CLIP OCR Dominant colour deciding thing'.
    """
    return engine.recommend_weights(query)


@app.post("/api/search/hybrid")
def search_hybrid(req: HybridSearchRequest):
    results, rec = engine.hybrid_search(
        query=req.query,
        clip_weight=req.clip_weight,
        ocr_weight=req.ocr_weight,
        colour_weight=req.colour_weight,
        auto_weights=req.auto_weights,
        cluster_filter=req.cluster_filter,
        top_k=req.top_k,
    )
    words, colours = engine.analyse_query(req.query)
    return {
        "query": req.query,
        "detected_words": words,
        "detected_colours": colours,
        "recommendation": rec,
        "total_results": len(results),
        "results": results,
    }


@app.post("/api/search/sketch")
def search_sketch(req: SketchSearchRequest):
    try:
        data_str = req.sketch_data
        if "," in data_str:
            data_str = data_str.split(",", 1)[1]
        img_bytes = base64.b64decode(data_str)
        raw_img = Image.open(io.BytesIO(img_bytes))
        # Ensure transparent PNGs/sketches are cleanly composited on solid white background
        if raw_img.mode in ("RGBA", "LA") or (raw_img.mode == "P" and "transparency" in raw_img.info):
            bg = Image.new("RGBA", raw_img.size, (255, 255, 255, 255))
            bg.alpha_composite(raw_img.convert("RGBA"))
            img = bg.convert("RGB")
        else:
            img = raw_img.convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid sketch data: {e}")

    results = engine.sketch_search(
        img,
        top_k=req.top_k,
        text_hint=req.text_hint,
        is_canvas_sketch=req.is_canvas_sketch,
    )
    return {
        "total_results": len(results),
        "results": results,
    }


@app.post("/api/search/color")
def search_color(req: ColorSearchRequest):
    results = engine.color_search(req.hex, top_k=req.top_k)
    return {
        "color": req.hex,
        "total_results": len(results),
        "results": results,
    }


@app.post("/api/search/similar")
def search_similar(req: SimilarSearchRequest):
    results = engine.similar_images(req.filename, top_k=req.top_k)
    return {
        "target": req.filename,
        "total_results": len(results),
        "results": results,
    }


@app.post("/api/search/image_probe")
def search_image_probe(req: ImageProbeRequest):
    try:
        data_str = req.image_data
        if "," in data_str:
            data_str = data_str.split(",", 1)[1]
        img_bytes = base64.b64decode(data_str)
        raw_img = Image.open(io.BytesIO(img_bytes))
        if raw_img.mode in ("RGBA", "LA") or (raw_img.mode == "P" and "transparency" in raw_img.info):
            bg = Image.new("RGBA", raw_img.size, (255, 255, 255, 255))
            bg.alpha_composite(raw_img.convert("RGBA"))
            img = bg.convert("RGB")
        else:
            img = raw_img.convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {e}")

    return engine.image_probe_search(
        img,
        filename=req.filename or "dropped_image.png",
        top_k=req.top_k,
    )


@app.get("/api/vocabulary")
def get_smart_vocabulary():
    """Returns dynamic autocomplete and discovery chips pulled from dataset OCR, visual concepts, and dominant colours."""
    return engine.get_smart_vocabulary()


@app.post("/api/feedback")
def submit_feedback(req: FeedbackRequest):
    res = engine.record_feedback(
        search_type=req.search_type,
        feedback=req.feedback,
        filename=req.filename,
        query=req.query or "",
        sketch_data=req.sketch_data or "",
        text_hint=req.text_hint or "",
        score=req.score,
        cluster=req.cluster,
        session_id=req.session_id,
    )
    if res.get("status") == "error":
        raise HTTPException(status_code=400, detail=res.get("message", "Feedback submission error"))
    return res


@app.get("/api/feedback/stats")
def get_feedback_stats():
    return engine.get_feedback_stats()


@app.post("/api/index/upload")
def upload_and_index(payload: UploadPayload):
    saved_paths = []
    upload_dir = DATA_DIR / "sample_images"
    upload_dir.mkdir(parents=True, exist_ok=True)

    for item in payload.files:
        fn = Path(item.filename).name
        if not fn:
            continue
        try:
            data_str = item.data
            if "," in data_str:
                data_str = data_str.split(",", 1)[1]
            img_bytes = base64.b64decode(data_str)
            dest = upload_dir / fn
            with open(dest, "wb") as f:
                f.write(img_bytes)
            saved_paths.append(dest)
        except Exception as e:
            print(f"Failed to save upload {fn}: {e}")

    if saved_paths:
        engine.index_files_background(saved_paths)

    return {
        "message": f"Received {len(saved_paths)} images. Background indexing started.",
        "files": [p.name for p in saved_paths],
    }


@app.post("/api/index/directory")
def index_directory(req: DirectoryIndexRequest):
    try:
        found_count = engine.index_directory(req.directory_path, recursive=req.recursive)
        return {
            "message": f"Found {found_count} images in {req.directory_path}. Indexing started in background.",
            "directory": req.directory_path,
            "images_found": found_count,
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/index/status")
def get_indexing_status():
    with engine._lock:
        return dict(engine.indexing_state)


@app.post("/api/recluster")
def recluster_images():
    clusters = engine.run_clustering()
    engine._save_data()
    engine._smart_vocab_cache = None
    return {
        "message": "Reclustering completed successfully.",
        "clusters": clusters,
    }


@app.get("/api/sketches")
def get_sample_sketches():
    sketches = []
    if SKETCHES_DIR.exists():
        for p in sorted(SKETCHES_DIR.glob("*.*")):
            if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                sketches.append({
                    "filename": p.name,
                    "url": f"/api/sketches/{p.name}",
                })
    return sketches


@app.get("/api/sketches/{filename}")
def get_sample_sketch_file(filename: str):
    p = SKETCHES_DIR / filename
    if not p.exists():
        raise HTTPException(status_code=404, detail="Sketch not found.")
    mime_type, _ = mimetypes.guess_type(str(p))
    return FileResponse(p, media_type=mime_type or "image/jpeg")


# -----------------------------------------------------------------
# FRONTEND STATIC FILES & SPA SERVING
# -----------------------------------------------------------------

WEB_DIR = BASE_DIR / "web"
WEB_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_file = WEB_DIR / "index.html"
    if index_file.exists():
        with open(index_file, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>ZeroText Frontend Initializing...</h1>"
