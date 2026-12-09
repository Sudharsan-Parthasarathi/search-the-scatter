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
import json
import mimetypes
import shutil
import sys
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image

from pipeline import (
    BASE_DIR,
    DATA_DIR,
    SAMPLE_DIR,
    SKETCHES_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
    get_engine,
)

app = FastAPI(
    title="Search the Scatter API",
    description="Multimodal Visual Galaxy Explorer & Semantic Search System",
    version="3.0.0",
)

# Enable CORS for local development (credentials disabled with wildcard origin)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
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


def _clamp_top_k(top_k: int, default: int = 25) -> int:
    try:
        val = int(top_k)
    except (TypeError, ValueError):
        return default
    return max(1, min(val, 500))


def _decode_base64_rgb_image(data_url_or_b64: str) -> Image.Image:
    if not data_url_or_b64 or not isinstance(data_url_or_b64, str):
        raise ValueError("Empty image payload")
    data_str = data_url_or_b64.split(",", 1)[1] if "," in data_url_or_b64 else data_url_or_b64
    img_bytes = base64.b64decode(data_str, validate=False)
    with Image.open(io.BytesIO(img_bytes)) as raw_img:
        raw_img.load()
        if raw_img.mode in ("RGBA", "LA") or (raw_img.mode == "P" and "transparency" in raw_img.info):
            bg = Image.new("RGBA", raw_img.size, (255, 255, 255, 255))
            bg.alpha_composite(raw_img.convert("RGBA"))
            return bg.convert("RGB")
        return raw_img.convert("RGB")


def _resolve_safe_file(directory: Path, filename: str) -> Optional[Path]:
    safe_name = Path(filename).name
    if not safe_name or safe_name in (".", ".."):
        return None
    base_resolved = directory.resolve()
    candidate = (directory / safe_name).resolve()
    try:
        if candidate.is_relative_to(base_resolved) and candidate.is_file():
            return candidate
    except Exception:
        return None
    return None


@app.post("/api/browse/folder")
def browse_local_folder():
    """
    Opens the native Windows/OS folder picker dialog so the user
    can click and choose any folder without manual typing.
    """
    if sys.platform != "win32" and not os.environ.get("DISPLAY"):
        return {
            "status": "error",
            "message": "Folder dialog unavailable in headless environment. Enter path manually.",
            "directory": "",
        }
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected_dir = filedialog.askdirectory(title="Select Folder to Index in Search the Scatter")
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
        if report_path.is_file():
            try:
                with open(report_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"[ZERO-TEXT] Failed reading benchmark report {name}: {e}")
                continue
    return {"status": "not_run", "message": "Benchmark report not generated yet."}


@app.get("/api/benchmark/pdf")
def get_benchmark_pdf():
    """Serves the generated BENCHMARK_REPORT.pdf."""
    pdf_path = BASE_DIR / "BENCHMARK_REPORT.pdf"
    if pdf_path.is_file():
        return FileResponse(pdf_path, media_type="application/pdf", filename="BENCHMARK_REPORT.pdf")
    raise HTTPException(status_code=404, detail="Benchmark PDF not generated yet.")


@app.get("/api/images")
def get_images():
    return engine.get_all_images()


@app.get("/api/image/{filename}")
def get_image(filename: str):
    safe_name = Path(filename).name
    if not safe_name or safe_name in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid filename.")

    path = None
    path_str = engine.get_image_path(safe_name)
    if path_str:
        cand = Path(path_str)
        if cand.is_file():
            path = cand

    if path is None:
        path = _resolve_safe_file(SAMPLE_DIR, safe_name) or _resolve_safe_file(SKETCHES_DIR, safe_name)

    if path is None:
        raise HTTPException(status_code=404, detail=f"Image {safe_name} not found.")

    mime_type, _ = mimetypes.guess_type(str(path))
    return FileResponse(path, media_type=mime_type or "image/jpeg")


@app.delete("/api/image/{filename}")
def delete_image(filename: str):
    safe_name = Path(filename).name
    if not safe_name or safe_name in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    success = engine.delete_image(safe_name)
    if not success:
        raise HTTPException(status_code=404, detail=f"Image {safe_name} not found or could not be deleted.")
    return {"status": "ok", "message": f"Image {safe_name} deleted successfully.", "filename": safe_name}


@app.get("/api/search/recommend_weights")
def get_recommended_weights(query: str = ""):
    """
    Analyzes query and dynamically decides recommended scoring weights.
    Satisfies: 'recommended CLIP OCR Dominant colour deciding thing'.
    """
    return engine.recommend_weights(query)


@app.post("/api/search/hybrid")
def search_hybrid(req: HybridSearchRequest):
    top_k = _clamp_top_k(req.top_k, default=50)
    results, rec = engine.hybrid_search(
        query=req.query,
        clip_weight=req.clip_weight,
        ocr_weight=req.ocr_weight,
        colour_weight=req.colour_weight,
        auto_weights=req.auto_weights,
        cluster_filter=req.cluster_filter,
        top_k=top_k,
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
        img = _decode_base64_rgb_image(req.sketch_data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid sketch data: {e}")

    results = engine.sketch_search(
        img,
        top_k=_clamp_top_k(req.top_k, default=25),
        text_hint=req.text_hint,
        is_canvas_sketch=req.is_canvas_sketch,
    )
    return {
        "total_results": len(results),
        "results": results,
    }


@app.post("/api/search/color")
def search_color(req: ColorSearchRequest):
    try:
        results = engine.color_search(req.hex, top_k=_clamp_top_k(req.top_k, default=25))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "color": req.hex,
        "total_results": len(results),
        "results": results,
    }


@app.post("/api/search/similar")
def search_similar(req: SimilarSearchRequest):
    safe_name = Path(req.filename).name
    results = engine.similar_images(safe_name, top_k=_clamp_top_k(req.top_k, default=15))
    return {
        "target": safe_name,
        "total_results": len(results),
        "results": results,
    }


@app.post("/api/search/image_probe")
def search_image_probe(req: ImageProbeRequest):
    try:
        img = _decode_base64_rgb_image(req.image_data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {e}")

    safe_name = Path(req.filename or "dropped_image.png").name or "dropped_image.png"
    return engine.image_probe_search(
        img,
        filename=safe_name,
        top_k=_clamp_top_k(req.top_k, default=15),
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
    skipped_files = []
    upload_dir = (DATA_DIR / "sample_images").resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)

    for item in payload.files:
        raw_name = Path(item.filename).name
        if not raw_name or raw_name in (".", ".."):
            continue
        suffix = Path(raw_name).suffix.lower()
        if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
            skipped_files.append(raw_name)
            continue

        try:
            data_str = item.data.split(",", 1)[1] if "," in item.data else item.data
            img_bytes = base64.b64decode(data_str)
            # Validate image payload before persisting
            with Image.open(io.BytesIO(img_bytes)) as test_img:
                test_img.verify()

            # Deduplicate filename if it already exists on disk so existing files are not clobbered
            candidate = (upload_dir / raw_name).resolve()
            if not candidate.is_relative_to(upload_dir):
                continue
            if candidate.exists():
                stem = Path(raw_name).stem
                counter = 1
                while (upload_dir / f"{stem}_{counter}{suffix}").exists():
                    counter += 1
                candidate = (upload_dir / f"{stem}_{counter}{suffix}").resolve()

            with open(candidate, "wb") as f:
                f.write(img_bytes)
            saved_paths.append(candidate)
        except Exception as e:
            print(f"Failed to save upload {raw_name}: {e}")
            skipped_files.append(raw_name)

    if not saved_paths:
        raise HTTPException(
            status_code=400,
            detail="No valid image files found in upload payload.",
        )

    engine.index_files_background(saved_paths)

    return {
        "message": f"Received {len(saved_paths)} images. Background indexing started.",
        "files": [p.name for p in saved_paths],
        "skipped": skipped_files,
    }


@app.post("/api/index/directory")
def index_directory(req: DirectoryIndexRequest):
    dir_str = (req.directory_path or "").strip()
    if not dir_str:
        raise HTTPException(status_code=400, detail="Directory path must not be empty.")
    try:
        found_count = engine.index_directory(dir_str, recursive=req.recursive)
        if found_count == 0:
            return {
                "message": f"No supported images found in {dir_str}.",
                "directory": dir_str,
                "images_found": 0,
            }
        return {
            "message": f"Found {found_count} images in {dir_str}. Indexing started in background.",
            "directory": dir_str,
            "images_found": found_count,
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/index/status")
def get_indexing_status():
    return engine.get_system_status()["indexing_state"]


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
        from urllib.parse import quote
        for p in sorted(SKETCHES_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                sketches.append({
                    "filename": p.name,
                    "url": f"/api/sketches/{quote(p.name)}",
                })
    return sketches


@app.get("/api/sketches/{filename}")
def get_sample_sketch_file(filename: str):
    p = _resolve_safe_file(SKETCHES_DIR, filename)
    if p is None:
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
    return "<h1>Search the Scatter Frontend Initializing...</h1>"
