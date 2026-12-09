---
title: Search the Scatter
emoji: 🌌
colorFrom: cyan
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
---

# 🌌 Search the Scatter — Multimodal Visual Galaxy & Semantic Discovery Engine

> **Search the Scatter** is a next-generation visual discovery and multimodal semantic search application. It unifies **OpenCLIP ViT-B/32 neural representations**, **RapidOCR text extraction**, **K-Means dominant color clustering**, and **3D WebGL / UMAP galaxy projections** into an interactive standalone web application.

---

## ✨ Features

- 🪐 **3D WebGL Celestial Galaxy**: Interactive 3D visual star map powered by Three.js with realistic starfield, smooth orbit controls, cluster halos, and holographic card hover previews.
- 🗺️ **2D UMAP Star Map**: Fast 2D semantic projection with zoom/pan and cluster boundary hulls.
- 🗂️ **Adaptive Gallery Grid**: Responsive masonry card grid with score badges, cluster filters, and full-screen lightbox.
- 🔍 **Multimodal Hybrid Search**:
  - Semantic natural language search with OpenCLIP (`laion2b_s34b_b79k`).
  - Text-in-image OCR search powered by RapidOCR.
  - Color palette matching with dynamic HEX picker and color detection.
  - Interactive weight sliders (CLIP, OCR, Color) for fine-grained ranking customization.
- ✏️ **Sketch-to-Image Search Studio**:
  - In-browser interactive drawing canvas with pen, flood fill, color palette, and stroke sizing.
  - Learned neural projection adapter mapping sketches directly into CLIP's joint visual space.
- ⚡ **INT8 Turbo Mode**: Dynamic quantization for low-latency CPU inference without sacrificing recall.
- 📁 **Live Local Directory Ingestion**: One-click folder scanning to crawl, embed, OCR, and dynamically recluster any image collection on your computer.
- 📊 **Built-in System Benchmarks**: In-app performance telemetry measuring P50/P95 latencies and 100k scaling curves.

---

## 🚀 Quick Start

### 1. Requirements & Prerequisites
- Python 3.10+
- PyTorch & Torchvision
- Dependencies in `requirements.txt`

### 2. Installation
```bash
# Clone the repository (or navigate to directory)
cd E:\zero-text-app

# Install dependencies
pip install -r requirements.txt
```

### 3. Launching the App
Simply double-click `run_app.bat` or run:
```bash
python main.py
```
This automatically starts the FastAPI server on `http://127.0.0.1:8000` and launches your default browser to the interactive 3D Visual Galaxy.

**Command-line options:**
```bash
python main.py --port 8080      # Run on custom port
python main.py --no-browser     # Start server without automatically launching browser
python main.py --legacy-gui     # Launch classic Tkinter desktop GUI
```

---

## 📁 Project Architecture

```
zero-text-app/
├── data/                       # FAISS index, embeddings, cluster cache, sample images
│   ├── sample_images/          # Default image library
│   ├── sketches/               # Sketch query examples
│   ├── image_index.faiss       # 512-dim L2 / Cosine FAISS index
│   ├── image_metadata.json     # Metadata and file paths
│   └── cluster_results.json    # HDBSCAN clusters & 2D/3D UMAP coordinates
├── model_cache/                # Cached OpenCLIP ViT-B/32 weights
├── web/                        # Modern Frontend Web UI
│   ├── index.html              # Single Page Application
│   ├── css/
│   │   ├── styles.css          # Main cosmic dark theme UI stylesheet
│   │   └── tour.css            # Interactive tour stylesheet
│   └── js/
│       ├── app.js              # Application state and event controllers
│       ├── galaxy3d.js         # Three.js 3D WebGL cosmic galaxy engine
│       ├── galaxy2d.js         # Canvas 2D star map engine
│       ├── sketch.js           # Sketch drawing studio & palette manager
│       └── tour.js             # Interactive feature walkthrough guide
├── scripts/                    # Training and benchmarking scripts
│   ├── benchmark_system.py     # End-to-end latency & throughput benchmark
│   ├── build_concept_anchors.py# Semantic anchor generator
│   └── train_sketch_projection.py # Sketch adapter trainer
├── tests/                      # Verification and test suites
│   ├── test_feedback_enrichment.py
│   └── ...
├── app.py                      # Hugging Face Spaces Gradio entry point
├── server.py                   # FastAPI application & REST endpoints
├── pipeline.py                 # Core AI Engine (CLIP, RapidOCR, FAISS, HDBSCAN)
├── main.py                     # Primary desktop launcher entry point
├── run_app.bat                 # One-click Windows launch script
└── requirements.txt            # Python dependencies
```

---

## 🧪 Testing & Verification

Run the integration test suite:
```bash
python test_app_endpoints.py
```
Or run the full system benchmark:
```bash
python scripts/benchmark_system.py
```

---

## 📜 License
MIT License.
