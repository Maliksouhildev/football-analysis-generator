<div align="center">

# ⚽ Football Analysis Generator

**Turn raw football match clips into tactical breakdowns with player tracking, floor rings, heatmaps, and pass networks — plus an interactive browser control room.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org)
[![Gemini](https://img.shields.io/badge/Gemini-Vision%20AI-4285F4?style=for-the-badge&logo=googlegemini&logoColor=white)](https://ai.google.dev)
[![n8n](https://img.shields.io/badge/n8n-Workflow-EA4B71?style=for-the-badge&logo=n8n&logoColor=white)](https://n8n.io)
[![Pytest](https://img.shields.io/badge/Tests-Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://pytest.org)

[Overview](#-what-is-this) • [Preview](#-visual-outputs) • [Project Structure](#-project-structure) • [Install](#-step-by-step-installation) • [Status & Roadmap](#-status--roadmap)

</div>

---

## 📖 What Is This?

Making TV-style tactical football analysis (spotlights, pass maps, heatmaps, player movement trails) normally takes hours of manual keyframing. This project automates it with a **two-pass computer vision pipeline**:

1. **Local tracking (Pass 1):** Detects players on the grass using OpenCV and tracks them across frames with BoT-SORT / ByteTrack configs.
2. **Player identification (Pass 2):** Batches cropped jersey snapshots into **Gemini Vision** to read numbers and match players against the roster.
3. **Overlay rendering:** Draws floor rings, spotlights, heatmaps, and pass networks onto frames/clips.
4. **Control room:** Inspect results interactively using the bundled browser dashboard (`dashboard/index.html`).

---

## 📸 Visual Outputs

<div align="center">

![Tactical Spotlight Overlay](docs/images/tactical_spotlight_overlay.png)

*Perspective-aligned spotlight and floor ring tracking overlay.*

<p align="center">
  <img src="docs/images/heatmap_lamine_yamal.png" width="48%" alt="Player Tactical Heatmap" />
  <img src="docs/images/pass_network_barcelona.png" width="48%" alt="Team Pass Network" />
</p>

*Left: Player spatial heatmap. Right: Team passing network diagram.*

</div>

---

## 📂 Project Structure

```text
football-analysis-generator/
├── vision_pipeline/        # Core CV modules (detector, tracker, montage builder, renderer, API server)
├── configs/                # BoT-SORT & ByteTrack tracker YAML configs
├── dashboard/              # Static HTML/JS tactical control room (index.html)
├── scripts/                # Pipeline runners, evaluators, asset & clip helpers
├── src/                    # Auxiliary scrapers, checks & pipeline runner scripts
├── workflows/              # n8n workflow definitions
├── tests/                  # Automated unit & integration tests (27 test files)
├── docs/                   # Handover docs, tactical spec & preview images
├── test_data/              # Sample data used in evaluations
├── scratch/                # Experimental prototype script
├── pytest.ini              # Pytest configuration
└── .env.example            # Environment variables template
```

> **Note:** `scripts/` and `src/` currently contain several evaluation/experiment scripts alongside the main runners — see the roadmap below for planned cleanup (left untouched here to avoid breaking imports).

---

## 🚀 Step-by-Step Installation

> **Compatibility:** Windows, macOS, and Linux. Requires **Python 3.11+**, **FFmpeg**, and a **Google Gemini API key**.

1. **Clone the repository**
   ```bash
   git clone https://github.com/Maliksouhildev/football-analysis-generator.git
   cd football-analysis-generator
   ```

2. **Install Python packages** *(a `requirements.txt` hasn't been added yet — see Roadmap)*
   ```bash
   pip install opencv-python numpy pillow requests google-genai pyyaml pytest
   ```

3. **Verify FFmpeg is available**
   ```bash
   ffmpeg -version
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   ```
   Fill in `GEMINI_API_KEY` (and optional Telegram scraper variables if needed).

5. **Run the pipeline on a match clip**
   ```bash
   python scripts/run_video_pipeline.py --input match_clip.mp4 --output tactical_masterclass.mp4
   ```

6. **Start the local API server & open the dashboard**
   ```bash
   python vision_pipeline/api_server.py
   ```
   Then open `dashboard/index.html` in your browser.

7. **Run the test suite**
   ```bash
   pytest
   ```

---

## 📊 Status & Roadmap

```text
Progress: [███████░░░] ~70% — Core vision pipeline & dashboard work; packaging & cleanup needed
```

- [x] Local player detection & tracking configs (BoT-SORT / ByteTrack)
- [x] Two-pass hybrid Gemini Vision identification engine
- [x] Spotlight overlays, heatmaps, and pass network generators
- [x] Static tactical control room dashboard & local API server
- [x] Broad test suite in `tests/`
- [ ] Add a pinned `requirements.txt` (or `pyproject.toml`) for one-step installs
- [ ] Add a `Dockerfile` for reproducible FFmpeg + OpenCV setup
- [ ] Move experimental files out of `scratch/` and prune one-off scripts in `src/`
- [ ] Add a `LICENSE` file and GitHub Actions CI

---

## 🤝 Contributing

Contributions are welcome — especially adding a proper `requirements.txt`, Docker support, or improving player tracking accuracy. Check [`docs/DEVELOPER_HANDOVER.md`](docs/DEVELOPER_HANDOVER.md) before opening a PR.

Maintained by [Maliksouhildev](https://github.com/Maliksouhildev).
