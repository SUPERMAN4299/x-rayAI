# RadSight AI — Phase 1 Prototype

A working AI-assisted chest X-ray analysis tool: upload a frontal chest
radiograph, get pathology predictions, a Grad-CAM heatmap showing *why* the
model flagged what it flagged, and a structured draft report — the Phase 1
scope from the RadSight AI product plan (image analysis, abnormality
detection, explainability, and automated report generation).

This is a **real, working prototype**, not mocked-up code: it uses an actual
pretrained chest X-ray classification model and produces real predictions on
real images.

> ⚠️ **Not a medical device.** This is a research/demo prototype. It has not
> been validated, cleared, or approved by any regulatory body (FDA, CE, etc.)
> and must never be used to inform real patient care. See `DISCLAIMER.md`.

---

## What's actually in here

| Piece | What it does | How |
|---|---|---|
| **Inference** | Classifies 18 chest pathologies (Pneumonia, Effusion, Cardiomegaly, Nodule, Fracture, etc.) | Pretrained DenseNet121 via [`torchxrayvision`](https://github.com/mlmed/torchxrayvision), trained on a pooled set of public datasets (NIH ChestX-ray14, CheXpert, MIMIC-CXR, PadChest, OpenI, Kaggle RSNA) |
| **Explainability** | Highlights the image regions that drove the top prediction | Grad-CAM computed on the model's final convolutional feature maps |
| **Report generation** | Turns probabilities into a structured Findings/Impression draft | Rule-based template engine (transparent and auditable — not an LLM guessing text) |
| **Urgency flag** | Flags studies with potentially critical findings | Threshold check against a configurable critical-pathology list |
| **API** | Serves all of the above | FastAPI, single `/api/analyze` endpoint |
| **UI** | Upload, preview, toggle original/heatmap, view findings + report | Static HTML/JS, no build step, served by the same FastAPI app |

This matches Phase 1 of the roadmap in the product doc: chest X-ray upload,
pneumonia/abnormality detection, heatmap visualization, draft report
generation.

## What's *not* in here yet (see product doc for the full vision)

CT/MRI/ultrasound/mammography support, PACS/RIS integration, DICOM ingestion
beyond basic decoding, user authentication, the clinical dashboard
(turnaround time, productivity metrics), historical study comparison, and
multi-language reporting are all later-phase items — deliberately out of
scope for a Phase 1 prototype. The `backend/app/` structure is organized so
each of these can be added as its own module later.

---

## Quickstart

Requires Python 3.10+. A GPU is *not* required — inference runs fine on CPU
(a few seconds per image); GPU just makes it faster.

```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser. Upload a chest X-ray (PNG or
JPEG — plain photos of X-ray film work too, though real DICOM exports give
better results) and click "Run AI Analysis".

The first request will download the pretrained model weights (~30MB) from
the `torchxrayvision` GitHub releases — this happens once and is cached to
`~/.torchxrayvision/`.

**Don't have a chest X-ray handy?** We've provided a sample in `backend/sample_images/`. Alternatively, the [NIH Chest X-ray14 dataset](https://nihcc.app.box.com/v/ChestXray-NIHCC)
and [Kaggle's chest X-ray pneumonia dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
are both public and commonly used for testing tools like this.

### API only (no UI)

**Health Check**
```bash
curl http://localhost:8000/api/health
```

**Run Analysis**
```bash
curl -X POST http://localhost:8000/api/analyze \
  -F "file=@/path/to/chest_xray.png;type=image/png"
```

Returns JSON with `predictions`, `top_finding`, `heatmap_image` (base64 PNG), `heatmap_pathology`, `report`
(findings/impression/urgent/positive_findings/borderline_findings), `inference_time_ms`, and a `disclaimer`.

---

## Project structure

```
radsight-ai/
├── backend/
│   ├── app/
│   │   ├── main.py       # FastAPI app, /api/analyze and /api/health endpoints
│   │   ├── model.py       # Model loading, preprocessing, inference, Grad-CAM
│   │   ├── report.py      # Findings/impression report template engine
│   │   └── static/
│   │       └── index.html # Frontend (no build step needed)
│   ├── sample_images/     # Sample X-ray images for testing
│   └── requirements.txt
├── DISCLAIMER.md
└── README.md              # you are here
```

## How the pieces fit together

1. `POST /api/analyze` receives an uploaded image.
2. `model.py` preprocesses it (grayscale, normalize, center-crop, resize to
   224×224 — the exact pipeline the model was trained on) and runs it through
   the DenseNet.
3. The top-scoring pathology is passed to `gradcam_overlay()`, which
   backpropagates from that prediction to the last convolutional feature map
   and produces a heatmap overlay.
4. `report.py` converts all 18 probabilities into a structured Findings /
   Impression draft using configurable thresholds (`POSITIVE_THRESHOLD =
   0.50`, `BORDERLINE_THRESHOLD = 0.35`) and phrase templates per pathology.
5. Everything is returned as one JSON payload; the frontend renders it.

## Tuning it

- **Thresholds & urgent-finding list** — `backend/app/report.py`, top of file.
- **Report phrasing** — `FINDING_PHRASES` dict in `report.py`.
- **Model** — `torchxrayvision` also ships ResNet variants and models trained
  on individual datasets (e.g. `densenet121-res224-chex` for CheXpert-only).
  Swap the `weights=` string in `model.py`'s `get_model()`.
- **Max upload size / accepted types** — top of `main.py`.

## Extending toward the full product vision

Natural next steps, in roughly the order the product doc's roadmap suggests:

- **Phase 2**: add a bone-fracture model, CT slice viewer (`pydicom` +
  windowing), basic auth (FastAPI has good middleware options for this).
- **Historical comparison**: store prior studies per patient (needs a real DB
  — swap in PostgreSQL as the doc specifies) and diff findings over time.
- **PACS/RIS integration**: `pydicom` + a DICOM network library (e.g.
  `pynetdicom`) to pull studies directly instead of manual upload.
- **Dashboard**: the metrics the doc describes (turnaround time, radiologist
  productivity) just need you to start logging `inference_time_ms` and
  report-approval events to a database — the data's already flowing through
  `/api/analyze`.

## A note on going further with AI models

If/when you want to fine-tune on your own labeled data (rather than using
the off-the-shelf pretrained weights), that's a materially bigger project —
data pipeline, training infra, validation against radiologist ground truth,
and (per the original product doc's compliance section) navigating the
regulatory path for anything used in real clinical settings. This prototype
deliberately stays on the "pretrained model + rule-based report" side of
that line, which is what makes it something you can run today.
