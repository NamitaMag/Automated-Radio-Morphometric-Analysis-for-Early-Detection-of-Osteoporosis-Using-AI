# Osteoporosis Screening • Hybrid Ensemble Demo

AI-powered osteoporosis detection from panoramic X-ray images using a hybrid ensemble of ResNet-50 (CNN) and DeiT (Vision Transformer) with Grad-CAM explainability.

## Features

- **Dual-Branch Architecture**: Processes left and right mandibular ROIs separately
- **Hybrid Ensemble**: Combines ResNet-50 and DeiT predictions using soft-voting
- **Grad-CAM Visualization**: Shows which regions the model focuses on
- **Interactive UI**: Streamlit-based step-by-step inference pipeline
- **REST API**: FastAPI backend for predictions

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- Model checkpoints: `best_deit_model.pth` and `best_resnet_model.pth`
- Annotation file: `annotation.json` with ROI coordinates

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd demo
   ```

2. **Install dependencies**
   ```bash
   uv sync
   ```
   This creates a virtual environment and installs all required packages.

## Running the Application

### Backend (FastAPI Server)

Start the API server on port 8000:

```bash
uv run uvicorn server:app --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`
- API docs: `http://localhost:8000/docs`

### Frontend (Streamlit UI)

In a separate terminal, start the Streamlit interface:

```bash
uv run streamlit run main.py
```

The UI will open automatically in your browser at `http://localhost:8501`

## Usage

1. **Upload Image**: Select a panoramic X-ray image (.jpg, .png, .jpeg)
2. **Click Run**: The pipeline will execute in 5 steps:
   - Step 1: Match image with annotations
   - Step 2: Detect mandibular regions (left/right ROIs)
   - Step 3: Extract and display ROI crops
   - Step 4: Hybrid ensemble inference (ResNet + DeiT)
   - Step 5: Show diagnosis and Grad-CAM heatmaps

## API Example

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "image=@/path/to/xray.jpg" \
  -F "left_x=1090" \
  -F "left_y=1105" \
  -F "left_w=123" \
  -F "left_h=52" \
  -F "right_x=1782" \
  -F "right_y=1068" \
  -F "right_w=155" \
  -F "right_h=71" \
  -F "threshold=0.5"
```

## Project Structure

```
demo/
├── main.py              # Streamlit frontend
├── server.py            # FastAPI backend
├── models.py            # Model architectures
├── annotation.json      # ROI coordinates
├── best_deit_model.pth  # DeiT checkpoint
├── best_resnet_model.pth # ResNet checkpoint
├── pyproject.toml       # Dependencies
├── .gitignore
└── public/
    └── cams/            # Generated Grad-CAM images
```

## Configuration

Update these paths in the code if needed:

**main.py:**
```python
ANNOTATION_PATH = "/path/to/annotation.json"
PREDICT_URL = "http://localhost:8000/predict"
```

**server.py:**
```python
DEIT_CKPT_PATH = "/path/to/best_deit_model.pth"
RESNET_CKPT_PATH = "/path/to/best_resnet_model.pth"
```

## Troubleshooting

**Port already in use:**
```bash
# Backend on different port
uv run uvicorn server:app --host 0.0.0.0 --port 8001

# Update PREDICT_URL in main.py accordingly
```

**Models not found:**
Ensure `best_deit_model.pth` and `best_resnet_model.pth` are in the project root.

**API connection refused:**
Make sure the backend server is running before starting the Streamlit UI.

