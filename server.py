import io
import os
import time
import uuid

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from models import DualBranchDeiT, DualBranchResNet
import torch
import torch.nn.functional as F
import torchvision.transforms as T

import numpy as np
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


# -----------------------------
# Config (match training)
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_CLASSES = 2
INPUT_IMAGE_SIZE = 128
DEIT_MODEL_NAME = "facebook/deit-small-patch16-224"
DEIT_FEATURE_DIM = 384
RESNET_FEATURE_DIM = 2048

DEIT_CKPT_PATH = "/Users/vrashankshetty/Documents/Capstone/demo/best_deit_model.pth"
RESNET_CKPT_PATH = "/Users/vrashankshetty/Documents/Capstone/demo/best_resnet_model.pth"

IDX_TO_LABEL = {0: "Osteoporosis: Absent", 1: "Osteoporosis: Present"}

# Where we store generated images
PUBLIC_DIR = os.path.join(os.path.dirname(__file__), "public")
CAMS_DIR = os.path.join(PUBLIC_DIR, "cams")
os.makedirs(CAMS_DIR, exist_ok=True)

# Preprocess (must match training)
preprocess = T.Compose([
    T.Resize((INPUT_IMAGE_SIZE, INPUT_IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

app = FastAPI(title="Osteoporosis Hybrid Ensemble Inference + GradCAM")

# Serve public folder
app.mount("/public", StaticFiles(directory=PUBLIC_DIR), name="public")

deit_model = None
resnet_model = None


# -----------------------------
# Utilities
# -----------------------------
def crop_xywh(img: Image.Image, x: int, y: int, w: int, h: int) -> Image.Image:
    W, H = img.size
    x1 = max(0, min(W - 1, x))
    y1 = max(0, min(H - 1, y))
    x2 = max(1, min(W, x + w))
    y2 = max(1, min(H, y + h))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid ROI (after clamping to image bounds).")
    return img.crop((x1, y1, x2, y2))


def to_batch_tensor(pil_img: Image.Image) -> torch.Tensor:
    return preprocess(pil_img).unsqueeze(0)  # [1, C, H, W]


def unnormalize_rgb01(t: torch.Tensor) -> np.ndarray:
    """Normalized tensor [1,3,H,W] -> RGB float [H,W,3] in 0..1"""
    mean = torch.tensor([0.485, 0.456, 0.406], device=t.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=t.device).view(1, 3, 1, 1)
    x = (t * std + mean).clamp(0, 1)
    return x[0].permute(1, 2, 0).detach().cpu().numpy()


# Wrappers: GradCAM expects model(input_tensor) so we fix the other branch
class LeftOnlyWrapper(torch.nn.Module):
    def __init__(self, dual_model, right_tensor):
        super().__init__()
        self.m = dual_model
        self.right = right_tensor
    def forward(self, left):
        return self.m(left, self.right)


class RightOnlyWrapper(torch.nn.Module):
    def __init__(self, dual_model, left_tensor):
        super().__init__()
        self.m = dual_model
        self.left = left_tensor
    def forward(self, right):
        return self.m(self.left, right)


from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget



def compute_resnet_gradcam_images(dual_resnet_model, left_t, right_t, target_class=1):
    print(f"[GradCAM] Starting computation for target class {target_class}")
    print(f"[GradCAM] left_t shape: {left_t.shape}, right_t shape: {right_t.shape}")
    
    # Enable gradients for CAM computation
    left_t.requires_grad = True
    right_t.requires_grad = True
    
    dual_resnet_model.eval()

    # Use the last bottleneck block in layer4 (index 7 is layer4, then get last block)
    layer4 = dual_resnet_model.resnet_feature_extractor[7]
    target_layer = layer4[-1]  # Last Bottleneck block in layer4
    print(f"[GradCAM] Target layer: {target_layer}")

    # Explicit target (positive class = 1 for osteoporosis)
    targets = [ClassifierOutputTarget(target_class)]

    # LEFT CAM
    print("[GradCAM] Computing left CAM...")
    left_wrap = LeftOnlyWrapper(dual_resnet_model, right_t)
    cam_left = GradCAM(model=left_wrap, target_layers=[target_layer])
    gray_left = cam_left(input_tensor=left_t, targets=targets)
    print(f"[GradCAM] gray_left type: {type(gray_left)}, shape: {gray_left.shape if gray_left is not None else 'None'}")
    if gray_left is None:
        raise RuntimeError("GradCAM returned None for left.")
    gray_left = gray_left[0]

    left_rgb = unnormalize_rgb01(left_t)
    print(f"[GradCAM] left_rgb shape: {left_rgb.shape}")
    vis_left = show_cam_on_image(left_rgb, gray_left, use_rgb=True)
    print(f"[GradCAM] vis_left shape: {vis_left.shape}")

    # RIGHT CAM
    print("[GradCAM] Computing right CAM...")
    right_wrap = RightOnlyWrapper(dual_resnet_model, left_t)
    cam_right = GradCAM(model=right_wrap, target_layers=[target_layer])
    gray_right = cam_right(input_tensor=right_t, targets=targets)
    print(f"[GradCAM] gray_right type: {type(gray_right)}, shape: {gray_right.shape if gray_right is not None else 'None'}")
    if gray_right is None:
        raise RuntimeError("GradCAM returned None for right.")
    gray_right = gray_right[0]

    right_rgb = unnormalize_rgb01(right_t)
    print(f"[GradCAM] right_rgb shape: {right_rgb.shape}")
    vis_right = show_cam_on_image(right_rgb, gray_right, use_rgb=True)
    print(f"[GradCAM] vis_right shape: {vis_right.shape}")

    print("[GradCAM] Completed successfully")
    return vis_left, vis_right



def save_rgb_image(rgb_uint8: np.ndarray, path: str):
    """rgb_uint8 is RGB; cv2 expects BGR"""
    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, bgr)


@app.on_event("startup")
def load_models():
    global deit_model, resnet_model

    deit_model = DualBranchDeiT(DEIT_MODEL_NAME, NUM_CLASSES, INPUT_IMAGE_SIZE, DEIT_FEATURE_DIM).to(DEVICE)
    resnet_model = DualBranchResNet(NUM_CLASSES, RESNET_FEATURE_DIM).to(DEVICE)

    deit_model.load_state_dict(torch.load(DEIT_CKPT_PATH, map_location=DEVICE))
    resnet_model.load_state_dict(torch.load(RESNET_CKPT_PATH, map_location=DEVICE))

    deit_model.eval()
    resnet_model.eval()

    print(f"[Startup] Models loaded on {DEVICE}")
    print(f"[Startup] Serving static files from {PUBLIC_DIR} at /public")


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),

    left_x: int = Form(...),
    left_y: int = Form(...),
    left_w: int = Form(...),
    left_h: int = Form(...),

    right_x: int = Form(...),
    right_y: int = Form(...),
    right_w: int = Form(...),
    right_h: int = Form(...),

    threshold: float = Form(0.5),
    return_cam: bool = Form(True),  # allow disabling CAM if you want faster calls
):
    if deit_model is None or resnet_model is None:
        raise HTTPException(status_code=500, detail="Models not loaded.")

    contents = await image.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image.")

    # Crop ROIs
    try:
        left_crop = crop_xywh(img, left_x, left_y, left_w, left_h)
        right_crop = crop_xywh(img, right_x, right_y, right_w, right_h)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"ROI error: {str(e)}")

    left_t = to_batch_tensor(left_crop).to(DEVICE)
    right_t = to_batch_tensor(right_crop).to(DEVICE)

    t0 = time.time()

    # Inference (ensemble)
    with torch.no_grad():
        logits_deit = deit_model(left_t, right_t)
        logits_resnet = resnet_model(left_t, right_t)

        proba_deit = F.softmax(logits_deit, dim=1)
        proba_resnet = F.softmax(logits_resnet, dim=1)
        proba_ens = (proba_deit + proba_resnet) / 2.0

        p_present = float(proba_ens[0, 1].item())
        pred_idx = 1 if p_present >= threshold else 0

    cam_urls = None

    # Grad-CAM (ResNet) — needs gradients, so NOT under torch.no_grad()
    if True:
        try:
            print("[Predict] Starting Grad-CAM computation...")
            vis_left, vis_right = compute_resnet_gradcam_images(resnet_model, left_t, right_t)
            print(f"[Predict] vis_left shape: {vis_left.shape}, vis_right shape: {vis_right.shape}")
            run_id = uuid.uuid4().hex
            left_path = os.path.join(CAMS_DIR, f"{run_id}_left_cam.png")
            right_path = os.path.join(CAMS_DIR, f"{run_id}_right_cam.png")

            save_rgb_image(vis_left, left_path)
            save_rgb_image(vis_right, right_path)
            print(f"[Predict] Saved CAM images: {left_path}, {right_path}")

            # URLs that Streamlit can load
            cam_urls = {
                "left_cam_url": f"/public/cams/{os.path.basename(left_path)}",
                "right_cam_url": f"/public/cams/{os.path.basename(right_path)}",
            }
            print(f"[Predict] CAM URLs: {cam_urls}")
        except Exception as e:
            # Don't fail prediction if CAM fails; just report the error
            print(f"[Predict] Grad-CAM error: {str(e)}")
            import traceback
            traceback.print_exc()
            cam_urls = {"error": f"Grad-CAM failed: {str(e)}"}

    latency_ms = (time.time() - t0) * 1000.0

    return JSONResponse({
        "prediction_index": pred_idx,
        "prediction_label": IDX_TO_LABEL[pred_idx],
        "threshold": threshold,
        "latency_ms": round(latency_ms, 2),
        "probabilities": {
            "ensemble": {"absent": float(proba_ens[0, 0]), "present": float(proba_ens[0, 1])},
            "deit": {"absent": float(proba_deit[0, 0]), "present": float(proba_deit[0, 1])},
            "resnet": {"absent": float(proba_resnet[0, 0]), "present": float(proba_resnet[0, 1])},
        },
        "roi_used": {
            "left": {"x": left_x, "y": left_y, "width": left_w, "height": left_h},
            "right": {"x": right_x, "y": right_y, "width": right_w, "height": right_h},
        },
        "cams": cam_urls
    })

