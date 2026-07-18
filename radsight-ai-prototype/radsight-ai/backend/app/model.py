"""
RadSight AI - Core model wrapper.

Loads a pretrained chest X-ray classification model (DenseNet121, trained on a
pooled set of public datasets: NIH ChestX-ray14, CheXpert, MIMIC-CXR, PadChest,
OpenI, Kaggle RSNA - via the open-source `torchxrayvision` library) and exposes:

  - predict(image_bytes)      -> dict of pathology -> probability (0-1)
  - gradcam(image_bytes, pathology) -> base64 PNG heatmap overlay

IMPORTANT: This model is a research/prototype model. It is NOT FDA/CE cleared
and must never be used for real clinical decision-making. See DISCLAIMER.md.
"""

import base64
import io

import cv2
import numpy as np
import skimage.io
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from PIL import Image
from torchxrayvision.datasets import XRayCenterCrop, XRayResizer

IMG_SIZE = 224
_crop = XRayCenterCrop()
_resize = XRayResizer(IMG_SIZE)

_model = None  # lazy-loaded singleton


def get_model():
    """Lazily load and cache the pretrained model (first call downloads weights)."""
    global _model
    if _model is None:
        _model = xrv.models.DenseNet(weights="densenet121-res224-all")
        _model.eval()
    return _model


def _bytes_to_xrv_array(image_bytes: bytes) -> np.ndarray:
    """Decode raw image bytes into the single-channel, normalized array xrv expects."""
    img = skimage.io.imread(io.BytesIO(image_bytes))
    img = xrv.datasets.normalize(img, 255)
    if len(img.shape) > 2:
        img = img[:, :, 0]
    img = img[None, :, :]  # (1, H, W)
    img = _crop(img)
    img = _resize(img)
    return img


def preprocess(image_bytes: bytes) -> torch.Tensor:
    """Full preprocessing pipeline: bytes -> normalized model-ready tensor (1,1,224,224)."""
    arr = _bytes_to_xrv_array(image_bytes)
    tensor = torch.from_numpy(arr).unsqueeze(0).float()
    return tensor


def predict(image_bytes: bytes) -> dict:
    """Run inference. Returns {pathology_name: probability} sorted descending."""
    model = get_model()
    tensor = preprocess(image_bytes)
    with torch.no_grad():
        out = model(tensor)
    probs = out[0].detach().numpy()
    preds = dict(zip(model.pathologies, probs.tolist()))
    return dict(sorted(preds.items(), key=lambda kv: -kv[1]))


def _get_original_display_image(image_bytes: bytes) -> np.ndarray:
    """Return an 8-bit RGB display copy of the original image, resized to IMG_SIZE."""
    img = Image.open(io.BytesIO(image_bytes)).convert("L")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img)
    rgb = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    return rgb


def gradcam_overlay(image_bytes: bytes, pathology: str) -> str:
    """
    Compute a Grad-CAM heatmap for the given pathology and overlay it on the
    original image. Returns a base64-encoded PNG data URI string.

    Note: this reimplements DenseNet.forward()/features2() manually (instead of
    hooking into the existing inplace-ReLU forward pass) because torchxrayvision's
    forward uses F.relu(..., inplace=True) on the exact feature-map tensor we need
    gradients for, which autograd forbids when combined with hooks.
    """
    from torchxrayvision import utils as xrv_utils
    from torchxrayvision.models import op_norm

    model = get_model()
    if pathology not in model.pathologies:
        raise ValueError(f"Unknown pathology '{pathology}'")
    target_idx = model.pathologies.index(pathology)

    tensor = preprocess(image_bytes)

    model.zero_grad()
    x = tensor
    if hasattr(model, "input_resolution"):
        x = xrv_utils.fix_resolution(x, model.input_resolution, model)

    features = model.features(x)   # (1, C, H, W) - our Grad-CAM target activations
    features.retain_grad()

    relu_out = F.relu(features)    # NOT inplace, so `features` stays intact for grad
    pooled = F.adaptive_avg_pool2d(relu_out, (1, 1)).view(features.size(0), -1)
    logits = model.classifier(pooled)

    if getattr(model, "op_threshs", None) is not None:
        out = torch.sigmoid(logits)
        out = op_norm(out, model.op_threshs)
    else:
        out = torch.sigmoid(logits)

    score = out[0, target_idx]
    score.backward()

    grads = features.grad[0]           # (C, H, W)
    acts = features.detach()[0]        # (C, H, W)
    weights = grads.mean(dim=(1, 2))   # (C,)

    cam = torch.zeros(acts.shape[1:], dtype=torch.float32)
    for i, w in enumerate(weights):
        cam += w * acts[i]
    cam = F.relu(cam)
    cam = cam.detach().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()

    cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    base_img = _get_original_display_image(image_bytes)
    overlay = cv2.addWeighted(base_img, 0.6, heatmap, 0.4, 0)

    pil_overlay = Image.fromarray(overlay)
    buf = io.BytesIO()
    pil_overlay.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"
