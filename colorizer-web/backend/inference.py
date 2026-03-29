"""Load weights and run colorization (LAB pipeline from notebook)."""

import io
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from skimage import color

from model import ResNet18Colorizer

IMAGE_SIZE = int(os.environ.get("COLORIZER_IMAGE_SIZE", "192"))


def rgb_to_lab_tensors(rgb_image: np.ndarray):
    lab_image = color.rgb2lab(rgb_image).astype(np.float32)
    l_channel = (lab_image[..., :1] / 50.0) - 1.0
    ab_channels = np.clip(lab_image[..., 1:] / 128.0, -1.0, 1.0)

    l_tensor = torch.from_numpy(l_channel.transpose(2, 0, 1))
    ab_tensor = torch.from_numpy(ab_channels.transpose(2, 0, 1))
    return l_tensor, ab_tensor


def denormalize_lab(l_tensor: torch.Tensor, ab_tensor: torch.Tensor):
    l_np = l_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    ab_np = ab_tensor.detach().cpu().numpy().transpose(1, 2, 0)

    l_np = (l_np + 1.0) * 50.0
    ab_np = np.clip(ab_np, -1.0, 1.0) * 128.0
    return np.concatenate([l_np, ab_np], axis=-1)


def lab_tensor_to_rgb(l_tensor: torch.Tensor, ab_tensor: torch.Tensor) -> np.ndarray:
    lab_image = denormalize_lab(l_tensor, ab_tensor)
    rgb_image = color.lab2rgb(lab_image)
    return np.clip(rgb_image, 0.0, 1.0)


def load_rgb_from_bytes(data: bytes, image_size: int = IMAGE_SIZE) -> np.ndarray:
    image = Image.open(io.BytesIO(data)).convert("RGB")
    image = ImageOps.fit(image, (image_size, image_size), method=Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255.0


def load_checkpoint_into_model(model: ResNet18Colorizer, checkpoint_path: Path, device: torch.device):
    raw = torch.load(checkpoint_path, map_location=device)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        model.load_state_dict(raw["model_state_dict"])
    else:
        model.load_state_dict(raw)


def build_model(project_root: Path, device: torch.device) -> ResNet18Colorizer:
    checkpoints = project_root / "artifacts" / "checkpoints"
    local_resnet = checkpoints / "resnet18_backbone_pretrained.pth"
    best_weights = checkpoints / "best_colorizer.pt"

    model = ResNet18Colorizer(
        pretrained=True,
        local_weights_path=str(local_resnet) if local_resnet.exists() else None,
    ).to(device)

    if not best_weights.exists():
        raise FileNotFoundError(
            f"Trained weights not found: {best_weights}. Train the model in the notebook first."
        )
    load_checkpoint_into_model(model, best_weights, device)
    model.eval()
    return model


@torch.inference_mode()
def colorize_bytes(model: ResNet18Colorizer, data: bytes, device: torch.device) -> bytes:
    rgb = load_rgb_from_bytes(data)
    l_tensor, _ = rgb_to_lab_tensors(rgb)
    pred_ab = model(l_tensor.unsqueeze(0).to(device)).cpu().squeeze(0)
    pred_rgb = lab_tensor_to_rgb(l_tensor, pred_ab)
    pred_rgb_uint8 = (pred_rgb * 255.0).astype(np.uint8)
    out = Image.fromarray(pred_rgb_uint8)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()
