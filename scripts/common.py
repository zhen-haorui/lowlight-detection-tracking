#!/usr/bin/env python3
"""Shared utilities: DCE-Net re-implementation, preprocessing, class mapping.

DCE-Net architecture is re-implemented from the Zero-DCE paper
(Guo et al., CVPR 2020), identical to ../zero-dce-benchmark. Only the
official pretrained weights are loaded (weights_only=True); no code from
the official repository is executed.
"""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
ZERO_DCE_WEIGHTS_URL = (
    "https://raw.githubusercontent.com/Li-Chongyi/Zero-DCE/"
    "e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd/"
    "Zero-DCE_code/snapshots/Epoch99.pth"
)
YOLO11N_SHA256 = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
ZERO_DCE_SHA256 = "a4395acb874f320375d9704997cef874eaaaaa26a1777ceb29a92b70f74c3612"

# ExDark class names -> COCO class ID in YOLO11 pretrained.
EXDARK_TO_COCO = {
    "Bicycle": 1,    # bicycle
    "Boat": 8,       # boat
    "Bottle": 39,    # bottle
    "Bus": 5,        # bus
    "Car": 2,        # car
    "Cat": 15,       # cat
    "Chair": 56,     # chair
    "Cup": 41,       # cup
    "Dog": 16,       # dog
    "Motorbike": 3,  # motorcycle
    "People": 0,     # person
    "Table": 60,     # dining table
}


class DCENet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e_conv1 = nn.Conv2d(3, 32, 3, 1, 1)
        self.e_conv2 = nn.Conv2d(32, 32, 3, 1, 1)
        self.e_conv3 = nn.Conv2d(32, 32, 3, 1, 1)
        self.e_conv4 = nn.Conv2d(32, 32, 3, 1, 1)
        self.e_conv5 = nn.Conv2d(64, 32, 3, 1, 1)
        self.e_conv6 = nn.Conv2d(64, 32, 3, 1, 1)
        self.e_conv7 = nn.Conv2d(64, 24, 3, 1, 1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        x_r = torch.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        enhanced = x
        for r in torch.split(x_r, 3, dim=1):
            enhanced = enhanced + r * (torch.pow(enhanced, 2) - enhanced)
        return enhanced


def download(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)


def verify_weights(path: Path, expected_sha256: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Missing model weights: {path}. Run prepare_data.py first.")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"Unexpected SHA256 for model weights {path}: {digest}")
    return digest


def load_zero_dce(weights: Path) -> DCENet:
    download(ZERO_DCE_WEIGHTS_URL, weights)
    verify_weights(weights, ZERO_DCE_SHA256)
    model = DCENet()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)  # strict: keys/shapes must match exactly
    model.eval()
    return model


@torch.no_grad()
def zero_dce_enhance(model: DCENet, img_rgb_uint8: np.ndarray) -> np.ndarray:
    """img: HxWx3 uint8 RGB -> enhanced HxWx3 uint8 RGB."""
    x = torch.from_numpy(
        img_rgb_uint8.transpose(2, 0, 1)[None]).float() / 255.0
    y = model(x)[0].numpy().transpose(1, 2, 0)
    return (np.clip(y, 0, 1) * 255).round().astype(np.uint8)


def gamma_correct(img_rgb_uint8: np.ndarray, gamma: float = 0.4) -> np.ndarray:
    x = img_rgb_uint8.astype(np.float64) / 255.0
    return (np.power(x, gamma) * 255).round().astype(np.uint8)
