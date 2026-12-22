"""Spatial adapter for the official lion-ai/MedImageInsights image encoder."""

from importlib import util
from pathlib import Path
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

def _provide_mup_fallback():
    """The released DaViT imports muP, but its standard configuration does not use it."""
    mup_module = types.ModuleType("mup")
    mup_init = types.ModuleType("mup.init")
    mup_init.normal_ = nn.init.normal_
    mup_init.trunc_normal_ = nn.init.trunc_normal_

    class MuReadout(nn.Linear):
        def __init__(self, in_features, out_features, readout_zero_init=False, **kwargs):
            super().__init__(in_features, out_features, **kwargs)
            if readout_zero_init:
                nn.init.zeros_(self.weight)
                if self.bias is not None:
                    nn.init.zeros_(self.bias)

    mup_module.init = mup_init
    mup_module.MuReadout = MuReadout
    mup_module.set_base_shapes = lambda *args, **kwargs: None
    sys.modules["mup"] = mup_module
    sys.modules["mup.init"] = mup_init


def _load_official_davit(source_dir):
    """Load only the official image-encoder package, avoiding text dependencies."""
    image_encoder_dir = Path(source_dir) / "MedImageInsight" / "ImageEncoder"
    davit_path = image_encoder_dir / "davit_v1.py"
    registry_path = image_encoder_dir / "registry.py"
    if not davit_path.is_file() or not registry_path.is_file():
        raise FileNotFoundError(
            "MedImageInsights encoder source is missing. Expected "
            f"{davit_path}. Clone https://huggingface.co/lion-ai/MedImageInsights "
            f"to {source_dir}."
        )

    _provide_mup_fallback()
    package_name = "_medimageinsights_image_encoder"
    package = types.ModuleType(package_name)
    package.__path__ = [str(image_encoder_dir)]
    sys.modules.setdefault(package_name, package)

    for module_name, module_path in (
        (f"{package_name}.registry", registry_path),
        (f"{package_name}.davit_v1", davit_path),
    ):
        if module_name not in sys.modules:
            spec = util.spec_from_file_location(module_name, module_path)
            module = util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
    return sys.modules[f"{package_name}.davit_v1"]


class MedImageInsightsSpatialBackbone(nn.Module):
    """MedImageInsights DaViT with its final spatial tokens retained for ROI Align."""

    out_channels = 2048

    def __init__(self, source_dir, checkpoint, input_size=480):
        super().__init__()
        official = _load_official_davit(source_dir)
        self.encoder = official.DaViT(
            num_classes=0,
            depths=[1, 1, 9, 1],
            embed_dims=[256, 512, 1024, 2048],
            base_embed_dims=[256, 512, 1024, 2048],
            num_heads=[8, 16, 32, 64],
            base_num_heads=[8, 16, 32, 64],
            num_groups=[8, 16, 32, 64],
            base_num_groups=[8, 16, 32, 64],
            patch_size=[7, 3, 3, 3],
            patch_stride=[4, 2, 2, 2],
            patch_padding=[3, 1, 1, 1],
            patch_prenorm=[False, True, True, True],
            drop_path_rate=0.2,
            img_size=[input_size, input_size],
            window_size=12,
            enable_checkpoint=False,
            standparam=True,
        )
        self.encoder.custom_init_weights(use_original_init=True)
        self.input_size = input_size
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self._load_checkpoint(checkpoint)

    def _load_checkpoint(self, checkpoint):
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing MedImageInsights checkpoint: {checkpoint}. Download "
                "2024.09.27/vision_model/medimageinsigt-v1.0.0.pt from "
                "https://huggingface.co/lion-ai/MedImageInsights."
            )
        encoder_state = {}
        target = self.encoder.state_dict()
        with safe_open(str(checkpoint), framework="pt", device="cpu") as state:
            for source_key in state.keys():
                key = source_key
                if key.startswith("visual."):
                    key = key.removeprefix("visual.")
                elif key.startswith("image_encoder."):
                    key = key.removeprefix("image_encoder.")
                else:
                    continue
                if key in target:
                    value = state.get_tensor(source_key)
                    if target[key].shape == value.shape:
                        encoder_state[key] = value
        if not encoder_state:
            raise ValueError(f"No compatible MedImageInsights image-encoder tensors found in {checkpoint}")
        self.encoder.load_state_dict(encoder_state, strict=False)
        print(f"Loaded {len(encoder_state)} MedImageInsights image-encoder tensors from {checkpoint}")

    def forward(self, x):
        # The anatomy pipeline supplies grayscale [0, 1] tensors. Match the
        # released model's RGB, 480-pixel, ImageNet-normalized preprocessing.
        x = x.repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bicubic", align_corners=False)
        x = (x - self.image_mean) / self.image_std

        spatial_size = (x.shape[-2], x.shape[-1])
        for conv, block in zip(self.encoder.convs, self.encoder.blocks):
            x, spatial_size = conv(x, spatial_size)
            x, spatial_size = block(x, spatial_size)
        batch, tokens, channels = x.shape
        height, width = spatial_size
        if tokens != height * width:
            raise RuntimeError(f"Unexpected MedImageInsights token grid: {tokens} vs {height}x{width}")
        out = x.transpose(1, 2).reshape(batch, channels, height, width).contiguous()
        print(out.shape)
        return out
