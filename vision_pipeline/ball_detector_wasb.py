"""
3-Frame Temporal Soccer Ball Detector using WASB-SBDT (nttcom/WASB-SBDT, BMVC 2023).

Guards enforced:
  - Guard 2A: Reads video strictly sequentially using a `collections.deque(maxlen=3)` ring buffer
    (ZERO `cap.set` backward seeks!).
  - Guard 2B: Enforces `load_state_dict(..., strict=True)` (zero missing or unexpected keys) when
    loading `wasb_soccer_best.pth.tar` before exporting to OpenVINO IR (`[1, 9, 288, 512]` -> `[1, 3, 288, 512]`).
  - Also provides `load_external_ball_json` for `--ball-json` precomputed imports.
"""

from __future__ import annotations

from collections import deque
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from vision_pipeline.ball_physics_engine import compute_pitch_top_profile

logger = logging.getLogger("vision_pipeline.ball_detector_wasb")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
WASB_SOCCER_GDRIVE_ID = "1pg0MpMtKZ6ziYEr4oyfKYPOO3hjLw94l"
BN_MOMENTUM = 0.1

# Exact nttcom/WASB-SBDT `src/configs/model/wasb.yaml` architecture config
WASB_HRNET_CFG: Dict[str, Any] = {
    "frames_in": 3,
    "frames_out": 3,
    "inp_height": 288,
    "inp_width": 512,
    "out_height": 288,
    "out_width": 512,
    "out_scales": [0],
    "MODEL": {
        "EXTRA": {
            "FINAL_CONV_KERNEL": 1,
            "PRETRAINED_LAYERS": ["*"],
            "STEM": {"INPLANES": 64, "STRIDES": [1, 1]},
            "STAGE1": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 1,
                "BLOCK": "BOTTLENECK",
                "NUM_BLOCKS": [1],
                "NUM_CHANNELS": [32],
                "FUSE_METHOD": "SUM",
            },
            "STAGE2": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 2,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [2, 2],
                "NUM_CHANNELS": [16, 32],
                "FUSE_METHOD": "SUM",
            },
            "STAGE3": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 3,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [2, 2, 2],
                "NUM_CHANNELS": [16, 32, 64],
                "FUSE_METHOD": "SUM",
            },
            "STAGE4": {
                "NUM_MODULES": 1,
                "NUM_BRANCHES": 4,
                "BLOCK": "BASIC",
                "NUM_BLOCKS": [2, 2, 2, 2],
                "NUM_CHANNELS": [16, 32, 64, 128],
                "FUSE_METHOD": "SUM",
            },
            "DECONV": {"NUM_DECONVS": 0, "KERNEL_SIZE": [], "NUM_BASIC_BLOCKS": 2},
        },
        "INIT_WEIGHTS": False,
    },
}


def _conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None):
        super().__init__()
        self.conv1 = _conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.relu(out + residual)
        return out


class _Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            residual = self.downsample(x)
        out = self.relu(out + residual)
        return out


class _HighResolutionModule(nn.Module):
    def __init__(
        self,
        num_branches: int,
        block: type,
        num_blocks: List[int],
        num_inchannels: List[int],
        num_channels: List[int],
        fuse_method: str,
        multi_scale_output: bool = True,
    ):
        super().__init__()
        self.num_inchannels = list(num_inchannels)
        self.fuse_method = fuse_method
        self.num_branches = num_branches
        self.multi_scale_output = multi_scale_output
        self.branches = self._make_branches(num_branches, block, num_blocks, num_channels)
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(True)

    def _make_one_branch(self, branch_index: int, block: type, num_blocks: List[int], num_channels: List[int], stride: int = 1):
        downsample = None
        if stride != 1 or self.num_inchannels[branch_index] != num_channels[branch_index] * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.num_inchannels[branch_index],
                    num_channels[branch_index] * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(num_channels[branch_index] * block.expansion, momentum=BN_MOMENTUM),
            )
        layers = [block(self.num_inchannels[branch_index], num_channels[branch_index], stride, downsample)]
        self.num_inchannels[branch_index] = num_channels[branch_index] * block.expansion
        for _ in range(1, num_blocks[branch_index]):
            layers.append(block(self.num_inchannels[branch_index], num_channels[branch_index]))
        return nn.Sequential(*layers)

    def _make_branches(self, num_branches: int, block: type, num_blocks: List[int], num_channels: List[int]):
        return nn.ModuleList([self._make_one_branch(i, block, num_blocks, num_channels) for i in range(num_branches)])

    def _make_fuse_layers(self):
        if self.num_branches == 1:
            return None
        fuse_layers = []
        for i in range(self.num_branches if self.multi_scale_output else 1):
            fuse_layer = []
            for j in range(self.num_branches):
                if j > i:
                    fuse_layer.append(
                        nn.Sequential(
                            nn.Conv2d(self.num_inchannels[j], self.num_inchannels[i], 1, 1, 0, bias=False),
                            nn.BatchNorm2d(self.num_inchannels[i]),
                            nn.Upsample(scale_factor=2 ** (j - i), mode="nearest"),
                        )
                    )
                elif j == i:
                    fuse_layer.append(None)
                else:
                    conv3x3s = []
                    for k in range(i - j):
                        if k == i - j - 1:
                            out_c = self.num_inchannels[i]
                            conv3x3s.append(
                                nn.Sequential(
                                    nn.Conv2d(self.num_inchannels[j], out_c, 3, 2, 1, bias=False),
                                    nn.BatchNorm2d(out_c),
                                )
                            )
                        else:
                            out_c = self.num_inchannels[j]
                            conv3x3s.append(
                                nn.Sequential(
                                    nn.Conv2d(self.num_inchannels[j], out_c, 3, 2, 1, bias=False),
                                    nn.BatchNorm2d(out_c),
                                    nn.ReLU(True),
                                )
                            )
                    fuse_layer.append(nn.Sequential(*conv3x3s))
            fuse_layers.append(nn.ModuleList(fuse_layer))
        return nn.ModuleList(fuse_layers)

    def get_num_inchannels(self) -> List[int]:
        return self.num_inchannels

    def forward(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        if self.num_branches == 1:
            return [self.branches[0](x[0])]
        for i in range(self.num_branches):
            x[i] = self.branches[i](x[i])
        x_fuse = []
        assert self.fuse_layers is not None
        for i in range(len(self.fuse_layers)):
            y = x[0] if i == 0 else self.fuse_layers[i][0](x[0])
            for j in range(1, self.num_branches):
                y = (y + x[j]) if i == j else (y + self.fuse_layers[i][j](x[j]))
            x_fuse.append(self.relu(y))
        return x_fuse


_BLOCKS = {"BASIC": _BasicBlock, "BOTTLENECK": _Bottleneck}


class WASBHRNet(nn.Module):
    """Exact HRNet backbone matching `nttcom/WASB-SBDT` `wasb_soccer_best.pth.tar` (`strict=True`)."""

    def __init__(self, cfg: Dict[str, Any] = WASB_HRNET_CFG):
        super().__init__()
        self._frames_in = cfg["frames_in"]
        self._frames_out = cfg["frames_out"]
        self._out_scales = cfg["out_scales"]
        extra = cfg["MODEL"]["EXTRA"]
        stem_strides = extra["STEM"]["STRIDES"]
        stem_inplanes = extra["STEM"]["INPLANES"]

        self.conv1 = nn.Conv2d(3 * self._frames_in, stem_inplanes, kernel_size=3, stride=stem_strides[0], padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(stem_inplanes, momentum=BN_MOMENTUM)
        self.conv2 = nn.Conv2d(stem_inplanes, stem_inplanes, kernel_size=3, stride=stem_strides[1], padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(stem_inplanes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)

        s1 = extra["STAGE1"]
        b1 = _BLOCKS[s1["BLOCK"]]
        c1 = s1["NUM_CHANNELS"][0]
        self.layer1 = self._make_layer(b1, stem_inplanes, c1, s1["NUM_BLOCKS"][0])
        stage1_out = b1.expansion * c1

        self.stage2_cfg = extra["STAGE2"]
        b2 = _BLOCKS[self.stage2_cfg["BLOCK"]]
        c2 = [c * b2.expansion for c in self.stage2_cfg["NUM_CHANNELS"]]
        self.transition1 = self._make_transition_layer([stage1_out], c2)
        self.stage2, pre_c = self._make_stage(self.stage2_cfg, c2)

        self.stage3_cfg = extra["STAGE3"]
        b3 = _BLOCKS[self.stage3_cfg["BLOCK"]]
        c3 = [c * b3.expansion for c in self.stage3_cfg["NUM_CHANNELS"]]
        self.transition2 = self._make_transition_layer(pre_c, c3)
        self.stage3, pre_c = self._make_stage(self.stage3_cfg, c3)

        self.stage4_cfg = extra["STAGE4"]
        b4 = _BLOCKS[self.stage4_cfg["BLOCK"]]
        c4 = [c * b4.expansion for c in self.stage4_cfg["NUM_CHANNELS"]]
        self.transition3 = self._make_transition_layer(pre_c, c4)
        self.stage4, pre_c = self._make_stage(self.stage4_cfg, c4, multi_scale_output=True)

        self.num_deconvs = extra["DECONV"]["NUM_DECONVS"]
        self.deconv_layers = nn.ModuleList([])
        k_final = extra["FINAL_CONV_KERNEL"]
        self.final_layers = nn.ModuleList(
            [nn.Conv2d(in_channels=pre_c[scale], out_channels=self._frames_out, kernel_size=k_final) for scale in self._out_scales]
        )

    def _make_layer(self, block: type, inplanes: int, planes: int, blocks: int, stride: int = 1):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=BN_MOMENTUM),
            )
        layers = [block(inplanes, planes, stride, downsample)]
        inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(inplanes, planes))
        return nn.Sequential(*layers)

    def _make_transition_layer(self, pre_c: List[int], cur_c: List[int]):
        num_cur, num_pre = len(cur_c), len(pre_c)
        layers = []
        for i in range(num_cur):
            if i < num_pre:
                if cur_c[i] != pre_c[i]:
                    layers.append(
                        nn.Sequential(
                            nn.Conv2d(pre_c[i], cur_c[i], 3, 1, 1, bias=False),
                            nn.BatchNorm2d(cur_c[i], momentum=BN_MOMENTUM),
                            nn.ReLU(inplace=True),
                        )
                    )
                else:
                    layers.append(None)
            else:
                conv3x3s = []
                for j in range(i + 1 - num_pre):
                    inc = pre_c[-1]
                    outc = cur_c[i] if j == i - num_pre else inc
                    conv3x3s.append(
                        nn.Sequential(
                            nn.Conv2d(inc, outc, 3, 2, 1, bias=False),
                            nn.BatchNorm2d(outc, momentum=BN_MOMENTUM),
                            nn.ReLU(inplace=True),
                        )
                    )
                layers.append(nn.Sequential(*conv3x3s))
        return nn.ModuleList(layers)

    def _make_stage(self, cfg: Dict[str, Any], inchannels: List[int], multi_scale_output: bool = True):
        block = _BLOCKS[cfg["BLOCK"]]
        modules = []
        cur_in = list(inchannels)
        for i in range(cfg["NUM_MODULES"]):
            reset_mso = multi_scale_output or (i != cfg["NUM_MODULES"] - 1)
            mod = _HighResolutionModule(
                cfg["NUM_BRANCHES"],
                block,
                cfg["NUM_BLOCKS"],
                cur_in,
                cfg["NUM_CHANNELS"],
                cfg["FUSE_METHOD"],
                reset_mso,
            )
            modules.append(mod)
            cur_in = mod.get_num_inchannels()
        return nn.Sequential(*modules), cur_in

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.layer1(x)

        x_list = [self.transition1[i](x) if self.transition1[i] is not None else x for i in range(self.stage2_cfg["NUM_BRANCHES"])]
        y_list = self.stage2(x_list)

        x_list = [
            self.transition2[i](y_list[-1]) if self.transition2[i] is not None else y_list[i]
            for i in range(self.stage3_cfg["NUM_BRANCHES"])
        ]
        y_list = self.stage3(x_list)

        x_list = [
            self.transition3[i](y_list[-1]) if self.transition3[i] is not None else y_list[i]
            for i in range(self.stage4_cfg["NUM_BRANCHES"])
        ]
        y_list = self.stage4(x_list)

        # Output scale 0 sigmoid heatmaps: shape (B, 3, 288, 512)
        logits = self.final_layers[0](y_list[0])
        return torch.sigmoid(logits)


def ensure_wasb_openvino(models_dir: Path = DEFAULT_MODELS_DIR) -> Tuple[Path, Optional[Path]]:
    """
    Ensures `wasb_soccer_best.pth.tar` is downloaded, verified with `strict=True` (Guard 2),
    and exported to OpenVINO IR (`models/wasb_soccer_openvino_model/wasb_soccer.xml`).
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / "wasb_soccer_best.pth.tar"
    if not ckpt_path.is_file():
        import gdown

        url = f"https://drive.google.com/uc?id={WASB_SOCCER_GDRIVE_ID}"
        logger.info("Downloading wasb_soccer_best.pth.tar from official nttcom/WASB-SBDT...")
        gdown.download(url, str(ckpt_path), quiet=False)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Failed to download WASB soccer weights to {ckpt_path}")

    ov_dir = models_dir / "wasb_soccer_openvino_model"
    ov_xml = ov_dir / "wasb_soccer.xml"
    if not ov_xml.is_file():
        model = WASBHRNet(WASB_HRNET_CFG)
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        # Guard 2: strictly require zero missing / zero unexpected keys!
        model.load_state_dict(sd, strict=True)
        model.eval()
        logger.info("Verified wasb_soccer_best.pth.tar loaded with strict=True (%d tensors)", len(sd))

        try:
            import openvino as ov

            ov_dir.mkdir(parents=True, exist_ok=True)
            dummy = torch.randn(1, 9, 288, 512)
            ov_model = ov.convert_model(model, example_input=dummy, input=ov.PartialShape([1, 9, 288, 512]))
            ov.save_model(ov_model, str(ov_xml))
            logger.info("Exported WASB-SBDT soccer OpenVINO IR -> %s", ov_xml)
        except Exception as exc:
            logger.warning("OpenVINO WASB export failed (%s); will run PyTorch CPU.", exc)
            return ckpt_path, None

    return ckpt_path, ov_xml


def decode_wasb_heatmap_peaks(
    heatmap_2d: np.ndarray,
    orig_w: int,
    orig_h: int,
    conf_thresh: float = 0.12,
    max_peaks: int = 10,
    mask_top: int = 45,
    mask_bottom: int = 880,
    pitch_top_profile: Optional[np.ndarray] = None,
    above_pitch_margin_px: float = 18.0,
    crop_y0: int = 0,
    crop_y1: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Decodes a `(288, 512)` sigmoid probability heatmap into subpixel full-resolution ball
    candidates `{cx, cy, conf, bw, bh, bbox, source}`.
    Supports vertical pitch-band cropping `[crop_y0, crop_y1]` (+53% vertical ball resolution)
    and filters out crowd / scrolling LED ad-board peaks above `pitch_top_y(cx) - above_pitch_margin_px`
    BEFORE truncating to `max_peaks`.
    """
    hm = np.asarray(heatmap_2d, dtype=np.float32)
    hh, ww = hm.shape
    mask = (hm >= float(conf_thresh)).astype(np.uint8)
    if int(np.count_nonzero(mask)) == 0:
        return []

    y_lo = int(crop_y0)
    y_hi = int(crop_y1) if crop_y1 is not None else int(orig_h)
    num_labels, labels = cv2.connectedComponents(mask)
    sx = float(orig_w) / float(ww)
    sy = float(max(1, y_hi - y_lo)) / float(hh)

    peaks: List[Dict[str, Any]] = []
    for lbl in range(1, num_labels):
        ys, xs = np.where(labels == lbl)
        if len(xs) == 0:
            continue
        vals = hm[ys, xs]
        peak_val = float(np.max(vals))
        total_w = float(np.sum(vals)) + 1e-8
        cx_hm = float(np.sum(xs * vals) / total_w)
        cy_hm = float(np.sum(ys * vals) / total_w)

        cx = (cx_hm + 0.5) * sx
        cy = float(y_lo) + (cy_hm + 0.5) * sy
        if cy < float(mask_top) or cy > float(mask_bottom):
            continue
        if pitch_top_profile is not None and len(pitch_top_profile) > 0:
            idx_b = int(round(max(0.0, min(1.0, cx / max(1.0, float(orig_w)))) * (len(pitch_top_profile) - 1)))
            top_y = float(pitch_top_profile[max(0, min(len(pitch_top_profile) - 1, idx_b))])
            if cy < (top_y - float(above_pitch_margin_px)):
                continue
        bw, bh = 14.0, 14.0
        peaks.append({
            "cx": float(cx),
            "cy": float(cy),
            "conf": peak_val,
            "bw": bw,
            "bh": bh,
            "bbox": [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0],
            "source": "wasb3f",
        })

    peaks.sort(key=lambda c: c["conf"], reverse=True)
    return peaks[:max_peaks]


def load_external_ball_json(
    json_path: Path,
    video_w: Optional[int] = None,
    video_h: Optional[int] = None,
    frame_order: Optional[List[int]] = None,
    max_cands_per_frame: int = 8,
) -> Dict[int, List[Dict[str, Any]]]:
    """
    Loads precomputed 3-frame WASB-SBDT / external ball candidates from `--ball-json`.
    Supports both the v10 canonical schema:
      `{"video_fps": 30.0, "frames": {"0": [{"x": 912.4, "y": 410.2, "conf": 0.91}], ...}}`
    and legacy flat dicts:
      `{"0": [{"cx": 912.4, "cy": 410.2, "conf": 0.91}], ...}`

    Also enforces:
      - Auto-rescaling if raw `512x288` heatmap coordinates are detected for a `>= 1000px` video.
      - Nearest `±1`-frame alignment when `frame_order` is strided (e.g. `stride=2`), recovering
        1-frame misses on odd frames and `f=0` (when JSON starts at `f=1`).
    """
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    frames_dict = raw["frames"] if (isinstance(raw, dict) and "frames" in raw and isinstance(raw["frames"], dict)) else raw
    out: Dict[int, List[Dict[str, Any]]] = {}
    all_xs: List[float] = []
    all_ys: List[float] = []
    for k, items in frames_dict.items():
        if not str(k).lstrip("-").isdigit():
            continue
        f_idx = int(k)
        cands = []
        for it in items or []:
            cx = float(it["cx"] if "cx" in it else it["x"])
            cy = float(it["cy"] if "cy" in it else it["y"])
            all_xs.append(cx)
            all_ys.append(cy)
            conf = float(it.get("conf", 0.5))
            bbox = list(it["bbox"]) if "bbox" in it else [cx - 7.0, cy - 7.0, cx + 7.0, cy + 7.0]
            cands.append({
                "cx": cx,
                "cy": cy,
                "conf": conf,
                "bw": float(bbox[2] - bbox[0]),
                "bh": float(bbox[3] - bbox[1]),
                "bbox": bbox,
                "source": str(it.get("source", "wasb_json")),
            })
        out[f_idx] = cands

    # Auto-rescale guard: detect unscaled 512x288 heatmap coords and rescale to (video_w, video_h)
    if (
        video_w is not None
        and video_h is not None
        and video_w >= 1000
        and video_h >= 600
        and len(all_xs) >= 5
        and max(all_xs) <= 520.0
        and max(all_ys) <= 296.0
    ):
        sx = float(video_w) / 512.0
        sy = float(video_h) / 288.0
        logger.warning(
            "Detected unscaled 512x288 coordinates in %s (max=%.1fx%.1f) -> rescaling by (%.3f, %.3f) to %dx%d",
            json_path, max(all_xs), max(all_ys), sx, sy, video_w, video_h,
        )
        for cands in out.values():
            for c in cands:
                c["cx"] *= sx
                c["cy"] *= sy
                c["bbox"] = [c["cx"] - 7.0, c["cy"] - 7.0, c["cx"] + 7.0, c["cy"] + 7.0]
                c["bw"] = 14.0
                c["bh"] = 14.0

    # Nearest +-1 frame fallback alignment for strided pipelines (only when target frame has no detections,
    # e.g. f=0 when JSON starts at f=1 or isolated 1-frame dropouts — never pollutes exact-frame detections!)
    if frame_order is not None:
        aligned: Dict[int, List[Dict[str, Any]]] = {}
        for f in frame_order:
            fi = int(f)
            exact = out.get(fi, [])
            if exact:
                aligned[fi] = [dict(c) for c in exact[:max_cands_per_frame]]
                continue
            merged: List[Dict[str, Any]] = []
            for nf in (fi - 1, fi + 1):
                for nc in out.get(nf, []):
                    if any(((nc["cx"] - mc["cx"]) ** 2 + (nc["cy"] - mc["cy"]) ** 2) ** 0.5 <= 16.0 for mc in merged):
                        continue
                    nc_copy = dict(nc)
                    nc_copy["conf"] = float(nc["conf"]) * 0.95
                    merged.append(nc_copy)
            merged.sort(key=lambda d: float(d.get("conf", 0.0)), reverse=True)
            aligned[fi] = merged[:max_cands_per_frame]
        return aligned

    return out


class WASBBallDetector:
    """
    3-Frame temporal soccer ball detector powered by `wasb_soccer_best.pth.tar` on OpenVINO CPU.
    Guard 2: strictly sequential reading via `collections.deque(maxlen=3)` (ZERO `cap.set` seeks!).
    """

    def __init__(
        self,
        models_dir: Path = DEFAULT_MODELS_DIR,
        conf_thresh: float = 0.12,
        max_peaks: int = 10,
    ):
        self.models_dir = Path(models_dir)
        self.conf_thresh = float(conf_thresh)
        self.max_peaks = int(max_peaks)
        self.inp_w = 512
        self.inp_h = 288
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

        self.ckpt_path, self.ov_xml = ensure_wasb_openvino(self.models_dir)
        self.model_path = str(self.ov_xml if (self.ov_xml and self.ov_xml.is_file()) else self.ckpt_path)
        self._ov_req = None
        self._torch_model = None

        if self.ov_xml is not None and self.ov_xml.is_file():
            import openvino as ov

            core = ov.Core()
            compiled = core.compile_model(str(self.ov_xml), "CPU")
            self._ov_req = compiled.create_infer_request()
            self.backend_name = "openvino"
            logger.info("WASB-SBDT 3-frame ball detector initialized on OpenVINO CPU (%s)", self.ov_xml.name)
        else:
            model = WASBHRNet(WASB_HRNET_CFG)
            ckpt = torch.load(str(self.ckpt_path), map_location="cpu", weights_only=False)
            sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
            model.load_state_dict(sd, strict=True)
            model.eval()
            self._torch_model = model
            self.backend_name = "pytorch"
            logger.info("WASB-SBDT 3-frame ball detector initialized on PyTorch CPU (%s)", self.ckpt_path.name)

    def _prep_frame(self, frame_bgr: np.ndarray, crop_y0: int = 0, crop_y1: Optional[int] = None) -> np.ndarray:
        y0 = max(0, int(crop_y0))
        y1 = min(frame_bgr.shape[0], int(crop_y1)) if crop_y1 is not None else frame_bgr.shape[0]
        work = frame_bgr[y0:y1, :] if y1 > y0 + 16 else frame_bgr
        resized = cv2.resize(work, (self.inp_w, self.inp_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))
        return (chw - self.mean) / self.std

    def infer_triplet(self, prep_f0: np.ndarray, prep_f1: np.ndarray, prep_f2: np.ndarray) -> np.ndarray:
        """Runs WASB on 3 consecutive normalized frames -> returns `(3, 288, 512)` probability heatmaps."""
        stacked = np.concatenate([prep_f0, prep_f1, prep_f2], axis=0)[None, ...].astype(np.float32)
        if self._ov_req is not None:
            out = self._ov_req.infer({0: stacked})
            return list(out.values())[0][0]
        assert self._torch_model is not None
        with torch.no_grad():
            return self._torch_model(torch.from_numpy(stacked)).cpu().numpy()[0]

    def extract_ball_candidates_clip(
        self,
        video_path: str,
        frame_order: List[int],
        player_data_by_frame: Dict[int, Any],
        cum_pan: Dict[int, Tuple[float, float]],
        stride: int = 2,
        mask_top: int = 45,
        mask_bottom: int = 880,
        **kwargs: Any,
    ) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[int, Optional[np.ndarray]], Dict[str, Any]]:
        """
        Guard 2 compliant strictly sequential video pass using `collections.deque(maxlen=3)`
        (ZERO `cap.set` backward seeks!). Evaluates 3 consecutive frames `(f-1, f, f+1)` for
        every target `f` in `frame_order`, outputting full-res ball candidates + pitch top profiles.
        """
        if not frame_order:
            return {}, {}, {"wasb_triplets": 0, "w_img": 1920, "h_img": 1040, "backend": self.backend_name}

        target_set: Set[int] = set(int(f) for f in frame_order)
        throw_in_frames: Set[int] = set(int(f) for f in (kwargs.get("throw_in_frames") or ()))
        max_target_f = max(target_set)

        cap = cv2.VideoCapture(video_path)
        w_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
        h_img = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1040
        # Dynamic pitch vertical band: excludes crowd & player chrome -> +53% vertical ball resolution!
        crop_y0 = max(int(mask_top), int(round(0.16 * h_img)))
        crop_y1 = min(int(mask_bottom), int(round(0.84 * h_img)))

        raw_candidates: Dict[int, List[Dict[str, Any]]] = {}
        pitch_top_profiles: Dict[int, Optional[np.ndarray]] = {}
        cached_top_profile: Optional[np.ndarray] = None

        # Strictly sequential 3-frame ring buffer: stores `(f_idx, prep_chw)`
        ring: deque = deque(maxlen=3)
        triplets_run = 0
        f_cur = 0
        profile_counter = 0

        while f_cur <= max_target_f + 1:
            ok, frame = cap.read()
            if not ok:
                break

            if f_cur in target_set:
                if cached_top_profile is None or (profile_counter % 8 == 0):
                    cached_top_profile = compute_pitch_top_profile(frame, mask_top=mask_top, mask_bottom=mask_bottom)
                pitch_top_profiles[f_cur] = cached_top_profile
                profile_counter += 1

            prep = self._prep_frame(frame, crop_y0=crop_y0, crop_y1=crop_y1)
            ring.append((f_cur, prep))

            # Handle boundary frame 0 once frame 1 arrives: triplet (0, 0, 1) -> decode channel 1
            if f_cur == 1 and 0 in target_set and 0 not in raw_candidates and len(ring) >= 2:
                hms = self.infer_triplet(ring[0][1], ring[0][1], ring[1][1])
                margin_0 = 95.0 if 0 in throw_in_frames else 18.0
                raw_candidates[0] = decode_wasb_heatmap_peaks(
                    hms[1], w_img, h_img, self.conf_thresh, self.max_peaks, mask_top, mask_bottom,
                    pitch_top_profile=pitch_top_profiles.get(0, cached_top_profile),
                    above_pitch_margin_px=margin_0,
                    crop_y0=crop_y0, crop_y1=crop_y1,
                )
                triplets_run += 1

            # Standard centered 3-frame triplet `(f-1, f, f+1)` -> decode center channel 1
            if len(ring) == 3:
                center_f = ring[1][0]
                if center_f in target_set and center_f not in raw_candidates:
                    hms = self.infer_triplet(ring[0][1], ring[1][1], ring[2][1])
                    margin_c = 95.0 if center_f in throw_in_frames else 18.0
                    raw_candidates[center_f] = decode_wasb_heatmap_peaks(
                        hms[1], w_img, h_img, self.conf_thresh, self.max_peaks, mask_top, mask_bottom,
                        pitch_top_profile=pitch_top_profiles.get(center_f, cached_top_profile),
                        above_pitch_margin_px=margin_c,
                        crop_y0=crop_y0, crop_y1=crop_y1,
                    )
                    triplets_run += 1

            f_cur += 1

        # Handle final target frame if clip ended right on `max_target_f`
        if max_target_f in target_set and max_target_f not in raw_candidates and len(ring) >= 2:
            hms = self.infer_triplet(ring[-2][1], ring[-1][1], ring[-1][1])
            margin_e = 95.0 if max_target_f in throw_in_frames else 18.0
            raw_candidates[max_target_f] = decode_wasb_heatmap_peaks(
                hms[1], w_img, h_img, self.conf_thresh, self.max_peaks, mask_top, mask_bottom,
                pitch_top_profile=pitch_top_profiles.get(max_target_f, cached_top_profile),
                above_pitch_margin_px=margin_e,
                crop_y0=crop_y0, crop_y1=crop_y1,
            )
            triplets_run += 1

        cap.release()
        return raw_candidates, pitch_top_profiles, {
            "wasb_triplets": triplets_run,
            "roi320_hits": 0,
            "full_searches": triplets_run,
            "hand_crops": 0,
            "w_img": w_img,
            "h_img": h_img,
            "backend": f"wasb_{self.backend_name}",
        }
