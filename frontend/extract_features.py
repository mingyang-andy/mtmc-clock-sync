"""Extract VeRi CLIP-ReID appearance nodes from a scene of MOT tracklets.

Run from the repository root with python -m frontend.extract_features --help.
All inputs are local. The output contains one array per tracklet.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.util
from pathlib import Path

import numpy as np


SPLITS = {"S01": "train", "S03": "train", "S04": "train",
          "S02": "validation", "S05": "validation"}
WEIGHT_SHA256 = "71f6f2723be4d563f1df201133daa53f57bee2a67266486559d5ce453a60f805"
VISUAL_SHA256 = "31990f19a71d646b9d807d95f0a0398ddeebef985b1207e8c4cf8c6b735e59ad"


def load_visual(repo, checkpoint, device):
    """Load only the official visual branch. Verify inputs before importing source."""
    import torch

    source = repo / "model" / "clip" / "model.py"
    if hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != VISUAL_SHA256:
        raise ValueError("Unexpected CLIP-ReID visual implementation. See frontend/README.md.")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != WEIGHT_SHA256:
        raise ValueError("Expected the standard VeRi ViT-B/16 checkpoint. See frontend/README.md.")
    spec = importlib.util.spec_from_file_location("_clip_reid_visual", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {source}")
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    branch = {name.removeprefix("module.").removeprefix("image_encoder."): tensor
              for name, tensor in weights.items()
              if name.removeprefix("module.").startswith("image_encoder.")}
    visual = official.VisionTransformer(
        h_resolution=16, w_resolution=16, patch_size=16, stride_size=16,
        width=768, layers=12, heads=12, output_dim=512,
    )
    visual.load_state_dict(branch, strict=True)
    return visual.float().requires_grad_(False).eval().to(device)


def make_encoder(visual, device):
    """Preserve the common preprocessing and normalization used for cached descriptors."""
    import torch
    import torchvision.transforms as T

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    preprocess = T.Compose([
        T.Resize((256, 256), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
        T.ToTensor(), T.Normalize(mean, std),
    ])
    scale = torch.tensor(std, device=device).view(1, 3, 1, 1) / 0.5
    bias = (torch.tensor(mean, device=device).view(1, 3, 1, 1) - 0.5) / 0.5

    @torch.inference_mode()
    def encode(crops):
        batch = torch.stack([preprocess(crop) for crop in crops]).to(device)
        # Translate ImageNet-normalized crops to CLIP-ReID's mean and std of 0.5.
        _, hidden, projected = visual(batch * scale + bias, None)
        feat = torch.cat([hidden[:, 0], projected[:, 0]], dim=1).float()
        nodes = torch.nn.functional.normalize(feat, dim=1).cpu().numpy()
        norms = np.linalg.norm(nodes, axis=1, keepdims=True)
        if nodes.shape != (len(crops), 1280) or not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Invalid CLIP-ReID features.")
        return (nodes / (norms + 1e-12)).astype(np.float32)

    return encode


def read_frame(video, frame):
    import cv2
    from PIL import Image

    if frame < 1:
        raise ValueError("Tracklet frames must be one-based.")
    capture = cv2.VideoCapture(str(video))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
        ok, bgr = capture.read()
        if not ok or bgr is None:
            raise ValueError(f"Could not read frame {frame} in {video}")
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()


def extract_camera(name, video, results, encode):
    """Collect each requested video frame once and encode one tracklet at a time."""
    from semantic_vehicle.tools.association_module import (
        build_tracklets, crop_from_frame, load_mot_results, sample_observations,
    )

    requests = defaultdict(list)
    crops = {}
    for tracklet in build_tracklets(name, load_mot_results(results)):
        key = f"{tracklet.camera}|{tracklet.local_track_id}"
        chosen = sample_observations(tracklet, 8, "uniform")
        crops[key] = [None] * len(chosen)
        for idx, observation in enumerate(chosen):
            requests[observation.frame].append((key, idx, observation.tlbr))
    for frame in sorted(requests):
        image = read_frame(video, frame)
        for key, idx, tlbr in requests[frame]:
            crops[key][idx] = crop_from_frame(image, tlbr)
    return {key: encode(images) for key, images in crops.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=sorted(SPLITS), required=True)
    parser.add_argument("--cityflow-root", type=Path, default=Path("dataset/CityFlow"))
    parser.add_argument("--tracking-root", type=Path, required=True)
    parser.add_argument("--clip-reid-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda:0")
    args = parser.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("--output must specify a new .npz file.")
    split = SPLITS[args.scene]
    folder = args.cityflow_root / split / args.scene
    cameras = sorted(p.name for p in folder.glob("c[0-9][0-9][0-9]") if p.is_dir())
    if not cameras:
        parser.error(f"No cameras found under {folder}")
    inputs = []
    for camera in cameras:
        name = f"{split}/{args.scene}/{camera}"
        video = args.cityflow_root / name / "vdo.avi"
        results = args.tracking_root / name / "yolo_bytetrack" / "results.txt"
        for path in (video, results):
            if not path.is_file():
                parser.error(f"Missing input {path}")
        inputs.append((name, video, results))

    import torch
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    encode = make_encoder(load_visual(args.clip_reid_repo, args.checkpoint, device), device)
    scene_nodes = {}
    for name, video, results in inputs:
        nodes = extract_camera(name, video, results, encode)
        print(f"{name}  {len(nodes)} tracklets", flush=True)
        scene_nodes.update(nodes)
    if not scene_nodes:
        parser.error("No tracklets. Check the MOT files and confidence column.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **scene_nodes)
    print(f"Saved {len(scene_nodes)} tracklets to {args.output}")


if __name__ == "__main__":
    main()
