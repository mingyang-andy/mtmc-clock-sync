# Optional CLIP-ReID feature extraction

This step builds one appearance archive per scene from local video and MOT
tracklets. It needs no vehicle identity labels. If you already have compatible
tracklet descriptors, skip this step.

## Inputs

- Use the [CityFlowV2 release from the AI City Challenge](https://www.aicitychallenge.org/)
  under the organizers' access terms. Use the same tracklet files for feature
  extraction and association. No detection or tracking is performed here.
- Use the [upstream CLIP-ReID implementation](https://github.com/Syliz517/CLIP-ReID/tree/eb1898b72c882875f478bebfc6d41644eece0a5d)
  and its [ordinary VeRi ViT-B/16 checkpoint](https://drive.google.com/file/d/1RyfHdOBI2pan_wIGSim5-l6cM4S2WN8e/view?usp=share_link).
  Supply both locally. The loader checks the SHA-256 digests of the visual
  source (with LF line endings) and the weights before loading the image encoder.
  The script does not download files or train a model.
- Install NumPy, OpenCV, Pillow, PyTorch and a matching torchvision build.
  For example, the CPU extraction path was checked with Python 3.10,
  PyTorch 2.5.1 and torchvision 0.20.1.

The scene selects the split automatically. S01, S03 and S04 use `train`.
S02 and S05 use `validation`. For each camera, keep the directory structure
shown below.

```text
dataset/CityFlow/train/S01/c001/vdo.avi
tracks/train/S01/c001/yolo_bytetrack/results.txt
```

The MOT file contains comma-separated numeric rows without a header. Its first
seven columns are frame number (starting at one), camera-local track ID,
box left, top, width, height in pixels, and confidence. Extra columns are ignored.

## Extract a scene

Run from the repository root. Replace the local paths with your own.

```sh
python -m frontend.extract_features \
  --scene S01 \
  --cityflow-root dataset/CityFlow \
  --tracking-root tracks \
  --clip-reid-repo /path/to/CLIP-ReID \
  --checkpoint /path/to/clip_reid_veri_vit_b16.pth \
  --output features/S01.npz \
  --device cpu
```

Use `--device cuda:0` for GPU inference. The output must be a new file. Repeat
for each scene you plan to associate.

## Output format

Each key is `<split>/<scene>/<camera>|<local_track_id>`, for example
`train/S01/c001|42`. Each value is a float32 array of shape `(N, 1280)`.
Here `N` is the smaller of eight and the number of observations. We sample
uniformly in chronological order, crop the RGB video at the selected boxes
and resize each crop to 256 × 256 with bilinear interpolation. The visual
branch concatenates the 768-dimensional and 512-dimensional class tokens
before batch normalization. Each row is L2-normalized. Pooling and scene
centering take place during association.

Keep the archives local along with the videos and individual tracklets.
The script holds crops in memory for one camera at a time and writes only
the final feature archive.
