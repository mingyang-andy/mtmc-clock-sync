#!/usr/bin/env python3
"""Validate a CityFlowV2 S06 prediction and optionally package it for Track 1.

This utility checks the format used in this study. It does not run the ROI
filter, access an evaluation server, or compute scores. The input stays intact.

Examples:
    python pack_s06.py results/track1.txt --check-only
    python pack_s06.py results/track1.txt -o export/track1.zip
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import zipfile


# S06 cam_framenum and the image sizes of the six supplied ROI masks.
HEIGHT = {41: 960, 42: 960, 43: 960, 44: 960, 45: 720, 46: 720}
WIDTH, LAST_FRAME = 1280, 2000
MEMBER = "track1.txt"
ROW = re.compile(rb"-?[0-9]+(?: +-?[0-9]+){8}")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def validate(raw):
    """Validate the original bytes, retaining partially visible boxes."""
    if not raw:
        raise ValueError("Empty prediction file.")
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw:
        raise ValueError("Expected plain text with LF endings and no byte-order mark.")
    seen = set()
    cameras = defaultdict(set)
    partial = 0
    lines = (raw[:-1] if raw.endswith(b"\n") else raw).split(b"\n")
    for line_num, line in enumerate(lines, 1):
        if not ROW.fullmatch(line):
            raise ValueError(f"Line {line_num}: expected nine space-separated integers.")
        cam, gid, frame, x, y, w, h, xworld, yworld = map(int, line.split())
        if cam not in HEIGHT:
            raise ValueError(f"Line {line_num}: camera must be in 41..46.")
        if not 1 <= frame <= LAST_FRAME:
            raise ValueError(f"Line {line_num}: frame must be in 1..2000.")
        if gid <= 0:
            raise ValueError(f"Line {line_num}: global ID must be positive.")
        if (xworld, yworld) != (-1, -1):
            raise ValueError(f"Line {line_num}: the two world fields must be -1 -1.")
        if w <= 0 or h <= 0:
            raise ValueError(f"Line {line_num}: width and height must be positive.")
        if x >= WIDTH or y >= HEIGHT[cam] or x + w <= 0 or y + h <= 0:
            raise ValueError(f"Line {line_num}: box lies entirely outside the image.")
        # The original output adjustment can extend a box beyond an image edge.
        # Clipping it here would change its IoU and potentially the score.
        if x < 0 or y < 0 or x + w > WIDTH or y + h > HEIGHT[cam]:
            partial += 1
        key = cam, gid, frame
        if key in seen:
            raise ValueError(f"Line {line_num}: duplicate camera, global ID and frame.")
        seen.add(key)
        cameras[gid].add(cam)
    singles = sum(len(group) < 2 for group in cameras.values())
    if singles:
        raise ValueError(f"{singles} global IDs have observations in only one camera.")
    return {"rows": len(seen), "global_ids": len(cameras),
            "partly_outside_boxes_preserved": partial, "text_sha256": sha256(raw)}


def package(output, raw, digest):
    """Create an exclusive ZIP with one root member and verify it from disk."""
    if output.name != "track1.zip":
        raise ValueError("Use an output path ending in track1.zip.")
    # Exclusive creation protects earlier exports, including symlink targets.
    # The archive contains no source paths, usernames or local modification times.
    with output.open("xb") as handle:
        with zipfile.ZipFile(handle, "w") as archive:
            info = zipfile.ZipInfo(MEMBER, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(output, "r") as archive:
        if archive.namelist() != [MEMBER]:
            raise ValueError("Archive verification failed: expected only track1.txt at root.")
        readback = archive.read(MEMBER)
    if readback != raw or sha256(readback) != digest:
        raise ValueError("Archive verification failed: prediction bytes or SHA-256 changed.")
    return {"member": MEMBER, "verified": True, "zip_sha256": sha256(output.read_bytes())}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prediction", type=Path, help="S06 prediction text file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Validate without writing files")
    mode.add_argument("-o", "--output", type=Path, default=Path("track1.zip"),
                      help="New track1.zip in an existing directory (default: current directory)")
    parser.add_argument("--expect-sha256", help="Require this SHA-256 for the input text")
    args = parser.parse_args()
    try:
        raw = args.prediction.read_bytes()
        result = validate(raw)
        if args.expect_sha256 is not None and args.expect_sha256.lower() != result["text_sha256"]:
            raise ValueError("Input SHA-256 does not match the requested file.")
        if not args.check_only:
            result.update(package(args.output, raw, result["text_sha256"]))
    except FileExistsError:
        parser.error("Output already exists. Choose a different directory.")
    except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
