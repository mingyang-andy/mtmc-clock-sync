"""Round-trip a small fictional scene without benchmark files or neural models."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


class PipelineTest(unittest.TestCase):
    def test_association_without_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dataset = root / "dataset/CityFlow"
            for name, text in (("cam_timestamp", "c001 0\nc002 0\n"),
                               ("cam_framenum", "c001 110\nc002 110\n")):
                (dataset / name).mkdir(parents=True)
                (dataset / name / "S01.txt").write_text(text)
            features = {}
            for camera, delay in (("c001", 0), ("c002", 30)):
                key = f"train/S01/{camera}"
                folder = dataset / key
                folder.mkdir(parents=True)
                # Project east and north at four pixels per metre near latitude 0.
                (folder / "calibration.txt").write_text(
                    "Homography matrix: 0 445280 0;445280 0 0;0 0 1\n")
                Image.new("L", (400, 420), 255).save(folder / "roi.jpg")
                tracks = root / "tracks" / key / "yolo_bytetrack"
                tracks.mkdir(parents=True)
                rows = []
                for i in range(3):
                    features[f"{key}|{i+1}"] = np.eye(3)[i]
                    for step in range(31):
                        rows.append(f"{step+10+delay},{i+1},{60+4*step},{80+90*i},40,40,0.95")
                (tracks / "results.txt").write_text("\n".join(rows))
            (root / "features").mkdir()
            np.savez(root / "features/S01.npz", **features)
            entry = Path(__file__).resolve().parents[1] / "run.py"
            subprocess.run([sys.executable, "-B", str(entry), "--scenes", "S01",
                            "--methods", "base", "ours", "verified"], cwd=root, check=True)
            out = root / "outputs/S01"
            timing = json.loads((out / "timing.json").read_text())
            self.assertAlmostEqual(timing["windows"][0]["c001-c002"], -3.0)
            flags = json.loads((out / "verification.json").read_text())
            self.assertFalse(any(c["keep"] for c in flags.values()))
            result = np.loadtxt(out / "ours.txt", dtype=int)
            self.assertEqual(result.shape, (186, 9))
            self.assertEqual(len(set(result[:, 1])), 3)
            for gid in set(result[:, 1]):
                self.assertEqual(set(result[result[:, 1] == gid, 0]), {1, 2})


if __name__ == "__main__":
    unittest.main()
