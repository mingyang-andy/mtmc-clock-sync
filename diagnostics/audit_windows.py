"""Count closure opportunities and changes of clock reference across windows."""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np


def graph(edges):
    """Only cameras incident to an accepted edge enter a window graph."""
    result = nx.Graph()
    result.add_edges_from(edge.split("-") for edge in edges)
    return result


def triangle_count(g):
    return sum(nx.triangles(g).values()) // 3


def audit(timing):
    counts = []
    changes = 0
    total = 0
    medians = []
    previous = {}
    for index, edges in enumerate(timing["windows"]):
        g = graph(edges)
        counts.append(triangle_count(g))
        current = {}
        for component in nx.connected_components(g):
            offsets = [timing["curves"][cam][index] for cam in component]
            medians.append(float(abs(np.median(offsets))))
            for cam in component:
                current[cam] = component
                if cam in previous:
                    total += 1
                    changes += int(component != previous[cam])
        previous = current

    if sum(counts) != len(timing["triangle_residuals"]):
        raise ValueError("Triangle count disagrees with timing residuals")
    if max(medians, default=0.0) >= 1e-8:
        raise ValueError("Expected zero median correction per connected component")
    return {
        "n_windows": len(counts),
        "n_with_triangle": sum(count > 0 for count in counts),
        "static_triangles": triangle_count(graph(timing["pairs"])),
        "triangles_within_windows": sum(counts),
        "max_absolute_component_median": max(medians, default=None),
        "component_changes": changes,
        "adjacent_window_camera_pairs": total,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"),
                        help="Directory with one timing.json per scene")
    parser.add_argument("--scenes", nargs="+", choices=["S01", "S02", "S03", "S04", "S05"],
                        help="Default: all scenes with timing output")
    args = parser.parse_args()
    scenes = args.scenes or sorted(p.parent.name for p in args.out.glob("S0[1-5]/timing.json"))
    if not scenes:
        parser.error(f"No scene timing files found under {args.out}")
    summary = {}
    for scene in scenes:
        path = args.out / scene / "timing.json"
        if not path.is_file():
            parser.error(f"Missing {path}")
        summary[scene] = audit(json.loads(path.read_text(encoding="utf-8")))
    out = args.out / "audit_windows.json"
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
