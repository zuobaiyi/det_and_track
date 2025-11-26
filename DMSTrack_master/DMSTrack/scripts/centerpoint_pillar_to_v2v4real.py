#!/usr/bin/env python3
"""Convert nuScenes CenterPoint-Pillar detections into the single-vehicle
V2V4Real layout expected by DMSTrack when running with positional features only.

Inputs
------
* A folder that contains per-scene detection text files exported from
  AB3DMOT's nuScenes preprocessing pipeline (e.g. `scene-0003.txt`).
* A JSON mapping file that maps each nuScenes scene name to a DMSTrack
  sequence identifier such as "0000". Example:
    {
      "scene-0003": "0000",
      "scene-0109": "0001"
    }

Outputs
-------
* Detection text files written under
  `<dst_det_root>/<det_name>_Car_<split>/ego/<seq>.txt` in the standard AB3DMOT
  comma-separated format.
* Zero-padded feature tensors and identity transformation matrices saved as
  NumPy arrays under `<dst_feat_root>/ego/` with names
  `<frame>_feature.npy`, `<frame>_early_feature.npy`, and
  `<frame>_transformation_matrix.npy`.

Usage
-----
python3 centerpoint_pillar_to_v2v4real.py \
  --src-det AB3DMOT/data/nuScenes/detection/centerpoint_Bicycle_val \
  --scene-map scene_map.json \
  --dst-det-root AB3DMOT/data/v2v4real/detection \
  --dst-feat-root V2V4Real/official_models/centerpoint_pillar_pos/npy \
  --det-name centerpoint_pillar_pos \
  --split val

The script assumes that all detections correspond to the ego vehicle. For
multi-vehicle scenarios you would need to extend the mapping logic.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Convert CenterPoint-Pillar outputs into V2V4Real single-vehicle layout."
  )
  parser.add_argument(
    "--src-det",
    type=Path,
    required=True,
    help="Directory containing per-scene detection txt files (e.g. scene-0003.txt).",
  )
  parser.add_argument(
    "--scene-map",
    type=Path,
    required=True,
    help="JSON file mapping nuScenes scene name to DMSTrack sequence id (e.g. 'scene-0003': '0000').",
  )
  parser.add_argument(
    "--dst-det-root",
    type=Path,
    required=True,
    help="Root directory for V2V4Real detection txt output (AB3DMOT/data/v2v4real/detection).",
  )
  parser.add_argument(
    "--dst-feat-root",
    type=Path,
    required=True,
    help="Root directory where feature/early_feature/transformation numpy files will be stored.",
  )
  parser.add_argument(
    "--det-name",
    type=str,
    default="centerpoint_pillar_pos",
    help="det_name to use when creating the V2V4Real detection folder.",
  )
  parser.add_argument(
    "--split",
    type=str,
    default="val",
    help="Split name to append to the detection folder (train or val).",
  )
  parser.add_argument(
    "--feature-channel",
    type=int,
    default=512,
    help="Channel dimension of the placeholder BEV feature tensor.",
  )
  parser.add_argument(
    "--feature-size",
    type=int,
    default=5,
    help="Spatial size (height=width) of the placeholder BEV feature tensor.",
  )
  return parser.parse_args()


def load_scene_map(scene_map_path: Path) -> Dict[str, str]:
  mapping = json.loads(scene_map_path.read_text())
  if not isinstance(mapping, dict):
    raise ValueError("scene_map JSON should contain an object mapping scene names to sequence ids")
  return {str(k): str(v) for k, v in mapping.items()}


def read_detection_file(det_file: Path) -> Dict[int, List[List[str]]]:
  frames: Dict[int, List[List[str]]] = {}
  with det_file.open() as f:
    reader = csv.reader(f)
    for row in reader:
      if not row:
        continue
      frame_id = int(float(row[0]))
      frames.setdefault(frame_id, []).append(row)
  return frames


def write_detection_txt(frames: Dict[int, List[List[str]]], out_file: Path) -> None:
  out_file.parent.mkdir(parents=True, exist_ok=True)
  with out_file.open("w", newline="") as f:
    writer = csv.writer(f)
    for frame_id in sorted(frames):
      for row in frames[frame_id]:
        writer.writerow(row)


def write_placeholder_features(
  frames: Dict[int, List[List[str]]],
  dst_feat_root: Path,
  feature_channel: int,
  feature_size: int,
  frame_offset: int = 0,
) -> None:
  """Write placeholder feature tensors for each frame.
  
  Args:
    frames: Dictionary mapping scene-local frame IDs to detection rows
    dst_feat_root: Root directory for feature files
    feature_channel: Channel dimension of BEV feature tensor
    feature_size: Spatial size (H=W) of BEV feature tensor
    frame_offset: Global frame offset to add to scene-local frame IDs
  """
  ego_dir = dst_feat_root / "ego"
  ego_dir.mkdir(parents=True, exist_ok=True)
  for frame_id, dets in frames.items():
    global_frame_id = frame_id + frame_offset
    num_det = len(dets)
    feature_shape = (num_det, feature_channel, feature_size, feature_size)
    placeholder = np.zeros(feature_shape, dtype=np.float32)
    np.save(ego_dir / f"{global_frame_id:04d}_feature.npy", placeholder)
    np.save(ego_dir / f"{global_frame_id:04d}_early_feature.npy", placeholder)
    np.save(ego_dir / f"{global_frame_id:04d}_transformation_matrix.npy", np.eye(4, dtype=np.float32))


def main() -> None:
  args = parse_args()
  scene_map = load_scene_map(args.scene_map)

  dst_det_dir = args.dst_det_root / f"{args.det_name}_Car_{args.split}" / "ego"
  dst_det_dir.mkdir(parents=True, exist_ok=True)

  total_frames = 0
  global_frame_offset = 0  # Cumulative frame counter across sequences
  
  for scene_name, seq_id in scene_map.items():
    src_file = args.src_det / f"{scene_name}.txt"
    if not src_file.exists():
      print(f"[WARN] Skip {scene_name}: {src_file} not found")
      continue

    frames = read_detection_file(src_file)
    if not frames:
      print(f"[WARN] Skip {scene_name}: no detections found")
      continue

    det_out_path = dst_det_dir / f"{seq_id}.txt"
    write_detection_txt(frames, det_out_path)
    write_placeholder_features(frames, args.dst_feat_root, args.feature_channel, args.feature_size, global_frame_offset)

    num_frames_in_scene = len(frames)
    print(
      f"[INFO] Converted {scene_name} -> seq {seq_id}: {num_frames_in_scene} frames (global offset {global_frame_offset}), "
      f"saved to {det_out_path}"
    )
    total_frames += num_frames_in_scene
    global_frame_offset += num_frames_in_scene  # Increment offset for next sequence

  print(f"[INFO] Done. Converted {len(scene_map)} scenes, total frames: {total_frames}")


if __name__ == "__main__":
  main()
