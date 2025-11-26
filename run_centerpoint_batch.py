#!/usr/bin/env python3
"""Batch inference utility for CenterPoint on standalone point cloud files.

This script runs MMDetection3D's CenterPoint model on every ``*.pcd.bin`` file
inside a directory and stores per-frame detections in a lightweight text
representation. Each output file contains detections formatted as

```
frame_id class_name x y z dx dy dz yaw score
```

These intermediate results can be consumed by ``convert_centerpoint_to_dmstrack.py``
to produce DMSTrack/AB3DMOT-compatible detection files.
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

from mmengine.utils import mkdir_or_exist

from mmdet3d.apis import LidarDet3DInferencer


@dataclass
class PointCloudEntry:
    path: str
    scene: str
    timestamp: int
    basename: str


def parse_filename(filename: str) -> Tuple[str, int]:
    """Extract scene token and timestamp from a nuScenes lidar filename."""
    scene, separator, remainder = filename.partition('__LIDAR_TOP__')
    if not separator:
        raise ValueError(f'未识别的点云文件名格式: {filename}')
    timestamp_str = remainder.split('.pcd')[0].strip('_')
    if not timestamp_str.isdigit():
        raise ValueError(f'时间戳字段应为数字: {filename}')
    return scene, int(timestamp_str)


def collect_point_clouds(root: str) -> Dict[str, List[PointCloudEntry]]:
    """Group point cloud files by scene and sort them by timestamp."""
    scenes: Dict[str, List[PointCloudEntry]] = defaultdict(list)

    for entry in sorted(os.listdir(root)):
        if not entry.endswith('.pcd.bin'):
            continue
        scene, timestamp = parse_filename(entry)
        scenes[scene].append(
            PointCloudEntry(
                path=os.path.join(root, entry),
                scene=scene,
                timestamp=timestamp,
                basename=entry,
            ))

    for entries in scenes.values():
        entries.sort(key=lambda item: item.timestamp)

    return scenes


def build_inferencer(config: str, checkpoint: str, device: str) -> LidarDet3DInferencer:
    inferencer = LidarDet3DInferencer(model=config, weights=checkpoint, device=device)
    inferencer.show_progress = False
    return inferencer


def run_inference(
    inferencer: LidarDet3DInferencer,
    entry: PointCloudEntry,
    frame_idx: int,
    class_names: List[str],
    score_thr: float,
) -> List[str]:
    """Run CenterPoint on a single point cloud and format detections."""
    result = inferencer(
        dict(points=entry.path),
        batch_size=1,
        show=False,
        no_save_vis=True,
        no_save_pred=True,
        print_result=False,
    )

    predictions = result.get('predictions', [])
    if not predictions:
        return []

    det = predictions[-1]
    labels = det.get('labels_3d', [])
    scores = det.get('scores_3d', [])
    boxes = det.get('bboxes_3d', [])

    lines: List[str] = []
    for label, score, box in zip(labels, scores, boxes):
        if score < score_thr:
            continue
        class_name = class_names[int(label)]
        x, y, z, dx, dy, dz, yaw = box[:7]
        lines.append(
            f"{frame_idx} {class_name} "
            f"{x:.6f} {y:.6f} {z:.6f} "
            f"{dx:.6f} {dy:.6f} {dz:.6f} "
            f"{yaw:.6f} {score:.6f}\n"
        )

    return lines


def save_detections_list(output_dir: str, basename: str, lines: List[str]) -> int:
    mkdir_or_exist(output_dir)
    out_name = basename.replace('.pcd.bin', '.pcd.txt')
    output_path = os.path.join(output_dir, out_name)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.writelines(lines)
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description='Batch CenterPoint inference for nuScenes lidar samples')
    parser.add_argument('--input-dir', required=True, help='Directory containing *.pcd.bin files')
    parser.add_argument('--config', required=True, help='CenterPoint config file')
    parser.add_argument('--checkpoint', required=True, help='CenterPoint checkpoint path')
    parser.add_argument('--device', default='cuda:0', help='Device for inference, e.g. cuda:0 or cpu')
    parser.add_argument('--output-dir', default='detections_for_dmstrack', help='Directory to store per-frame detection txt files')
    parser.add_argument('--score-thr', type=float, default=0.0, help='Score threshold for filtering detections')

    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        raise FileNotFoundError(f'输入目录不存在: {args.input_dir}')
    if not os.path.isfile(args.config):
        raise FileNotFoundError(f'配置文件不存在: {args.config}')
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f'权重文件不存在: {args.checkpoint}')

    scenes = collect_point_clouds(args.input_dir)
    if not scenes:
        raise RuntimeError(f'在目录 {args.input_dir} 中没有找到 *.pcd.bin 文件')

    inferencer = build_inferencer(args.config, args.checkpoint, args.device)
    class_names = list(inferencer.model.dataset_meta.get('classes', []))
    if not class_names:
        raise RuntimeError('无法从模型元信息中获取类别名称列表')

    total_frames = 0
    total_boxes = 0

    for scene in sorted(scenes.keys()):
        entries = scenes[scene]
        print(f'[INFO] 场景 {scene}: {len(entries)} 帧')
        for frame_idx, entry in enumerate(entries):
            lines = run_inference(
                inferencer=inferencer,
                entry=entry,
                frame_idx=frame_idx,
                class_names=class_names,
                score_thr=args.score_thr,
            )
            save_detections_list(args.output_dir, entry.basename, lines)
            total_frames += 1
            total_boxes += len(lines)

    print('\n[完成] CenterPoint 推理结束')
    print(f'总帧数: {total_frames}')
    print(f'检测框数量 (过滤后): {total_boxes}')
    print(f'结果已保存至: {os.path.abspath(args.output_dir)}')


if __name__ == '__main__':
    main()
