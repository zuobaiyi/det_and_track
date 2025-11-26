"""Batch inference for a folder of LiDAR point clouds using CenterPoint.

Usage example:
    python tools/infer_folder_centerpoint.py \
        --input-dir /data/nuscenes/samples/LIDAR_TOP \
        --config configs/centerpoint/centerpoint_voxel01_second_secfpn_8xb4-cyclic-20e_nus-3d.py \
        --checkpoint centerpoint_nus.pth \
        --out-dir outputs_folder \
        --ext .pcd --score-thr 0.3

Supported point cloud formats (auto-detected by extension):
  .pcd : ASCII or binary PCD with x y z intensity (optionally more fields)
  .bin : KITTI format float32 x,y,z,intensity consecutively
  .npy : Nx4 or Nx5 numpy arrays (x,y,z,reflectance[,time])

If you have text files *.pcd.txt each line: x y z intensity [...], convert them beforehand
or specify --ext .pcd.txt and the script will attempt an on-the-fly conversion.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
from mmengine.logging import print_log

# Robust import: provide actionable instructions if mmdet3d is missing
try:
    from mmdet3d.apis import LidarDet3DInferencer
except ModuleNotFoundError as e:
    print("[ERROR] mmdet3d 未安装或未在 PYTHONPATH 中。请执行以下步骤后重试:\n"
          "1) 建议创建虚拟环境: python -m venv .venv && source .venv/bin/activate\n"
          "2) 安装 PyTorch (根据 CUDA 版本调整) 示例: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118\n"
          "3) 安装 mmcv: pip install -U openmim && mim install mmcv==2.0.1\n"
          "4) 安装依赖: pip install -r requirements.txt\n"
          "5) 开发模式安装当前仓库: pip install -v -e .\n"
          "6) 导出路径: export PYTHONPATH=$PWD:$PYTHONPATH\n"
          "然后再次运行脚本。原始错误: " + str(e))
    sys.exit(1)


def parse_args():
    parser = argparse.ArgumentParser(description='Folder batch inference for CenterPoint')
    parser.add_argument('--input-dir', required=True, type=str, help='Directory with point cloud files')
    parser.add_argument('--config', required=True, type=str, help='CenterPoint config file path')
    parser.add_argument('--checkpoint', required=True, type=str, help='Checkpoint (.pth) path')
    parser.add_argument('--ext', default='.pcd', type=str, help='File extension to filter, e.g. .pcd / .bin / .npy / .pcd.txt')
    parser.add_argument('--device', default='cuda:0', type=str, help='Device string, e.g. cuda:0 or cpu')
    parser.add_argument('--out-dir', default='outputs_folder', type=str, help='Directory to save prediction & visualization')
    parser.add_argument('--score-thr', default=0.3, type=float, help='Score threshold for visualization & filtering')
    parser.add_argument('--show', action='store_true', help='Pop-up visualization (requires display)')
    parser.add_argument('--no-save-vis', action='store_true', help='Do not save visualization images')
    parser.add_argument('--no-save-pred', action='store_true', help='Do not save raw prediction pickle/json')
    parser.add_argument('--max-files', type=int, default=-1, help='Limit number of files processed (-1 = all)')
    parser.add_argument('--skip-existing', action='store_true', help='Skip if result file already exists in out-dir')
    parser.add_argument('--verbose', action='store_true', help='Print per-file summary to stdout')
    return parser.parse_args()


def collect_files(root: Path, ext: str) -> List[Path]:
    if ext.startswith('.'):  # normal extension
        files = sorted([p for p in root.rglob(f'*{ext}') if p.is_file()])
    else:
        # treat ext as glob pattern
        files = sorted([p for p in root.rglob(ext) if p.is_file()])
    return files


def ensure_out_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def convert_txt_to_pcd(txt_file: Path) -> Path:
    """Convert .pcd.txt style file to temporary .pcd for loading.
    Returns path to generated .pcd file in same folder (cached)."""
    target = txt_file.with_suffix('')  # remove .txt
    # if original endswith .pcd.txt, produce .pcd
    if txt_file.name.endswith('.pcd.txt'):
        target = txt_file.parent / txt_file.name.replace('.pcd.txt', '.pcd')
    else:
        target = txt_file.with_suffix('.pcd')
    if target.exists():
        return target
    data = np.loadtxt(txt_file)
    if data.shape[1] < 4:
        raise ValueError(f'Expect at least 4 columns (x y z intensity), got shape {data.shape}')
    pts = data[:, :4]
    header = ("# .PCD v0.7\n"
              "VERSION 0.7\n"
              "FIELDS x y z intensity\n"
              "SIZE 4 4 4 4\n"
              "TYPE F F F F\n"
              "COUNT 1 1 1 1\n"
              f"WIDTH {pts.shape[0]}\n"
              "HEIGHT 1\n"
              "VIEWPOINT 0 0 0 1 0 0 0\n"
              f"POINTS {pts.shape[0]}\n"
              "DATA ascii\n")
    with open(target, 'w') as f:
        f.write(header)
        for row in pts:
            f.write(' '.join(map(lambda x: f'{x:.6f}', row)) + '\n')
    return target


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print_log(f'Input dir not found: {input_dir}', logger='current', level='ERROR')
        sys.exit(1)

    files = collect_files(input_dir, args.ext)
    if args.max_files > 0:
        files = files[:args.max_files]
    if not files:
        print_log('No files matched the pattern/extension.', logger='current', level='WARNING')
        sys.exit(0)

    ensure_out_dir(Path(args.out_dir))

    inferencer = LidarDet3DInferencer(
        model=args.config,
        weights=args.checkpoint,
        device=args.device
    )

    total = len(files)
    print_log(f'Starting inference on {total} files...', logger='current')
    start_all = time.time()

    for idx, f in enumerate(files, 1):
        # decide output base name
        out_base = Path(args.out_dir) / f.stem
        pred_file = out_base.with_suffix('.pkl')
        vis_file = out_base.with_suffix('.png')
        if args.skip_existing and (pred_file.exists() or vis_file.exists()):
            if args.verbose:
                print_log(f'[{idx}/{total}] Skip existing {f.name}', logger='current')
            continue

        load_path = f
        if f.suffix == '.txt' and 'pcd' in f.name:  # handle .pcd.txt
            try:
                load_path = convert_txt_to_pcd(f)
            except Exception as e:
                print_log(f'Convert failed for {f}: {e}', logger='current', level='ERROR')
                continue

        call_args = dict(
            inputs=dict(points=str(load_path)),
            pred_score_thr=args.score_thr,
            out_dir=args.out_dir,
            show=args.show,
            wait_time=-1,
            no_save_vis=args.no_save_vis,
            no_save_pred=args.no_save_pred,
            print_result=False,
            img_out_dir=args.out_dir  # Explicitly set img_out_dir for visualization
        )
        t0 = time.time()
        try:
            result = inferencer(**call_args)
        except Exception as e:
            print_log(f'Error processing {f}: {e}', logger='current', level='ERROR')
            continue
        dt = time.time() - t0
        if args.verbose:
            # result is a dict with 'predictions' and 'visualization' keys
            # predictions is a list of dicts, each dict has 'bboxes_3d', 'labels_3d', 'scores_3d'
            num_boxes = 0
            if result and 'predictions' in result and len(result['predictions']) > 0:
                det = result['predictions'][0]  # Get first prediction
                if 'bboxes_3d' in det:
                    num_boxes = len(det['bboxes_3d'])
            print_log(f'[{idx}/{total}] {f.name} -> boxes:{num_boxes} time:{dt:.3f}s', logger='current')

    total_dt = time.time() - start_all
    print_log(f'Finished {total} files in {total_dt:.2f}s (avg {total_dt/total:.3f}s/file)', logger='current')


if __name__ == '__main__':
    main()
