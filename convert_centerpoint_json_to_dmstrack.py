#!/usr/bin/env python3
"""
将 CenterPoint JSON 格式的检测结果转换为 DMSTrack 需要的格式

输入格式（CenterPoint JSON）:
{
    "labels_3d": [0, 2, 1, ...],
    "scores_3d": [0.9, 0.8, 0.7, ...],
    "bboxes_3d": [[x, y, z, dx, dy, dz, heading, ...], ...],
    "box_type_3d": "LiDAR"
}

输出格式（DMSTrack KITTI格式）:
frame_id, type_id, xmin, ymin, xmax, ymax, score, h, w, l, x, y, z, ry, alpha
"""

import argparse
import json
import os
from pathlib import Path
from collections import defaultdict
import re

# nuScenes 类别ID到名称的映射
# CenterPoint 的 labels_3d: 0=car, 1=pedestrian, 2=truck, 3=bus, 4=trailer, 5=construction_vehicle, 6=pedestrian, 7=motorcycle, 8=bicycle, 9=traffic_cone, 10=barrier
# DMSTrack 的 type_id: 1=pedestrian, 2=car, 3=truck, 4=bus, 5=trailer, 6=bicycle, 7=motorcycle, 8=construction_vehicle, 9=barrier, 10=traffic_cone

CENTERPOINT_LABEL_TO_DMSTRACK_TYPE = {
    0: 2,   # car -> car
    1: 1,   # pedestrian -> pedestrian
    2: 3,   # truck -> truck
    3: 4,   # bus -> bus
    4: 5,   # trailer -> trailer
    5: 8,   # construction_vehicle -> construction_vehicle
    6: 1,   # pedestrian (duplicate) -> pedestrian
    7: 7,   # motorcycle -> motorcycle
    8: 6,   # bicycle -> bicycle
    9: 10,  # traffic_cone -> traffic_cone
    10: 9,  # barrier -> barrier
}

# 类别名称映射（用于输出目录）
CLASS_ID_TO_NAME = {
    1: 'Pedestrian',
    2: 'Car',
    3: 'Truck',
    4: 'Bus',
    5: 'Trailer',
    6: 'Bicycle',
    7: 'Motorcycle',
    8: 'Construction_vehicle',
    9: 'Barrier',
    10: 'Traffic_cone',
}

def parse_filename(filename: str) -> tuple:
    """从文件名提取场景名和帧号
    
    格式: scene_name__LIDAR_TOP__token.pcd.json
    例如: n008-2018-08-01-15-16-36-0400__LIDAR_TOP__1533151603547590.pcd.json
    """
    basename = os.path.basename(filename)
    # 移除 .json 后缀
    if basename.endswith('.json'):
        basename = basename[:-5]
    
    # 移除 .pcd 后缀（如果有）
    if basename.endswith('.pcd'):
        basename = basename[:-4]
    
    # 提取场景名（在第一个 __ 之前）
    if '__' in basename:
        scene_name = basename.split('__')[0]
        token = basename.split('__')[-1]
    else:
        scene_name = basename
        token = None
    
    return scene_name, token

def convert_json_to_dmstrack(json_file: Path, frame_id: int, score_thr: float = 0.2) -> list:
    """将单个 JSON 文件转换为 DMSTrack 格式的行列表"""
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    labels_3d = data.get('labels_3d', [])
    scores_3d = data.get('scores_3d', [])
    bboxes_3d = data.get('bboxes_3d', [])
    
    if len(labels_3d) != len(scores_3d) or len(labels_3d) != len(bboxes_3d):
        print(f"Warning: Mismatched lengths in {json_file.name}")
        return []
    
    results = []
    for label, score, bbox in zip(labels_3d, scores_3d, bboxes_3d):
        # 过滤低分检测
        if score < score_thr:
            continue
        
        # 转换类别ID
        type_id = CENTERPOINT_LABEL_TO_DMSTRACK_TYPE.get(label, -1)
        if type_id == -1:
            print(f"Warning: Unknown label {label} in {json_file.name}, skipping")
            continue
        
        # 解析 bbox: [x, y, z, dx, dy, dz, heading, ...]
        if len(bbox) < 7:
            print(f"Warning: Invalid bbox format in {json_file.name}, skipping")
            continue
        
        x, y, z = float(bbox[0]), float(bbox[1]), float(bbox[2])
        dx, dy, dz = float(bbox[3]), float(bbox[4]), float(bbox[5])  # dx=length, dy=width, dz=height
        heading = float(bbox[6])  # yaw angle
        
        # DMSTrack格式: frame_id, type_id, xmin, ymin, xmax, ymax, score, h, w, l, x, y, z, ry, alpha
        # 对于3D检测，2D bbox设为0（因为只有3D信息）
        xmin, ymin, xmax, ymax = 0.0, 0.0, 0.0, 0.0
        alpha = 0.0  # 观察角度
        
        # 注意：dx, dy, dz 对应 l, w, h
        # DMSTrack格式: h, w, l
        h = dz  # 高度
        w = dy  # 宽度
        l = dx  # 长度
        
        # yaw角度
        ry = heading
        
        # 格式: frame_id, type_id, xmin, ymin, xmax, ymax, score, h, w, l, x, y, z, ry, alpha
        output_line = f"{frame_id},{type_id},{xmin:.6f},{ymin:.6f},{xmax:.6f},{ymax:.6f},{score:.6f},{h:.6f},{w:.6f},{l:.6f},{x:.6f},{y:.6f},{z:.6f},{ry:.6f},{alpha:.6f}"
        results.append(output_line)
    
    return results

def convert_detections(input_dir: Path, output_root: Path, dataset: str, split: str, det_name: str, score_thr: float = 0.2):
    """转换检测结果文件"""
    print(f"输入目录: {input_dir}")
    print(f"输出根目录: {output_root}")
    print(f"数据集: {dataset}, 分割: {split}, 检测器: {det_name}")
    print(f"分数阈值: {score_thr}")
    
    # 获取所有 JSON 文件
    json_files = sorted(input_dir.glob("*.json"))
    if not json_files:
        print(f"❌ 在 {input_dir} 中未找到 JSON 文件")
        return False
    
    print(f"找到 {len(json_files)} 个 JSON 文件")
    
    # 按场景分组
    scene_detections = defaultdict(list)
    for json_file in json_files:
        scene_name, _ = parse_filename(json_file.name)
        scene_detections[scene_name].append(json_file)
    
    print(f"找到 {len(scene_detections)} 个场景")
    
    # 为每个类别创建输出目录（需要包含 cav_id 目录，如 'ego'）
    # DMSTrack 期望的目录结构: {det_root}/{cav_id}/{seq_name}.txt
    cav_id = 'ego'  # 单传感器使用 'ego'
    
    output_dirs = {}
    for type_id, class_name in CLASS_ID_TO_NAME.items():
        # 创建包含 cav_id 的目录结构
        output_dir = output_root / dataset / "detection" / f"{det_name}_{class_name}_{split}" / cav_id
        output_dir.mkdir(parents=True, exist_ok=True)
        output_dirs[type_id] = output_dir
    
    # 创建 all 类别输出目录（也包含 cav_id）
    all_output_dir = output_root / dataset / "detection" / f"{det_name}_all_{split}" / cav_id
    all_output_dir.mkdir(parents=True, exist_ok=True)
    
    # 合并所有场景为一个场景
    merged_scene_name = "merged_scene"
    print(f"\n合并所有场景为一个场景: {merged_scene_name}")
    
    merged_output_files = {}
    for type_id, output_dir in output_dirs.items():
        output_file = output_dir / f"{merged_scene_name}.txt"
        merged_output_files[type_id] = open(output_file, 'w')
    
    merged_all_output_file = all_output_dir / f"{merged_scene_name}.txt"
    merged_all_output_file_handle = open(merged_all_output_file, 'w')
    
    global_frame_id = 0
    
    sorted_scenes = sorted(scene_detections.items())
    
    for scene_name, files in sorted_scenes:
        print(f"  处理场景: {scene_name} ({len(files)} 个文件)")
        
        for json_file in sorted(files):
            # 转换当前文件
            results = convert_json_to_dmstrack(json_file, global_frame_id, score_thr)
            
            # 按类别分组写入
            for line in results:
                parts = line.split(',')
                if len(parts) >= 2:
                    type_id = int(parts[1])
                    
                    # 写入对应类别文件
                    if type_id in merged_output_files:
                        merged_output_files[type_id].write(line + '\n')
                    
                    # 写入 all 文件
                    merged_all_output_file_handle.write(line + '\n')
            
            global_frame_id += 1
        
        print(f"    ✅ 场景 {scene_name} 转换完成 (frame_id: {global_frame_id - len(files)}-{global_frame_id-1})")
    
    # 关闭文件
    for f in merged_output_files.values():
        f.close()
    merged_all_output_file_handle.close()
    
    print(f"\n✅ 所有场景已合并为: {merged_scene_name} (总帧数: {global_frame_id})")
    print(f"\n✅ 所有检测结果转换完成！")
    print(f"输出目录: {output_root / dataset / 'detection'}")
    return True

def main():
    parser = argparse.ArgumentParser(description='Convert CenterPoint JSON detections to DMSTrack format.')
    parser.add_argument('--input-dir', type=Path, required=True,
                        help='Directory containing CenterPoint detection .json files.')
    parser.add_argument('--output-root', type=Path, default=Path('DMSTrack/data'),
                        help='Root directory for DMSTrack data output.')
    parser.add_argument('--dataset', type=str, default='nuScenes',
                        help='Dataset name (e.g., nuScenes).')
    parser.add_argument('--split', type=str, default='val',
                        help='Data split (e.g., val).')
    parser.add_argument('--det-name', type=str, default='centerpoint',
                        help='Detector name (e.g., centerpoint).')
    parser.add_argument('--score-thr', type=float, default=0.2,
                        help='Detection score threshold to filter results. Recommended: 0.2 (filters ~54%% low-score detections). Use 0.0 to keep all detections.')
    
    args = parser.parse_args()
    
    success = convert_detections(
        input_dir=args.input_dir,
        output_root=args.output_root,
        dataset=args.dataset,
        split=args.split,
        det_name=args.det_name,
        score_thr=args.score_thr
    )
    
    if success:
        print("\n✅ 转换成功！")
    else:
        print("\n❌ 转换失败！")

if __name__ == '__main__':
    main()

