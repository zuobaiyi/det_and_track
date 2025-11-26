#!/usr/bin/env python3
"""
将 CenterPoint 检测结果转换为 DMSTrack 需要的格式

输入格式（CenterPoint）:
frame_id class_name x y z dx dy dz heading score

输出格式（DMSTrack KITTI格式）:
frame_id, type_id, xmin, ymin, xmax, ymax, score, h, w, l, x, y, z, ry, alpha
"""

import argparse
import os
from pathlib import Path
from collections import defaultdict
import re

# 类别名称到ID的映射（nuScenes类别）
CLASS_NAME_TO_ID = {
    'car': 2,
    'Car': 2,
    'truck': 3,
    'Truck': 3,
    'bus': 4,
    'Bus': 4,
    'trailer': 5,
    'Trailer': 5,
    'pedestrian': 1,
    'Pedestrian': 1,
    'bicycle': 6,
    'Bicycle': 6,
    'motorcycle': 7,
    'Motorcycle': 7,
    'construction_vehicle': 8,
    'Construction_vehicle': 8,
    'barrier': 9,
    'Barrier': 9,
    'traffic_cone': 10,
    'Traffic_cone': 10,
}

def parse_filename(filename: str) -> tuple:
    """从文件名提取场景名和帧号
    
    格式: scene_name__LIDAR_TOP__token.pcd.txt
    例如: n008-2018-08-01-15-16-36-0400__LIDAR_TOP__1533151603547590.pcd.txt
    """
    basename = os.path.basename(filename)
    # 移除 .txt 后缀
    if basename.endswith('.txt'):
        basename = basename[:-4]
    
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

def convert_detection_line(line: str, frame_id: int) -> str:
    """转换单行检测结果
    
    输入: frame_id class_name x y z dx dy dz heading score
    输出: frame_id, type_id, xmin, ymin, xmax, ymax, score, h, w, l, x, y, z, ry, alpha
    """
    parts = line.strip().split()
    if len(parts) < 9:
        return None
    
    try:
        frame_id_in_file = int(float(parts[0]))
        class_name = parts[1]
        x = float(parts[2])
        y = float(parts[3])
        z = float(parts[4])
        dx = float(parts[5])  # 长度 length
        dy = float(parts[6])  # 宽度 width
        dz = float(parts[7])  # 高度 height
        heading = float(parts[8])  # yaw angle
        score = float(parts[9]) if len(parts) > 9 else 1.0
        
        # 获取类别ID
        type_id = CLASS_NAME_TO_ID.get(class_name, -1)
        if type_id == -1:
            print(f"Warning: Unknown class name '{class_name}', skipping")
            return None
        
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
        output = f"{frame_id_in_file},{type_id},{xmin:.6f},{ymin:.6f},{xmax:.6f},{ymax:.6f},{score:.6f},{h:.6f},{w:.6f},{l:.6f},{x:.6f},{y:.6f},{z:.6f},{ry:.6f},{alpha:.6f}"
        return output
    except (ValueError, IndexError) as e:
        print(f"Warning: Failed to parse line: {line.strip()}, error: {e}")
        return None

def convert_detections(input_dir: Path, output_root: Path, dataset: str, split: str, det_name: str, score_thr: float = 0.0):
    """转换检测结果文件"""
    print(f"输入目录: {input_dir}")
    print(f"输出根目录: {output_root}")
    print(f"数据集: {dataset}, 分割: {split}, 检测器: {det_name}")
    print(f"分数阈值: {score_thr}")
    
    # 获取所有检测文件
    det_files = sorted(input_dir.glob("*.txt"))
    if not det_files:
        print(f"❌ 在 {input_dir} 中未找到检测文件")
        return False
    
    print(f"找到 {len(det_files)} 个检测文件")
    
    # 按场景分组
    scene_detections = defaultdict(list)
    for det_file in det_files:
        scene_name, _ = parse_filename(det_file.name)
        scene_detections[scene_name].append(det_file)
    
    print(f"找到 {len(scene_detections)} 个场景")
    
    # 为每个类别创建输出目录（需要包含 cav_id 目录，如 'ego'）
    # DMSTrack 期望的目录结构: {det_root}/{cav_id}/{seq_name}.txt
    cav_id = 'ego'  # 单传感器使用 'ego'
    
    output_dirs = {}
    for class_name in CLASS_NAME_TO_ID.keys():
        if class_name.islower():
            class_key = class_name.capitalize()
        else:
            class_key = class_name
        # 创建包含 cav_id 的目录结构
        output_dir = output_root / dataset / "detection" / f"{det_name}_{class_key}_{split}" / cav_id
        output_dir.mkdir(parents=True, exist_ok=True)
        output_dirs[class_name] = output_dir
    
    # 创建all类别目录（也包含 cav_id）
    all_output_dir = output_root / dataset / "detection" / f"{det_name}_all_{split}" / cav_id
    all_output_dir.mkdir(parents=True, exist_ok=True)
    
    # 合并所有场景为一个场景
    merged_scene_name = "merged_scene"  # 合并后的场景名
    print(f"\n合并所有场景为一个场景: {merged_scene_name}")
    
    # 为每个类别创建输出文件（只有一个合并的场景文件）
    output_files = {}
    for class_name, output_dir in output_dirs.items():
        output_file = output_dir / f"{merged_scene_name}.txt"
        output_files[class_name] = open(output_file, 'w')
    
    all_output_file = all_output_dir / f"{merged_scene_name}.txt"
    all_output_file_handle = open(all_output_file, 'w')
    
    # 全局frame_id计数器，确保所有场景的帧ID连续
    global_frame_id = 0
    
    # 按场景名排序，确保处理顺序一致
    sorted_scenes = sorted(scene_detections.items())
    
    # 处理每个场景
    for scene_name, files in sorted_scenes:
        print(f"  处理场景: {scene_name} ({len(files)} 个文件)")
        
        # 获取该场景的最大frame_id，用于调整后续场景的frame_id
        scene_max_frame_id = -1
        for det_file in sorted(files):
            with open(det_file, 'r') as f:
                for line in f:
                    if not line.strip():
                        continue
                    parts = line.strip().split()
                    if len(parts) >= 1:
                        try:
                            frame_id = int(float(parts[0]))
                            scene_max_frame_id = max(scene_max_frame_id, frame_id)
                        except (ValueError, IndexError):
                            continue
        
        # 计算该场景的frame_id偏移量（从global_frame_id开始）
        frame_id_offset = global_frame_id
        
        # 处理每个检测文件
        for det_file in sorted(files):
            with open(det_file, 'r') as f:
                for line in f:
                    if not line.strip():
                        continue
                    
                    # 提取原始frame_id
                    parts_original = line.strip().split()
                    if len(parts_original) < 2:
                        continue
                    
                    try:
                        original_frame_id = int(float(parts_original[0]))
                    except (ValueError, IndexError):
                        continue
                    
                    # 计算调整后的frame_id：原始frame_id + 偏移量
                    adjusted_frame_id = original_frame_id + frame_id_offset
                    
                    # 使用调整后的frame_id替换原始frame_id
                    adjusted_line = f"{adjusted_frame_id} {' '.join(parts_original[1:])}"
                    
                    # 转换检测行（使用调整后的frame_id）
                    converted = convert_detection_line(adjusted_line, adjusted_frame_id)
                    if converted is None:
                        continue
                    
                    # 检查分数阈值
                    parts = converted.split(',')
                    if len(parts) >= 7:
                        score = float(parts[6])
                        if score < score_thr:
                            continue
                    
                    # 提取类别名
                    class_name = parts_original[1]
                    
                    # 写入对应类别文件
                    if class_name in output_files:
                        output_files[class_name].write(converted + '\n')
                    all_output_file_handle.write(converted + '\n')
        
        # 更新全局frame_id：当前场景的最大frame_id + 1（作为下一个场景的起始frame_id）
        global_frame_id = scene_max_frame_id + 1 + frame_id_offset
        print(f"    ✅ 场景 {scene_name} 转换完成 (frame_id: {frame_id_offset}-{frame_id_offset + scene_max_frame_id}, 下一场景从 {global_frame_id} 开始)")
    
    # 关闭文件
    for f in output_files.values():
        f.close()
    all_output_file_handle.close()
    
    print(f"\n✅ 所有场景已合并为: {merged_scene_name} (总帧数: {global_frame_id})")
    
    print(f"\n✅ 所有检测结果转换完成！")
    print(f"输出目录: {output_root / dataset / 'detection'}")
    return True

def main():
    parser = argparse.ArgumentParser(description='转换 CenterPoint 检测结果为 DMSTrack 格式')
    parser.add_argument('--input-dir', type=str, required=True,
                        help='CenterPoint 检测结果目录')
    parser.add_argument('--output-root', type=str, default='DMSTrack/data',
                        help='输出根目录（默认: DMSTrack/data）')
    parser.add_argument('--dataset', type=str, default='nuScenes',
                        help='数据集名称（默认: nuScenes）')
    parser.add_argument('--split', type=str, default='val',
                        help='数据划分（默认: val）')
    parser.add_argument('--det-name', type=str, default='centerpoint',
                        help='检测器名称（默认: centerpoint）')
    parser.add_argument('--score-thr', type=float, default=0.0,
                        help='分数阈值（默认: 0.0）')
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"❌ 输入目录不存在: {input_dir}")
        return
    
    output_root = Path(args.output_root)
    
    success = convert_detections(
        input_dir=input_dir,
        output_root=output_root,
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

