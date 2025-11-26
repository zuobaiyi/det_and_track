#!/usr/bin/env python3
"""
将CenterPoint在nuScenes-mini上的检测结果转换为DMSTrack需要的格式

输入:
- centerpoint检测结果目录: /home/zhihua/下载/codes/mmdetection3d-dev-1.x/detections_for_dmstrack
  文件格式: n008-2018-08-01-15-16-36-0400__LIDAR_TOP__1533151603547590.pcd.txt
  内容格式: frame_id category x y z w h l yaw score (空格分隔)

- nuScenes-mini数据路径: nusences_mini/v1.0-mini (标签)
- nuScenes-mini点云路径: nusences_mini/samples/LIDAR_TOP

输出:
- DMSTrack格式的检测文件: AB3DMOT/data/v2v4real/detection/centerpoint_pillar_pos_Car_val/ego/0000.txt
- 占位符特征文件: V2V4Real/official_models/centerpoint_pillar_pos/npy/ego/
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict

try:
    from nuscenes import NuScenes
    from nuscenes.utils.data_classes import LidarPointCloud
    HAS_NUSCENES = True
except ImportError:
    HAS_NUSCENES = False
    print("[WARN] nuscenes-devkit not installed. Install via: pip install nuscenes-devkit")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert CenterPoint nuScenes-mini detections to DMSTrack format"
    )
    parser.add_argument(
        "--src-det",
        type=str,
        default="/home/zhihua/下载/codes/mmdetection3d-dev-1.x/detections_for_dmstrack",
        help="Directory containing CenterPoint detection txt files"
    )
    parser.add_argument(
        "--nuscenes-dataroot",
        type=str,
        required=True,
        help="Path to nuScenes-mini dataset root (containing v1.0-mini folder)"
    )
    parser.add_argument(
        "--dst-det-root",
        type=str,
        default="../AB3DMOT/data/v2v4real/detection",
        help="Output root for DMSTrack detection files"
    )
    parser.add_argument(
        "--dst-feat-root",
        type=str,
        default="../V2V4Real/official_models/centerpoint_pillar_pos/npy",
        help="Output root for placeholder feature files"
    )
    parser.add_argument(
        "--det-name",
        type=str,
        default="centerpoint_pillar_pos",
        help="Detection name for output folder"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        help="Split name (train/val)"
    )
    parser.add_argument(
        "--feature-channel",
        type=int,
        default=320,
        help="Feature channel dimension"
    )
    parser.add_argument(
        "--feature-size",
        type=int,
        default=20,
        help="Feature spatial size (H=W)"
    )
    return parser.parse_args()


def load_nuscenes_mapping(nuscenes_dataroot: str) -> Dict[str, Tuple[str, int]]:
    """
    加载nuScenes数据，建立pcd文件名到(scene_token, frame_id)的映射
    
    返回: Dict[pcd_filename -> (scene_token, frame_id)]
    """
    if not HAS_NUSCENES:
        raise ImportError("nuscenes-devkit is required. Install via: pip install nuscenes-devkit")
    
    nusc = NuScenes(version='v1.0-mini', dataroot=nuscenes_dataroot, verbose=True)
    
    # 建立映射: pcd文件名 -> (scene_token, sample_token, frame_id)
    mapping = {}
    
    # 遍历所有scene
    for scene in nusc.scene:
        scene_token = scene['token']
        scene_name = scene['name']
        
        # 获取该scene的所有sample
        first_sample_token = scene['first_sample_token']
        sample_token = first_sample_token
        frame_id = 0
        
        while sample_token:
            sample = nusc.get('sample', sample_token)
            
            # 获取LIDAR_TOP的sample_data
            lidar_top_data = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
            pcd_filename = lidar_top_data['filename']
            
            # 提取pcd文件名（去掉路径）
            pcd_basename = os.path.basename(pcd_filename)
            # 转换为检测结果文件名格式
            det_filename = pcd_basename + '.txt'
            
            mapping[det_filename] = (scene_name, frame_id)
            
            # 移动到下一个sample
            if sample['next']:
                sample_token = sample['next']
                frame_id += 1
            else:
                break
    
    print(f"[INFO] Loaded mapping for {len(mapping)} samples from {len(nusc.scene)} scenes")
    return mapping


def parse_detection_line(line: str) -> List[str]:
    """解析检测行: frame_id category x y z w h l yaw score"""
    parts = line.strip().split()
    if len(parts) < 9:
        return None
    return parts


def convert_to_ab3dmot_format(det_parts: List[str]) -> List[str]:
    """
    将检测格式转换为AB3DMOT格式:
    frame, type, xmin, ymin, xmax, ymax, score, h, w, l, x, y, z, yaw, alpha
    """
    frame_id = det_parts[0]
    category = det_parts[1]
    x, y, z = float(det_parts[2]), float(det_parts[3]), float(det_parts[4])
    w, h, l = float(det_parts[5]), float(det_parts[6]), float(det_parts[7])
    yaw = float(det_parts[8])
    score = float(det_parts[9]) if len(det_parts) > 9 else 1.0
    
    # AB3DMOT格式需要2D bbox，这里设为0（不使用）
    # type映射: car->Car, pedestrian->Pedestrian, 等等
    type_map = {
        'car': 'Car',
        'truck': 'Truck',
        'bus': 'Bus',
        'trailer': 'Trailer',
        'pedestrian': 'Pedestrian',
        'motorcycle': 'Motorcycle',
        'bicycle': 'Bicycle',
        'construction_vehicle': 'Construction_vehicle',
        'barrier': 'Barrier',
        'traffic_cone': 'Traffic_cone'
    }
    type_str = type_map.get(category.lower(), 'Car')
    
    # AB3DMOT格式: frame, type, xmin, ymin, xmax, ymax, score, h, w, l, x, y, z, yaw, alpha
    return [
        frame_id,      # frame
        type_str,     # type
        '0', '0', '0', '0',  # 2D bbox (不使用)
        str(score),   # score
        str(h),       # h
        str(w),       # w
        str(l),       # l
        str(x),       # x
        str(y),       # y
        str(z),       # z
        str(yaw),     # yaw
        '0'           # alpha (不使用)
    ]


def process_detections(
    src_det_dir: str,
    mapping: Dict[str, Tuple[str, int]],
    dst_det_dir: Path,
    dst_feat_dir: Path,
    feature_channel: int,
    feature_size: int
) -> Dict[str, int]:
    """
    处理检测文件，按scene组织并转换为DMSTrack格式
    
    返回: Dict[scene_name -> num_frames]
    """
    import numpy as np
    
    # 按scene组织检测
    scene_detections = defaultdict(lambda: defaultdict(list))  # scene -> frame_id -> detections
    
    # 读取所有检测文件
    src_path = Path(src_det_dir)
    det_files = list(src_path.glob("*.txt"))
    
    print(f"[INFO] Processing {len(det_files)} detection files...")
    
    matched_count = 0
    unmatched_count = 0
    
    for det_file in det_files:
        det_filename = det_file.name
        
        if det_filename not in mapping:
            unmatched_count += 1
            if unmatched_count <= 5:  # 只打印前5个
                print(f"[WARN] No mapping found for {det_filename}")
            continue
        
        scene_name, frame_id = mapping[det_filename]
        
        # 读取检测结果
        with open(det_file, 'r') as f:
            for line in f:
                det_parts = parse_detection_line(line)
                if det_parts is None:
                    continue
                
                # 转换为AB3DMOT格式
                ab3dmot_det = convert_to_ab3dmot_format(det_parts)
                # 更新frame_id为scene内的frame_id
                ab3dmot_det[0] = str(frame_id)
                scene_detections[scene_name][frame_id].append(ab3dmot_det)
        
        matched_count += 1
    
    print(f"[INFO] Matched {matched_count} files, {unmatched_count} unmatched")
    
    # 创建scene到序列ID的映射（按scene名称排序）
    scenes = sorted(scene_detections.keys())
    scene_to_seq = {scene: f"{i:04d}" for i, scene in enumerate(scenes)}
    
    # 写入检测文件和特征文件
    total_frames = 0
    global_frame_offset = 0
    scene_frame_counts = {}
    
    for scene_name in scenes:
        seq_id = scene_to_seq[scene_name]
        frames = scene_detections[scene_name]
        
        # 写入检测文件
        det_output_file = dst_det_dir / f"{seq_id}.txt"
        det_output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(det_output_file, 'w') as f:
            for frame_id in sorted(frames.keys()):
                for det in frames[frame_id]:
                    f.write(','.join(det) + '\n')
        
        num_frames = len(frames)
        scene_frame_counts[scene_name] = num_frames
        
        # 写入占位符特征文件
        feat_ego_dir = dst_feat_dir / "ego"
        feat_ego_dir.mkdir(parents=True, exist_ok=True)
        
        for frame_id in sorted(frames.keys()):
            global_frame_id = global_frame_offset + frame_id
            num_dets = len(frames[frame_id])
            
            # 创建占位符特征
            feature_shape = (num_dets, feature_channel, feature_size, feature_size)
            placeholder_feat = np.zeros(feature_shape, dtype=np.float32)
            placeholder_early = np.zeros(feature_shape, dtype=np.float32)
            transformation_matrix = np.eye(4, dtype=np.float32)
            
            np.save(feat_ego_dir / f"{global_frame_id:04d}_feature.npy", placeholder_feat)
            np.save(feat_ego_dir / f"{global_frame_id:04d}_early_feature.npy", placeholder_early)
            np.save(feat_ego_dir / f"{global_frame_id:04d}_transformation_matrix.npy", transformation_matrix)
        
        print(f"[INFO] Scene {scene_name} -> seq {seq_id}: {num_frames} frames (global offset {global_frame_offset})")
        total_frames += num_frames
        global_frame_offset += num_frames
    
    # 生成序列配置
    len_record = []
    cumulative = 0
    for scene_name in scenes:
        cumulative += scene_frame_counts[scene_name]
        len_record.append(cumulative)
    
    seq_eval = [scene_to_seq[scene] for scene in scenes]
    
    print(f"\n[INFO] Conversion complete!")
    print(f"  Total scenes: {len(scenes)}")
    print(f"  Total frames: {total_frames}")
    print(f"  Sequences: {seq_eval}")
    print(f"  Length record: {len_record}")
    
    return scene_frame_counts


def main():
    args = parse_args()
    
    # 检查nuscenes数据路径
    nuscenes_version_path = Path(args.nuscenes_dataroot) / "v1.0-mini"
    if not nuscenes_version_path.exists():
        raise FileNotFoundError(f"nuScenes version folder not found: {nuscenes_version_path}")
    
    # 加载nuScenes映射
    print("[INFO] Loading nuScenes mapping...")
    mapping = load_nuscenes_mapping(args.nuscenes_dataroot)
    
    # 设置输出路径
    dst_det_dir = Path(args.dst_det_root) / f"{args.det_name}_Car_{args.split}" / "ego"
    dst_feat_dir = Path(args.dst_feat_root)
    
    # 处理检测文件
    print("[INFO] Processing detections...")
    scene_frame_counts = process_detections(
        args.src_det,
        mapping,
        dst_det_dir,
        dst_feat_dir,
        args.feature_channel,
        args.feature_size
    )
    
    # 保存scene映射文件
    scenes = sorted(scene_frame_counts.keys())
    scene_map = {scene: f"{i:04d}" for i, scene in enumerate(scenes)}
    scene_map_file = Path(args.dst_det_root).parent / "scene_map_nuscenes_mini.json"
    with open(scene_map_file, 'w') as f:
        json.dump(scene_map, f, indent=2)
    print(f"\n[INFO] Scene mapping saved to: {scene_map_file}")
    
    # 生成序列配置代码片段
    len_record = []
    cumulative = 0
    for scene_name in scenes:
        cumulative += scene_frame_counts[scene_name]
        len_record.append(cumulative)
    
    seq_eval = [scene_map[scene] for scene in scenes]
    
    print("\n[INFO] Add this to main_dkf.py get_config() function:")
    print(f"  nuscenes_mini_seq_eval = {seq_eval}")
    print(f"  nuscenes_mini_len_record = {len_record}")


if __name__ == "__main__":
    main()

