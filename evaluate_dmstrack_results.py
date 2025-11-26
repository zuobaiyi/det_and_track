#!/usr/bin/env python3
"""
评估 DMSTrack 跟踪结果的基本统计信息
由于缺少 ground truth 数据，仅显示跟踪结果的基本统计
"""

import os
import sys
from pathlib import Path
from collections import defaultdict

def analyze_tracking_results(result_file):
    """分析跟踪结果文件，统计基本指标"""
    stats = {
        'total_frames': 0,
        'total_detections': 0,
        'unique_tracks': set(),
        'frames_with_detections': set(),
        'detections_per_frame': defaultdict(int),
        'track_lengths': defaultdict(int),
        'frame_to_tracks': defaultdict(set)
    }
    
    if not os.path.exists(result_file):
        print(f"❌ 结果文件不存在: {result_file}")
        return None
    
    print(f"📊 分析跟踪结果文件: {result_file}")
    print("=" * 80)
    
    with open(result_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 17:
                continue
            
            try:
                # 格式: frame_id track_id class_name ... h w l x y z yaw score
                # 或者: 0 27 Car 0 0 0.000000 0.000000 0.000000 0.000000 0.000000 1.643357 1.926842 4.486005 5.048836 -46.054367 -3.622694 -1.469714 0.101254
                frame_id = int(float(parts[0]))
                track_id = int(float(parts[1]))
                
                stats['total_detections'] += 1
                stats['frames_with_detections'].add(frame_id)
                stats['unique_tracks'].add(track_id)
                stats['detections_per_frame'][frame_id] += 1
                stats['track_lengths'][track_id] += 1
                stats['frame_to_tracks'][frame_id].add(track_id)
                
            except (ValueError, IndexError) as e:
                continue
    
    stats['total_frames'] = len(stats['frames_with_detections'])
    stats['num_unique_tracks'] = len(stats['unique_tracks'])
    
    return stats

def print_statistics(stats):
    """打印统计信息"""
    if stats is None:
        return
    
    print(f"\n📈 跟踪结果统计:")
    print("-" * 80)
    print(f"总帧数: {stats['total_frames']}")
    print(f"总检测数: {stats['total_detections']}")
    print(f"唯一轨迹数: {stats['num_unique_tracks']}")
    print(f"平均每帧检测数: {stats['total_detections'] / max(stats['total_frames'], 1):.2f}")
    
    if stats['track_lengths']:
        track_lengths = list(stats['track_lengths'].values())
        avg_track_length = sum(track_lengths) / len(track_lengths)
        max_track_length = max(track_lengths)
        min_track_length = min(track_lengths)
        print(f"平均轨迹长度: {avg_track_length:.2f} 帧")
        print(f"最长轨迹: {max_track_length} 帧")
        print(f"最短轨迹: {min_track_length} 帧")
    
    if stats['detections_per_frame']:
        detections_per_frame = list(stats['detections_per_frame'].values())
        avg_detections = sum(detections_per_frame) / len(detections_per_frame)
        max_detections = max(detections_per_frame)
        min_detections = min(detections_per_frame)
        print(f"平均每帧检测数: {avg_detections:.2f}")
        print(f"单帧最大检测数: {max_detections}")
        print(f"单帧最小检测数: {min_detections}")
    
    print("\n" + "=" * 80)
    print("⚠️  注意: 由于缺少 ground truth 数据，无法计算 MOTA、MOTP 等指标")
    print("   如需完整评估，请准备 nuScenes ground truth 数据")
    print("=" * 80)

def main():
    # 结果文件路径
    result_file = Path(__file__).parent / "DMSTrack" / "results" / "nuScenes" / "centerpoint_dmstrack" / "evaluation_centerpoint_Car_val_all_H1_epoch_0" / "data_0" / "merged_scene.txt"
    
    print("=" * 80)
    print("DMSTrack 跟踪结果分析")
    print("=" * 80)
    
    # 分析跟踪结果
    stats = analyze_tracking_results(result_file)
    print_statistics(stats)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())

