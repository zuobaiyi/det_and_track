#!/usr/bin/env python3
"""
验证 CenterPoint JSON 到 DMSTrack 格式转换的正确性

对比原始 JSON 文件和转换后的 DMSTrack 格式文件，确保：
1. 检测框数量一致
2. 位置、尺寸、角度等参数正确转换
3. 类别映射正确
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from collections import defaultdict

# CenterPoint 类别ID到名称的映射
CENTERPOINT_LABEL_TO_NAME = {
    0: 'car',
    1: 'pedestrian',
    2: 'truck',
    3: 'bus',
    4: 'trailer',
    5: 'construction_vehicle',
    6: 'pedestrian',
    7: 'motorcycle',
    8: 'bicycle',
    9: 'traffic_cone',
    10: 'barrier',
}

# DMSTrack 类别ID到名称的映射
DMSTRACK_TYPE_TO_NAME = {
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

# CenterPoint 到 DMSTrack 的类别映射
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

def load_json_detection(json_file: Path, score_thr: float = 0.2):
    """从 JSON 文件加载检测结果"""
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    labels_3d = data.get('labels_3d', [])
    scores_3d = data.get('scores_3d', [])
    bboxes_3d = data.get('bboxes_3d', [])
    
    detections = []
    for label, score, bbox in zip(labels_3d, scores_3d, bboxes_3d):
        if score < score_thr:
            continue
        
        if len(bbox) < 7:
            continue
        
        x, y, z = float(bbox[0]), float(bbox[1]), float(bbox[2])
        dx, dy, dz = float(bbox[3]), float(bbox[4]), float(bbox[5])  # length, width, height
        heading = float(bbox[6])
        
        detections.append({
            'label': int(label),
            'type_id': CENTERPOINT_LABEL_TO_DMSTRACK_TYPE.get(int(label), -1),
            'score': float(score),
            'x': x, 'y': y, 'z': z,
            'l': dx, 'w': dy, 'h': dz,  # length, width, height
            'ry': heading,  # yaw angle
        })
    
    return detections

def load_dmstrack_detection(txt_file: Path, frame_id: int):
    """从 DMSTrack 格式文件加载指定帧的检测结果"""
    detections = []
    
    with open(txt_file, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 15:
                continue
            
            try:
                file_frame_id = int(float(parts[0]))
                if file_frame_id != frame_id:
                    continue
                
                type_id = int(float(parts[1]))
                score = float(parts[6])
                h = float(parts[7])  # height
                w = float(parts[8])  # width
                l = float(parts[9])  # length
                x = float(parts[10])
                y = float(parts[11])
                z = float(parts[12])
                ry = float(parts[13])  # yaw angle
                
                detections.append({
                    'type_id': type_id,
                    'score': score,
                    'x': x, 'y': y, 'z': z,
                    'l': l, 'w': w, 'h': h,
                    'ry': ry,
                })
            except (ValueError, IndexError) as e:
                continue
    
    return detections

def compare_detections(json_dets, dmstrack_dets, frame_id, tolerance=1e-3):
    """比较两组检测结果"""
    print(f"\n{'='*60}")
    print(f"帧 {frame_id} 对比结果")
    print(f"{'='*60}")
    
    print(f"JSON 检测数量: {len(json_dets)}")
    print(f"DMSTrack 检测数量: {len(dmstrack_dets)}")
    
    if len(json_dets) != len(dmstrack_dets):
        print(f"⚠️  警告: 检测数量不一致!")
    
    # 按位置匹配检测框（简单的最近邻匹配）
    matched = []
    unmatched_json = []
    unmatched_dmstrack = list(range(len(dmstrack_dets)))
    
    for i, json_det in enumerate(json_dets):
        best_match = None
        best_dist = float('inf')
        
        for j, dmstrack_det in enumerate(dmstrack_dets):
            if j in [m[1] for m in matched]:
                continue
            
            # 计算中心点距离
            dist = np.sqrt(
                (json_det['x'] - dmstrack_det['x'])**2 +
                (json_det['y'] - dmstrack_det['y'])**2 +
                (json_det['z'] - dmstrack_det['z'])**2
            )
            
            if dist < best_dist and dist < 0.5:  # 0.5米阈值
                best_dist = dist
                best_match = j
        
        if best_match is not None:
            matched.append((i, best_match))
            unmatched_dmstrack.remove(best_match)
        else:
            unmatched_json.append(i)
    
    print(f"\n匹配的检测框: {len(matched)}")
    print(f"未匹配的 JSON 检测: {len(unmatched_json)}")
    print(f"未匹配的 DMSTrack 检测: {len(unmatched_dmstrack)}")
    
    # 检查匹配的检测框参数
    errors = {
        'position': [],
        'size': [],
        'angle': [],
        'score': [],
        'class': [],
    }
    
    for json_idx, dmstrack_idx in matched:
        json_det = json_dets[json_idx]
        dmstrack_det = dmstrack_dets[dmstrack_idx]
        
        # 位置误差
        pos_error = np.sqrt(
            (json_det['x'] - dmstrack_det['x'])**2 +
            (json_det['y'] - dmstrack_det['y'])**2 +
            (json_det['z'] - dmstrack_det['z'])**2
        )
        errors['position'].append(pos_error)
        
        # 尺寸误差
        size_error = np.sqrt(
            (json_det['l'] - dmstrack_det['l'])**2 +
            (json_det['w'] - dmstrack_det['w'])**2 +
            (json_det['h'] - dmstrack_det['h'])**2
        )
        errors['size'].append(size_error)
        
        # 角度误差（考虑周期性）
        angle_diff = abs(json_det['ry'] - dmstrack_det['ry'])
        angle_error = min(angle_diff, 2*np.pi - angle_diff)
        errors['angle'].append(angle_error)
        
        # 分数误差
        score_error = abs(json_det['score'] - dmstrack_det['score'])
        errors['score'].append(score_error)
        
        # 类别检查
        if json_det['type_id'] != dmstrack_det['type_id']:
            errors['class'].append((json_det['type_id'], dmstrack_det['type_id']))
    
    # 打印统计信息
    print(f"\n匹配检测框的误差统计:")
    for error_type, error_list in errors.items():
        if error_type == 'class':
            if error_list:
                print(f"  {error_type}: {len(error_list)} 个类别不匹配")
            else:
                print(f"  {error_type}: ✅ 全部匹配")
        else:
            if error_list:
                mean_error = np.mean(error_list)
                max_error = np.max(error_list)
                print(f"  {error_type}: 平均={mean_error:.6f}, 最大={max_error:.6f}")
                if max_error > tolerance:
                    print(f"    ⚠️  最大误差超过容差 {tolerance}")
            else:
                print(f"  {error_type}: ✅ 无误差")
    
    return matched, unmatched_json, unmatched_dmstrack, errors

def visualize_comparison(json_dets, dmstrack_dets, matched, unmatched_json, unmatched_dmstrack, 
                        output_path: Path, frame_id: int):
    """可视化对比结果"""
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # 左图：俯视图（XY平面）
    ax1 = axes[0]
    ax1.set_aspect('equal')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_title(f'Frame {frame_id} - Top View (XY plane)')
    ax1.grid(True, alpha=0.3)
    
    # 绘制匹配的检测框
    for json_idx, dmstrack_idx in matched:
        json_det = json_dets[json_idx]
        dmstrack_det = dmstrack_dets[dmstrack_idx]
        
        # JSON 检测框（绿色）
        draw_bbox_2d(ax1, json_det, 'green', 'JSON')
        # DMSTrack 检测框（蓝色）
        draw_bbox_2d(ax1, dmstrack_det, 'blue', 'DMSTrack')
        # 连接线
        ax1.plot([json_det['x'], dmstrack_det['x']], 
                [json_det['y'], dmstrack_det['y']], 
                'r--', alpha=0.3, linewidth=1)
    
    # 绘制未匹配的 JSON 检测框（红色）
    for idx in unmatched_json:
        draw_bbox_2d(ax1, json_dets[idx], 'red', 'Unmatched JSON')
    
    # 绘制未匹配的 DMSTrack 检测框（橙色）
    for idx in unmatched_dmstrack:
        draw_bbox_2d(ax1, dmstrack_dets[idx], 'orange', 'Unmatched DMSTrack')
    
    ax1.legend(loc='upper right')
    
    # 右图：侧视图（XZ平面）
    ax2 = axes[1]
    ax2.set_aspect('equal')
    ax2.set_xlabel('X (m)')
    ax2.set_ylabel('Z (m)')
    ax2.set_title(f'Frame {frame_id} - Side View (XZ plane)')
    ax2.grid(True, alpha=0.3)
    
    # 绘制匹配的检测框
    for json_idx, dmstrack_idx in matched:
        json_det = json_dets[json_idx]
        dmstrack_det = dmstrack_dets[dmstrack_idx]
        
        # JSON 检测框（绿色）
        draw_bbox_2d_side(ax2, json_det, 'green', 'JSON')
        # DMSTrack 检测框（蓝色）
        draw_bbox_2d_side(ax2, dmstrack_det, 'blue', 'DMSTrack')
        # 连接线
        ax2.plot([json_det['x'], dmstrack_det['x']], 
                [json_det['z'], dmstrack_det['z']], 
                'r--', alpha=0.3, linewidth=1)
    
    # 绘制未匹配的检测框
    for idx in unmatched_json:
        draw_bbox_2d_side(ax2, json_dets[idx], 'red', 'Unmatched JSON')
    for idx in unmatched_dmstrack:
        draw_bbox_2d_side(ax2, dmstrack_dets[idx], 'orange', 'Unmatched DMSTrack')
    
    ax2.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✅ 可视化结果已保存到: {output_path}")

def draw_bbox_2d(ax, det, color, label):
    """在俯视图中绘制2D边界框"""
    x, y = det['x'], det['y']
    l, w = det['l'], det['w']
    ry = det['ry']
    
    # 计算四个角点（在局部坐标系中）
    corners_local = np.array([
        [-l/2, -w/2],
        [l/2, -w/2],
        [l/2, w/2],
        [-l/2, w/2],
        [-l/2, -w/2],  # 闭合
    ])
    
    # 旋转
    cos_r = np.cos(ry)
    sin_r = np.sin(ry)
    R = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
    corners_rotated = corners_local @ R.T
    
    # 平移
    corners_world = corners_rotated + np.array([x, y])
    
    # 绘制边界框
    ax.plot(corners_world[:, 0], corners_world[:, 1], color=color, linewidth=2, label=label if label else None)
    
    # 绘制中心点和朝向箭头
    ax.scatter(x, y, color=color, s=50, zorder=5)
    arrow_length = l / 2
    ax.arrow(x, y, arrow_length * np.cos(ry), arrow_length * np.sin(ry),
             head_width=0.3, head_length=0.3, fc=color, ec=color, zorder=5)

def draw_bbox_2d_side(ax, det, color, label):
    """在侧视图中绘制2D边界框"""
    x, z = det['x'], det['z']
    l, h = det['l'], det['h']
    ry = det['ry']
    
    # 计算四个角点（在局部坐标系中，XZ平面）
    corners_local = np.array([
        [-l/2, -h/2],
        [l/2, -h/2],
        [l/2, h/2],
        [-l/2, h/2],
        [-l/2, -h/2],  # 闭合
    ])
    
    # 旋转（只考虑XZ平面的旋转）
    cos_r = np.cos(ry)
    sin_r = np.sin(ry)
    R = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
    corners_rotated = corners_local @ R.T
    
    # 平移
    corners_world = corners_rotated + np.array([x, z])
    
    # 绘制边界框
    ax.plot(corners_world[:, 0], corners_world[:, 1], color=color, linewidth=2, label=label if label else None)
    
    # 绘制中心点
    ax.scatter(x, z, color=color, s=50, zorder=5)

def main():
    parser = argparse.ArgumentParser(description='验证 CenterPoint JSON 到 DMSTrack 格式转换')
    parser.add_argument('--json-dir', type=Path, required=True,
                        help='JSON 检测结果目录')
    parser.add_argument('--dmstrack-file', type=Path, required=True,
                        help='转换后的 DMSTrack 格式文件路径')
    parser.add_argument('--output-dir', type=Path, default=Path('conversion_verification'),
                        help='可视化结果输出目录')
    parser.add_argument('--score-thr', type=float, default=0.2,
                        help='检测分数阈值')
    parser.add_argument('--frames', type=str, default='0,10,20,30',
                        help='要验证的帧ID列表，用逗号分隔（默认: 0,10,20,30）')
    
    args = parser.parse_args()
    
    # 创建输出目录
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # 解析帧ID列表
    frame_ids = [int(f.strip()) for f in args.frames.split(',')]
    
    # 获取所有 JSON 文件
    json_files = sorted(args.json_dir.glob("*.json"))
    if not json_files:
        print(f"❌ 在 {args.json_dir} 中未找到 JSON 文件")
        return
    
    print(f"找到 {len(json_files)} 个 JSON 文件")
    print(f"将验证帧: {frame_ids}")
    
    # 验证每一帧
    all_errors = defaultdict(list)
    
    for frame_id in frame_ids:
        if frame_id >= len(json_files):
            print(f"⚠️  跳过帧 {frame_id}（超出范围）")
            continue
        
        json_file = json_files[frame_id]
        print(f"\n处理帧 {frame_id}: {json_file.name}")
        
        # 加载 JSON 检测结果
        json_dets = load_json_detection(json_file, args.score_thr)
        
        # 加载 DMSTrack 检测结果
        dmstrack_dets = load_dmstrack_detection(args.dmstrack_file, frame_id)
        
        # 对比
        matched, unmatched_json, unmatched_dmstrack, errors = compare_detections(
            json_dets, dmstrack_dets, frame_id
        )
        
        # 收集所有误差
        for error_type, error_list in errors.items():
            if error_type != 'class':
                all_errors[error_type].extend(error_list)
        
        # 可视化
        output_path = args.output_dir / f"frame_{frame_id:04d}_comparison.png"
        visualize_comparison(json_dets, dmstrack_dets, matched, unmatched_json, unmatched_dmstrack,
                            output_path, frame_id)
    
    # 打印总体统计
    print(f"\n{'='*60}")
    print("总体统计")
    print(f"{'='*60}")
    for error_type, error_list in all_errors.items():
        if error_list:
            mean_error = np.mean(error_list)
            max_error = np.max(error_list)
            std_error = np.std(error_list)
            print(f"{error_type}:")
            print(f"  平均误差: {mean_error:.6f}")
            print(f"  标准差: {std_error:.6f}")
            print(f"  最大误差: {max_error:.6f}")
        else:
            print(f"{error_type}: ✅ 无误差")
    
    print(f"\n✅ 验证完成！可视化结果保存在: {args.output_dir}")

if __name__ == '__main__':
    main()


