#!/usr/bin/env python3
"""
生成 CenterPoint 检测结果的可视化视频，包含点云和3D边界框
类似 SimpleTrack 的可视化风格
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
import open3d as o3d

# Add paths
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'AB3DMOT'))
sys.path.insert(0, str(project_root / 'AB3DMOT' / 'Xinshuo_PyToolbox'))

from AB3DMOT.AB3DMOT_libs.box import Box3D

# nuScenes 类别ID到名称的映射
CLASS_ID_TO_NAME = {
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

def load_point_cloud_from_file(lidar_path: Path) -> Optional[np.ndarray]:
    """直接从文件加载点云数据"""
    try:
        if not lidar_path.exists():
            return None
        
        # 加载点云 (nuScenes点云格式: x, y, z, intensity, ring_index)
        points = np.fromfile(str(lidar_path), dtype=np.float32)
        if points.size % 5 == 0:
            points = points.reshape(-1, 5)[:, :4]  # 只取前4个维度: x, y, z, intensity
        elif points.size % 4 == 0:
            points = points.reshape(-1, 4)
        else:
            print(f"Warning: Unexpected point cloud format in {lidar_path}")
            return None
        
        return points
    except Exception as e:
        print(f"Warning: Failed to load point cloud from {lidar_path}: {e}")
        return None


def load_centerpoint_detections(json_dir: Path, score_thr: float = 0.2) -> Dict[int, List[Box3D]]:
    """加载 CenterPoint JSON 格式的检测结果
    
    Args:
        json_dir: JSON 文件目录
        score_thr: 分数阈值
    
    Returns:
        Dict[frame_idx, List[Box3D]]
    """
    results = {}
    
    # 获取所有 JSON 文件并按文件名排序
    json_files = sorted(json_dir.glob("*.json"))
    
    for frame_idx, json_file in enumerate(json_files):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            labels_3d = data.get('labels_3d', [])
            scores_3d = data.get('scores_3d', [])
            bboxes_3d = data.get('bboxes_3d', [])
            
            if len(labels_3d) != len(scores_3d) or len(labels_3d) != len(bboxes_3d):
                continue
            
            results[frame_idx] = []
            for label, score, bbox in zip(labels_3d, scores_3d, bboxes_3d):
                # 过滤低分检测
                if score < score_thr:
                    continue
                
                # 解析 bbox: [x, y, z, dx, dy, dz, heading, ...]
                if len(bbox) < 7:
                    continue
                
                x, y, z = float(bbox[0]), float(bbox[1]), float(bbox[2])
                dx, dy, dz = float(bbox[3]), float(bbox[4]), float(bbox[5])  # dx=length, dy=width, dz=height
                heading = float(bbox[6])  # yaw angle
                
                # 创建 Box3D 对象
                box = Box3D()
                box.x, box.y, box.z = x, y, z
                box.l, box.w, box.h = dx, dy, dz  # length, width, height
                box.ry = heading  # yaw angle (已经是弧度)
                box.s = score  # detection score
                box.id = int(label)  # 使用类别ID作为临时ID（检测结果没有track_id）
                
                results[frame_idx].append(box)
        except Exception as e:
            print(f"Warning: Failed to load {json_file}: {e}")
            continue
    
    return results


def box3d_to_corners(box: Box3D) -> np.ndarray:
    """将Box3D转换为8个角点"""
    # 计算旋转矩阵
    cos_yaw = np.cos(box.ry)
    sin_yaw = np.sin(box.ry)
    R = np.array([
        [cos_yaw, -sin_yaw, 0],
        [sin_yaw, cos_yaw, 0],
        [0, 0, 1]
    ])
    
    # 8个角点的局部坐标
    l, w, h = box.l, box.w, box.h
    corners_local = np.array([
        [-l/2, -w/2, -h/2],
        [l/2, -w/2, -h/2],
        [l/2, w/2, -h/2],
        [-l/2, w/2, -h/2],
        [-l/2, -w/2, h/2],
        [l/2, -w/2, h/2],
        [l/2, w/2, h/2],
        [-l/2, w/2, h/2]
    ])
    
    # 旋转和平移
    corners = (R @ corners_local.T).T + np.array([box.x, box.y, box.z])
    
    return corners


def create_box_lineset(corners: np.ndarray, color: Tuple[float, float, float]) -> o3d.geometry.LineSet:
    """创建边界框的线集"""
    # 定义12条边
    lines = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # 底面
        [4, 5], [5, 6], [6, 7], [7, 4],  # 顶面
        [0, 4], [1, 5], [2, 6], [3, 7]   # 垂直边
    ]
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(corners)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([color] * len(lines))
    
    return line_set


def create_direction_arrow(box: Box3D, color: Tuple[float, float, float], 
                          arrow_length: Optional[float] = None,
                          use_bright_color: bool = True) -> o3d.geometry.LineSet:
    """创建方向箭头，从bbox中心指向yaw角方向"""
    # 计算箭头长度
    if arrow_length is None:
        arrow_length = box.l * 1.2
    
    # box中心点
    center = np.array([box.x, box.y, box.z])
    
    # 计算方向向量（基于yaw角）
    yaw = box.ry
    direction = np.array([np.cos(yaw), np.sin(yaw), 0])
    
    # 箭头起点（从box前方边缘开始）
    start_offset = direction * (box.l * 0.5)
    start = center + start_offset
    
    # 箭头终点
    end = start + direction * arrow_length
    
    # 箭头头部
    arrow_head_width = arrow_length * 0.3
    arrow_head_length = arrow_length * 0.25
    
    # 计算垂直方向
    perp = np.array([-np.sin(yaw), np.cos(yaw), 0])
    
    # 箭头头部的三个点
    head_base = end - direction * arrow_head_length
    head_left = head_base + perp * arrow_head_width / 2
    head_right = head_base - perp * arrow_head_width / 2
    
    # 创建点集
    points = np.array([
        start,      # 0: 起点
        end,        # 1: 箭头尖端
        head_left,  # 2: 箭头左侧
        head_right  # 3: 箭头右侧
    ])
    
    # 创建线条
    lines = [
        [0, 1],  # 主箭头线
        [1, 2],  # 箭头头部左侧
        [1, 3],  # 箭头头部右侧
        [2, 3]   # 箭头头部底部
    ]
    
    # 使用明亮的颜色
    if use_bright_color:
        arrow_color = (1.0, 1.0, 0.0)  # 黄色
    else:
        arrow_color = color
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([arrow_color] * len(lines))
    
    return line_set


def get_detection_color(class_id: int, score: float) -> Tuple[float, float, float]:
    """根据类别ID和分数生成颜色"""
    # 类别颜色映射
    class_colors = {
        0: (1.0, 0.0, 0.0),    # car: 红色
        1: (0.0, 1.0, 0.0),    # pedestrian: 绿色
        2: (0.0, 0.0, 1.0),    # truck: 蓝色
        3: (1.0, 1.0, 0.0),    # bus: 黄色
        4: (1.0, 0.0, 1.0),    # trailer: 紫色
        5: (0.0, 1.0, 1.0),    # construction_vehicle: 青色
        7: (1.0, 0.5, 0.0),    # motorcycle: 橙色
        8: (0.5, 0.0, 1.0),    # bicycle: 紫蓝色
    }
    
    base_color = class_colors.get(class_id, (0.5, 0.5, 0.5))  # 默认灰色
    
    # 根据分数调整亮度（分数越高越亮）
    brightness = 0.5 + score * 0.5
    color = tuple(c * brightness for c in base_color)
    
    return color


def create_grid_lineset(center: Tuple[float, float, float], 
                        range_m: float, 
                        grid_size: float = 10.0,
                        center_x: float = 0.0,
                        center_y: float = 0.0) -> o3d.geometry.LineSet:
    """创建网格线集（固定在指定z高度）"""
    cx, cy, cz = center
    z = cz  # 使用固定的z坐标，避免闪烁
    
    # 计算网格范围（相对于center_x和center_y）
    min_x = center_x - range_m
    max_x = center_x + range_m
    min_y = center_y - range_m
    max_y = center_y + range_m
    
    points = []
    lines = []
    
    # 垂直线（x方向）
    x = min_x
    idx = 0
    while x <= max_x:
        points.append([x, min_y, z])
        points.append([x, max_y, z])
        lines.append([idx, idx + 1])
        idx += 2
        x += grid_size
    
    # 水平线（y方向）
    y = min_y
    while y <= max_y:
        points.append([min_x, y, z])
        points.append([max_x, y, z])
        lines.append([idx, idx + 1])
        idx += 2
        y += grid_size
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.array(points))
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([(0.3, 0.3, 0.3)] * len(lines))
    
    return line_set


def create_axis_lineset(center: Tuple[float, float, float],
                        length: float = 5.0,
                        center_x: float = 0.0,
                        center_y: float = 0.0) -> o3d.geometry.LineSet:
    """创建坐标轴线集（固定在指定z高度）"""
    cx, cy, cz = center
    z = cz  # 使用固定的z坐标
    
    points = [
        [center_x, center_y, z],           # 原点
        [center_x + length, center_y, z],  # X轴
        [center_x, center_y + length, z],  # Y轴
        [center_x, center_y, z + length],  # Z轴
    ]
    
    lines = [
        [0, 1],  # X轴（红色）
        [0, 2],  # Y轴（绿色）
        [0, 3],  # Z轴（蓝色）
    ]
    
    colors = [
        [1.0, 0.0, 0.0],  # X轴：红色
        [0.0, 1.0, 0.0],  # Y轴：绿色
        [0.0, 0.0, 1.0],  # Z轴：蓝色
    ]
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.array(points))
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector(colors)
    
    return line_set


def visualize_frame(points: np.ndarray, 
                   boxes: List[Box3D],
                   output_path: Path,
                   frame_idx: int,
                   scene_name: str,
                   range_m: float = 50.0,
                   center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                   show_grid: bool = True) -> bool:
    """可视化单帧点云和检测框"""
    try:
        # 创建Open3D可视化器
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=1920, height=1080)
        
        # 添加点云
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points[:, :3])
        if points.shape[1] >= 4:
            # 使用强度作为颜色
            intensities = points[:, 3]
            intensities_norm = (intensities - intensities.min()) / (intensities.max() - intensities.min() + 1e-6)
            colors = np.column_stack([intensities_norm, intensities_norm, intensities_norm])
            pcd.colors = o3d.utility.Vector3dVector(colors)
        vis.add_geometry(pcd)
        
        # 添加检测框
        for box in boxes:
            corners = box3d_to_corners(box)
            color = get_detection_color(box.id, box.s if box.s is not None else 0.5)
            box_lineset = create_box_lineset(corners, color)
            vis.add_geometry(box_lineset)
            
            # 添加方向箭头
            arrow = create_direction_arrow(box, color)
            vis.add_geometry(arrow)
        
        # 添加网格和坐标轴
        if show_grid:
            grid = create_grid_lineset(center, range_m, center_x=center[0], center_y=center[1])
            vis.add_geometry(grid)
            
            axis = create_axis_lineset(center, center_x=center[0], center_y=center[1])
            vis.add_geometry(axis)
        
        # 设置视角
        ctr = vis.get_view_control()
        ctr.set_zoom(0.35)
        ctr.set_lookat(center)
        ctr.set_up([0, 0, 1])
        ctr.set_front([0.5, -0.5, -0.7])
        
        # 固定视角（防止闪烁）
        for _ in range(10):
            ctr.set_zoom(0.35)
            ctr.set_lookat(center)
            ctr.set_up([0, 0, 1])
            ctr.set_front([0.5, -0.5, -0.7])
            vis.poll_events()
            vis.update_renderer()
        
        # 保存图像
        vis.capture_screen_image(str(output_path))
        vis.destroy_window()
        
        return True
    except Exception as e:
        print(f"Error visualizing frame {frame_idx}: {e}")
        return False


def create_video_from_images(images_dir: Path, output_video: Path, fps: int = 10) -> bool:
    """从图像序列创建视频"""
    images = sorted(images_dir.glob("*.png"))
    if not images:
        return False
    
    # 读取第一张图像获取尺寸
    first_img = cv2.imread(str(images[0]))
    if first_img is None:
        return False
    
    height, width = first_img.shape[:2]
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
    
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is not None:
            out.write(img)
    
    out.release()
    return True


def main():
    parser = argparse.ArgumentParser(description='Generate CenterPoint detection visualization video with point cloud')
    parser.add_argument('--json-dir', type=str, required=True,
                        help='Directory containing CenterPoint JSON detection files')
    parser.add_argument('--pointcloud-dir', type=str, required=True,
                        help='Directory containing point cloud files (.pcd.bin or .bin)')
    parser.add_argument('--output-dir', type=str, default='analysis/centerpoint_videos',
                        help='Output directory for video and frames')
    parser.add_argument('--fps', type=int, default=10,
                        help='Video FPS')
    parser.add_argument('--max-frames', type=int, default=None,
                        help='Maximum number of frames to visualize')
    parser.add_argument('--score-thr', type=float, default=0.2,
                        help='Detection score threshold')
    parser.add_argument('--no-grid', action='store_true',
                        help='Hide grid lines and axis')
    parser.add_argument('--range', type=float, default=50.0,
                        help='Display range in meters')
    parser.add_argument('--center-x', type=float, default=0.0,
                        help='Center X coordinate')
    parser.add_argument('--center-y', type=float, default=0.0,
                        help='Center Y coordinate')
    parser.add_argument('--center-z', type=float, default=0.0,
                        help='Center Z coordinate')
    
    args = parser.parse_args()
    
    # 加载检测结果
    json_dir = Path(args.json_dir)
    if not json_dir.exists():
        print(f"Error: JSON directory not found: {json_dir}")
        return
    
    print(f"Loading detections from {json_dir}...")
    detections = load_centerpoint_detections(json_dir, score_thr=args.score_thr)
    print(f"Loaded {len(detections)} frames with detections")
    
    # 加载点云文件映射
    pointcloud_dir = Path(args.pointcloud_dir)
    if not pointcloud_dir.exists():
        print(f"Error: Point cloud directory not found: {pointcloud_dir}")
        return
    
    # 获取所有点云文件并按文件名排序
    lidar_files = sorted(pointcloud_dir.glob("*.pcd.bin"))
    if not lidar_files:
        lidar_files = sorted(pointcloud_dir.glob("*.bin"))
    
    if not lidar_files:
        print(f"Error: No point cloud files found in {pointcloud_dir}")
        return
    
    print(f"Found {len(lidar_files)} point cloud files")
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(exist_ok=True)
    
    # 处理每一帧
    frame_indices = sorted(detections.keys())
    if args.max_frames:
        frame_indices = frame_indices[:args.max_frames]
    
    print(f"Processing {len(frame_indices)} frames...")
    
    success_count = 0
    for i, frame_idx in enumerate(frame_indices):
        print(f"Processing frame {frame_idx} ({i+1}/{len(frame_indices)})...")
        
        boxes = detections[frame_idx]
        
        # 加载点云（使用索引匹配）
        if i < len(lidar_files):
            lidar_file = lidar_files[i]
            points = load_point_cloud_from_file(lidar_file)
        else:
            print(f"Warning: No point cloud file for frame {frame_idx}")
            continue
        
        if points is None or len(points) == 0:
            print(f"Warning: No point cloud data for frame {frame_idx}")
            continue
        
        # 可视化
        frame_path = frames_dir / f"frame_{frame_idx:06d}.png"
        center = (args.center_x, args.center_y, args.center_z)
        if visualize_frame(points, boxes, frame_path, frame_idx, "centerpoint",
                          range_m=args.range, center=center, show_grid=not args.no_grid):
            success_count += 1
    
    print(f"Successfully processed {success_count}/{len(frame_indices)} frames")
    
    # 创建视频
    if success_count > 0:
        output_video = output_dir / "centerpoint_detection.mp4"
        print(f"Creating video from {success_count} frames...")
        if create_video_from_images(frames_dir, output_video, args.fps):
            print(f"✅ Video saved to: {output_video}")
        else:
            print("❌ Failed to create video")
    else:
        print("❌ No frames processed successfully")


if __name__ == '__main__':
    main()






