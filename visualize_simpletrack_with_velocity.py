#!/usr/bin/env python3
"""
生成 SimpleTrack 跟踪结果的可视化视频，包含点云、3D边界框和速度信息
在边界框上方显示速度向量箭头，箭头颜色表示速度大小
"""

import argparse
import os
import sys
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
from nuscenes import NuScenes
from pyquaternion import Quaternion
import open3d as o3d

# Add paths for SimpleTrack
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'SimpleTrack'))
sys.path.insert(0, str(project_root / 'SimpleTrack' / 'mot_3d'))

from mot_3d.data_protos import BBox


def transform_matrix(translation: np.ndarray = np.array([0, 0, 0]),
                     rotation: np.ndarray = np.array([1, 0, 0, 0]),
                     inverse: bool = False) -> np.ndarray:
    """创建变换矩阵"""
    tm = np.eye(4)
    rotation = Quaternion(rotation)
    
    if inverse:
        rot_inv = rotation.rotation_matrix.T
        trans = np.transpose(-np.array(translation))
        tm[:3, :3] = rot_inv
        tm[:3, 3] = rot_inv.dot(trans)
    else:
        tm[:3, :3] = rotation.rotation_matrix
        tm[:3, 3] = np.transpose(np.array(translation))
    return tm


def world_to_lidar(ego_matrix, calib_trans, calib_rot, bbox_global: BBox) -> BBox:
    """将全局坐标的bbox转换到LIDAR坐标系"""
    from copy import deepcopy
    
    # 获取bbox的2D角点（底部4个角点）
    center = np.array([bbox_global.x, bbox_global.y, bbox_global.z])
    l, w, h = bbox_global.l, bbox_global.w, bbox_global.h
    yaw = bbox_global.o
    
    # 计算旋转矩阵
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    R = np.array([
        [cos_yaw, -sin_yaw, 0],
        [sin_yaw, cos_yaw, 0],
        [0, 0, 1]
    ])
    
    # 4个底部角点的局部坐标
    corners_local = np.array([
        [-l/2, -w/2, 0],
        [l/2, -w/2, 0],
        [l/2, w/2, 0],
        [-l/2, w/2, 0]
    ])
    
    # 旋转并平移到全局坐标
    corners_global = (R @ corners_local.T).T + center
    
    # 转换到LIDAR坐标系
    # 1. 全局 -> 自车
    ego_inv = np.linalg.inv(ego_matrix)
    corners_ego = (ego_inv[:3, :3] @ corners_global.T).T + ego_inv[:3, 3]
    
    # 2. 自车 -> LIDAR
    calib_rot_quat = Quaternion(calib_rot)
    calib_rot_matrix = calib_rot_quat.rotation_matrix.T  # 转置因为要反向旋转
    corners_lidar = (calib_rot_matrix @ (corners_ego - calib_trans).T).T
    
    # 计算新的中心点和yaw
    center_lidar = np.mean(corners_lidar, axis=0)
    
    # 计算yaw（使用前两个角点的方向）
    edge_vec = corners_lidar[1] - corners_lidar[0]
    yaw_lidar = np.arctan2(edge_vec[1], edge_vec[0])
    
    # 创建LIDAR坐标系的bbox
    bbox_lidar = deepcopy(bbox_global)
    bbox_lidar.x, bbox_lidar.y, bbox_lidar.z = center_lidar[0], center_lidar[1], center_lidar[2]
    bbox_lidar.o = yaw_lidar
    
    return bbox_lidar


def load_simpletrack_results(summary_file: Path, 
                            data_folder: Optional[Path] = None,
                            scene_name: Optional[str] = None) -> Dict[int, List[Tuple[BBox, int, str]]]:
    """加载SimpleTrack跟踪结果文件
    
    Args:
        summary_file: SimpleTrack结果文件路径
        data_folder: SimpleTrack预处理数据文件夹（用于坐标转换）
        scene_name: 场景名称（用于加载ego和calib信息）
    
    Returns:
        Dict[frame_idx, List[(bbox, track_id, state)]]
        bbox是LIDAR坐标系的BBox对象
    """
    results = {}
    if not summary_file.exists():
        return results
    
    data = np.load(summary_file, allow_pickle=True)
    ids = data['ids']
    bboxes = data['bboxes']
    states = data['states']
    
    num_frames = len(ids)
    
    # 加载ego和calib信息用于坐标转换
    ego_info = None
    calib_info = None
    if data_folder and scene_name:
        ego_file = data_folder / "ego_info" / f"{scene_name}.npz"
        calib_file = data_folder / "calib_info" / f"{scene_name}.npz"
        if ego_file.exists() and calib_file.exists():
            ego_info = np.load(ego_file, allow_pickle=True)
            calib_info = np.load(calib_file, allow_pickle=True)
            print(f"Loaded ego and calib info for coordinate transformation")
    
    for frame_idx in range(num_frames):
        frame_ids = ids[frame_idx]
        frame_bboxes = bboxes[frame_idx]
        frame_states = states[frame_idx]
        
        if len(frame_ids) == 0:
            continue
        
        results[frame_idx] = []
        for i in range(len(frame_ids)):
            bbox = frame_bboxes[i]
            track_id = frame_ids[i]
            state = frame_states[i] if i < len(frame_states) else 'alive'
            
            # 确保bbox是BBox对象
            if isinstance(bbox, np.ndarray):
                # 如果是数组，转换为BBox对象
                # 格式: [x, y, z, o, l, w, h] 或 [x, y, z, o, l, w, h, s]
                if len(bbox) >= 7:
                    bbox_obj = BBox()
                    bbox_obj.x, bbox_obj.y, bbox_obj.z = bbox[0], bbox[1], bbox[2]
                    bbox_obj.o = bbox[3]  # orientation
                    bbox_obj.l, bbox_obj.w, bbox_obj.h = bbox[4], bbox[5], bbox[6]
                    if len(bbox) >= 8:
                        bbox_obj.s = bbox[7]  # score
                    bbox = bbox_obj
            elif isinstance(bbox, list):
                # 如果是列表，转换为BBox对象
                if len(bbox) >= 7:
                    bbox_obj = BBox()
                    bbox_obj.x, bbox_obj.y, bbox_obj.z = float(bbox[0]), float(bbox[1]), float(bbox[2])
                    bbox_obj.o = float(bbox[3])
                    bbox_obj.l, bbox_obj.w, bbox_obj.h = float(bbox[4]), float(bbox[5]), float(bbox[6])
                    if len(bbox) >= 8:
                        bbox_obj.s = float(bbox[7])
                    bbox = bbox_obj
            
            # 如果bbox是全局坐标，需要转换到LIDAR坐标
            # 检查坐标范围判断是否是全局坐标（通常全局坐标 > 100）
            if bbox.x > 100 or bbox.y > 100:
                # 需要转换到LIDAR坐标
                if ego_info is not None and calib_info is not None:
                    try:
                        ego_vec = ego_info[str(frame_idx)]
                        calib_vec = calib_info[str(frame_idx)]
                        
                        ego_matrix = transform_matrix(ego_vec[:3], ego_vec[3:])
                        calib_trans = calib_vec[:3]
                        calib_rot = calib_vec[3:]
                        
                        bbox = world_to_lidar(ego_matrix, calib_trans, calib_rot, bbox)
                    except Exception as e:
                        print(f"Warning: Failed to transform bbox for frame {frame_idx}: {e}")
                        # 如果转换失败，尝试简单的偏移（不准确，但可以显示）
                        # 这里假设场景中心在(600, 1600)附近
                        bbox.x -= 600.0
                        bbox.y -= 1600.0
            
            results[frame_idx].append((bbox, track_id, state))
    
    return results


def load_velocities(velocity_file: Path) -> Dict[int, List[List[float]]]:
    """加载速度数据"""
    if not velocity_file.exists():
        return {}
    
    data = np.load(velocity_file, allow_pickle=True)
    velocities = data['velocities']
    
    # 转换为字典格式: {frame_idx: [vel1, vel2, ...]}
    result = {}
    for frame_idx, frame_velocities in enumerate(velocities):
        result[frame_idx] = frame_velocities
    
    return result


def load_point_cloud_from_file(lidar_path: Path) -> Optional[np.ndarray]:
    """直接从文件加载点云数据"""
    try:
        if not lidar_path.exists():
            return None
        
        points = np.fromfile(str(lidar_path), dtype=np.float32)
        if points.size % 5 == 0:
            points = points.reshape(-1, 5)[:, :4]
        elif points.size % 4 == 0:
            points = points.reshape(-1, 4)
        else:
            return None
        
        return points
    except Exception as e:
        return None


def bbox_to_corners(bbox: BBox) -> np.ndarray:
    """将BBox转换为8个角点"""
    center = np.array([bbox.x, bbox.y, bbox.z])
    
    cos_yaw = np.cos(bbox.o)
    sin_yaw = np.sin(bbox.o)
    R = np.array([
        [cos_yaw, -sin_yaw, 0],
        [sin_yaw, cos_yaw, 0],
        [0, 0, 1]
    ])
    
    l, w, h = bbox.l, bbox.w, bbox.h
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
    
    corners = (R @ corners_local.T).T + center
    return corners


def create_box_lineset(corners: np.ndarray, color: Tuple[float, float, float]) -> o3d.geometry.LineSet:
    """创建边界框的线集"""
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


def create_direction_arrow(bbox: BBox, color: Tuple[float, float, float] = (1.0, 1.0, 0.0),
                          arrow_length: Optional[float] = None,
                          use_bright_color: bool = True) -> o3d.geometry.LineSet:
    """创建方向箭头，从bbox中心指向yaw角方向
    
    Args:
        bbox: 边界框对象
        color: 箭头颜色（如果use_bright_color=True，则使用明亮的黄色）
        arrow_length: 箭头长度（如果为None，则使用bbox长度的1.2倍）
        use_bright_color: 是否使用明亮的颜色
    
    Returns:
        LineSet对象，包含箭头线条
    """
    # 计算箭头长度
    if arrow_length is None:
        arrow_length = bbox.l * 1.2
    
    # bbox中心点
    center = np.array([bbox.x, bbox.y, bbox.z])
    
    # 计算方向向量（基于yaw角）
    yaw = bbox.o
    direction = np.array([np.cos(yaw), np.sin(yaw), 0])  # 水平方向
    
    # 箭头起点（从bbox前方边缘开始）
    start_offset = direction * (bbox.l * 0.5)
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


def create_velocity_arrow(bbox: BBox, velocity: List[float], scale: float = 0.5) -> Optional[o3d.geometry.LineSet]:
    """
    创建速度箭头，从 bbox 顶部中心指向速度方向
    
    Args:
        bbox: 边界框
        velocity: 速度向量 [vx, vy, vz] 或 [vx, vy]
        scale: 速度箭头缩放因子（米/秒 -> 米），默认 0.5 表示 1 m/s = 0.5 米箭头长度
    
    Returns:
        LineSet 对象或 None
    """
    center = np.array([bbox.x, bbox.y, bbox.z])
    
    # 速度向量
    if len(velocity) >= 2:
        vx, vy = velocity[0], velocity[1]
        vz = velocity[2] if len(velocity) >= 3 else 0.0
    else:
        return None
    
    # 计算速度大小
    speed = np.sqrt(vx**2 + vy**2 + vz**2)
    
    if speed < 0.1:  # 速度太小，不显示箭头
        return None
    
    # 速度方向（归一化）
    direction = np.array([vx, vy, vz])
    direction = direction / speed
    
    # 箭头长度（速度大小 * 缩放因子）
    arrow_length = speed * scale
    
    # 箭头起点（bbox 顶部中心）
    start = center + np.array([0, 0, bbox.h / 2])
    
    # 箭头终点
    end = start + direction * arrow_length
    
    # 箭头头部尺寸
    arrow_head_length = max(arrow_length * 0.2, 0.5)  # 至少 0.5 米
    arrow_head_width = max(arrow_length * 0.15, 0.3)    # 至少 0.3 米
    
    # 计算垂直方向（用于箭头头部）
    if abs(direction[2]) < 0.9:
        perp = np.cross(direction, [0, 0, 1])
    else:
        perp = np.cross(direction, [1, 0, 0])
    perp = perp / (np.linalg.norm(perp) + 1e-6)
    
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
    
    # 速度颜色：根据速度大小着色（蓝色->绿色->黄色->红色）
    # 速度范围：0-20 m/s (0-72 km/h)
    speed_normalized = min(speed / 20.0, 1.0)
    if speed_normalized < 0.25:
        # 蓝色到青色 (0-5 m/s)
        color = (0.0, speed_normalized * 4, 1.0)
    elif speed_normalized < 0.5:
        # 青色到绿色 (5-10 m/s)
        color = (0.0, 1.0, 1.0 - (speed_normalized - 0.25) * 4)
    elif speed_normalized < 0.75:
        # 绿色到黄色 (10-15 m/s)
        color = ((speed_normalized - 0.5) * 4, 1.0, 0.0)
    else:
        # 黄色到红色 (15-20+ m/s)
        color = (1.0, 1.0 - (speed_normalized - 0.75) * 4, 0.0)
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([color] * len(lines))
    
    return line_set


def create_grid_lineset(center: Tuple[float, float, float], 
                        range_m: float, 
                        grid_size: float = 10.0,
                        center_x: float = 0.0,
                        center_y: float = 0.0) -> o3d.geometry.LineSet:
    """创建网格线集"""
    cx, cy, cz = center
    z = cz
    
    min_x = center_x - range_m
    max_x = center_x + range_m
    min_y = center_y - range_m
    max_y = center_y + range_m
    
    points = []
    lines = []
    
    # 垂直线
    x = min_x
    idx = 0
    while x <= max_x:
        points.append([x, min_y, z])
        points.append([x, max_y, z])
        lines.append([idx, idx + 1])
        idx += 2
        x += grid_size
    
    # 水平线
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
    """创建坐标轴线集"""
    cx, cy, cz = center
    z = cz
    
    points = [
        [center_x, center_y, z],
        [center_x + length, center_y, z],
        [center_x, center_y + length, z],
        [center_x, center_y, z + length],
    ]
    
    lines = [
        [0, 1],  # X轴
        [0, 2],  # Y轴
        [0, 3],  # Z轴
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


def visualize_frame(
    points: np.ndarray,
    boxes_data: List[Tuple[BBox, int, str]],
    frame_velocities: List[List[float]],
    output_path: Path,
    frame_idx: int,
    scene_name: str,
    range_m: float = 50.0,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    show_grid: bool = True,
    velocity_scale: float = 0.5
) -> bool:
    """可视化单帧点云、跟踪框和速度"""
    try:
        # 过滤点云
        mask = (
            (points[:, 0] >= center[0] - range_m) & 
            (points[:, 0] <= center[0] + range_m) &
            (points[:, 1] >= center[1] - range_m) & 
            (points[:, 1] <= center[1] + range_m)
        )
        filtered_points = points[mask]
        
        if len(filtered_points) == 0:
            filtered_points = points
        
        # 检查点云是否为空
        if len(filtered_points) == 0:
            print(f"Warning: No points after filtering for frame {frame_idx}")
            return False
        
        # 创建点云
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(filtered_points[:, :3])
        
        # 根据高度着色
        z_min_fixed = -3.0
        z_max_fixed = 3.0
        z_clipped = np.clip(filtered_points[:, 2], z_min_fixed, z_max_fixed)
        z_normalized = (z_clipped - z_min_fixed) / (z_max_fixed - z_min_fixed + 1e-6)
        colors = np.zeros((len(filtered_points), 3))
        colors[:, 0] = z_normalized
        colors[:, 2] = 1.0 - z_normalized
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
        # 创建可视化器
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=1920, height=1080)
        
        # 设置渲染选项（在添加几何体之前）
        render_option = vis.get_render_option()
        render_option.background_color = np.array([0.1, 0.1, 0.1])  # 深灰色背景
        render_option.point_size = 1.5
        
        # 添加点云
        vis.add_geometry(pcd)
        
        # 先更新一次，让Open3D计算初始边界框
        vis.poll_events()
        vis.update_renderer()
        
        # 添加边界框、方向箭头和速度箭头
        for i, (bbox, track_id, state) in enumerate(boxes_data):
            # 创建边界框
            corners = bbox_to_corners(bbox)
            box_color = (1.0, 0.0, 0.0)  # 红色
            box_lineset = create_box_lineset(corners, box_color)
            vis.add_geometry(box_lineset)
            
            # 添加方向箭头（黄色，表示目标朝向）
            direction_arrow = create_direction_arrow(bbox, box_color, use_bright_color=True)
            vis.add_geometry(direction_arrow)
            
            # 添加速度箭头（彩色，表示速度大小和方向）
            if i < len(frame_velocities) and len(frame_velocities[i]) >= 2:
                velocity = frame_velocities[i]
                velocity_arrow = create_velocity_arrow(bbox, velocity, scale=velocity_scale)
                if velocity_arrow:
                    vis.add_geometry(velocity_arrow)
        
        # 添加网格和坐标轴
        if show_grid:
            grid = create_grid_lineset(center, range_m, center_x=center[0], center_y=center[1])
            vis.add_geometry(grid)
            
            axis = create_axis_lineset(center, center_x=center[0], center_y=center[1])
            vis.add_geometry(axis)
        
        # 设置视角（参考 visualize_simpletrack_with_pointcloud.py 的实现）
        ctr = vis.get_view_control()
        
        # 使用与 visualize_simpletrack_with_pointcloud.py 相同的视角设置
        ctr.set_front([0, 0, -1])  # 相机朝向Z轴负方向（向下）
        ctr.set_lookat(list(center))  # 看向中心点
        ctr.set_up([0, 1, 0])  # Y轴向上（在屏幕坐标系中）
        
        # 使用固定的缩放值，确保每帧一致
        fixed_zoom = 0.35
        ctr.set_zoom(fixed_zoom)
        
        # 强制应用视图参数：多次更新以确保参数生效
        # 关键：每次更新后强制重置zoom值，防止Open3D自动调整
        for _ in range(10):  # 增加更新次数，确保视图完全固定
            vis.poll_events()
            vis.update_renderer()
            # 每次更新后重新设置，防止被自动调整覆盖
            ctr = vis.get_view_control()
            ctr.set_front([0, 0, -1])
            ctr.set_lookat(list(center))
            ctr.set_up([0, 1, 0])
            # 强制设置zoom值（不检查当前值，直接覆盖以确保固定）
            ctr.set_zoom(fixed_zoom)
        
        # 最终渲染并保存
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(str(output_path), do_render=True)
        vis.destroy_window()
        
        return True
    except Exception as e:
        print(f"Error visualizing frame {frame_idx}: {e}")
        import traceback
        traceback.print_exc()
        return False


def create_video_from_images(images_dir: Path, output_video: Path, fps: int = 10) -> bool:
    """从图像序列创建视频"""
    images = sorted(images_dir.glob("*.png"))
    if not images:
        return False
    
    first_img = cv2.imread(str(images[0]))
    if first_img is None:
        return False
    
    height, width = first_img.shape[:2]
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_video), fourcc, fps, (width, height))
    
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is not None:
            out.write(img)
    
    out.release()
    return True


def main():
    parser = argparse.ArgumentParser(description='Visualize SimpleTrack results with velocity')
    parser.add_argument('--result-file', type=str, required=True,
                        help='SimpleTrack result file (.npz)')
    parser.add_argument('--velocity-file', type=str, required=True,
                        help='Velocity file (.npz) from extract_velocity_from_tracking.py')
    parser.add_argument('--pointcloud-dir', type=str, required=True,
                        help='Point cloud directory (e.g., nusences_mini/samples/LIDAR_TOP_scene0103)')
    parser.add_argument('--token-info', type=str, default=None,
                        help='Token info JSON file (for mapping frame to point cloud files)')
    parser.add_argument('--scene-name', type=str, default='scene-0103',
                        help='Scene name')
    parser.add_argument('--data-folder', type=str, default=None,
                        help='SimpleTrack preprocessed data folder (for coordinate transformation, e.g., SimpleTrack/preprocessed/2hz)')
    parser.add_argument('--output-dir', type=str, default='analysis/simpletrack_velocity_videos',
                        help='Output directory')
    parser.add_argument('--fps', type=int, default=10,
                        help='Video FPS')
    parser.add_argument('--max-frames', type=int, default=None,
                        help='Maximum number of frames to visualize')
    parser.add_argument('--no-grid', action='store_true',
                        help='Hide grid lines')
    parser.add_argument('--range', type=float, default=50.0,
                        help='Display range in meters')
    parser.add_argument('--center-x', type=float, default=0.0,
                        help='Center X coordinate')
    parser.add_argument('--center-y', type=float, default=0.0,
                        help='Center Y coordinate')
    parser.add_argument('--center-z', type=float, default=0.0,
                        help='Center Z coordinate')
    parser.add_argument('--velocity-scale', type=float, default=0.5,
                        help='Velocity arrow scale (meters per m/s, default: 0.5)')
    
    args = parser.parse_args()
    
    # 加载跟踪结果
    result_file = Path(args.result_file)
    if not result_file.exists():
        print(f"Error: Result file not found: {result_file}")
        return
    
    print(f"Loading tracking results from {result_file}...")
    data_folder = Path(args.data_folder) if args.data_folder else None
    tracking_results = load_simpletrack_results(result_file, 
                                                data_folder=data_folder, 
                                                scene_name=args.scene_name)
    print(f"Loaded {len(tracking_results)} frames")
    
    # 加载速度数据
    velocity_file = Path(args.velocity_file)
    if not velocity_file.exists():
        print(f"Error: Velocity file not found: {velocity_file}")
        print("Please run: python SimpleTrack/tools/extract_velocity_from_tracking.py first")
        return
    
    print(f"Loading velocities from {velocity_file}...")
    velocities = load_velocities(velocity_file)
    print(f"Loaded velocities for {len(velocities)} frames")
    
    # 加载点云文件映射
    pointcloud_dir = Path(args.pointcloud_dir)
    if not pointcloud_dir.exists():
        print(f"Error: Point cloud directory not found: {pointcloud_dir}")
        return
    
    # 获取点云文件列表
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
    frame_indices = sorted(tracking_results.keys())
    if args.max_frames:
        frame_indices = frame_indices[:args.max_frames]
    
    print(f"Processing {len(frame_indices)} frames...")
    
    success_count = 0
    for i, frame_idx in enumerate(frame_indices):
        print(f"Processing frame {frame_idx} ({i+1}/{len(frame_indices)})...")
        
        boxes_data = tracking_results[frame_idx]
        
        # 获取该帧的速度
        frame_velocities = velocities.get(frame_idx, [])
        
        # 加载点云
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
        if visualize_frame(points, boxes_data, frame_velocities, frame_path, frame_idx, 
                          args.scene_name, range_m=args.range, center=center, 
                          show_grid=not args.no_grid, velocity_scale=args.velocity_scale):
            success_count += 1
    
    print(f"Successfully processed {success_count}/{len(frame_indices)} frames")
    
    # 创建视频
    if success_count > 0:
        output_video = output_dir / f"{args.scene_name}_velocity.mp4"
        print(f"Creating video from {success_count} frames...")
        if create_video_from_images(frames_dir, output_video, args.fps):
            print(f"✅ Video saved to: {output_video}")
        else:
            print("❌ Failed to create video")
    else:
        print("❌ No frames processed successfully")


if __name__ == '__main__':
    main()
