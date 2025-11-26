#!/usr/bin/env python3
"""
生成DMSTrack跟踪结果的可视化视频，包含点云和3D边界框
使用nuScenes的LIDAR_TOP点云数据
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
from nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion
import open3d as o3d

# Add paths
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# AB3DMOT 在 DMSTrack_master/AB3DMOT 路径下
# 需要将 DMSTrack_master 目录添加到路径，这样 AB3DMOT 才能作为包导入
dmstrack_master_path = project_root / 'DMSTrack_master'
if dmstrack_master_path.exists():
    sys.path.insert(0, str(dmstrack_master_path))
    # 同时添加 Xinshuo_PyToolbox 的路径（用于 xinshuo_miscellaneous 等模块）
    xinshuo_path = dmstrack_master_path / 'AB3DMOT' / 'Xinshuo_PyToolbox'
    if xinshuo_path.exists():
        sys.path.insert(0, str(xinshuo_path))
else:
    # 如果不在 DMSTrack_master 下，尝试直接在项目根目录
    sys.path.insert(0, str(project_root / 'AB3DMOT'))
    xinshuo_path = project_root / 'AB3DMOT' / 'Xinshuo_PyToolbox'
    if xinshuo_path.exists():
        sys.path.insert(0, str(xinshuo_path))

from AB3DMOT.AB3DMOT_libs.box import Box3D


def load_tracking_results(trk_file: Path) -> Dict[int, List[Box3D]]:
    """加载跟踪结果文件（支持单个文件或目录结构）
    
    注意：跟踪结果文件在生成时已经根据 score_threshold 过滤过了，
    这里不再进行过滤，直接加载所有结果。
    """
    results = {}
    
    # 如果是目录，加载目录下所有帧文件
    if trk_file.is_dir():
        frame_files = sorted(trk_file.glob("*.txt"))
        for frame_file in frame_files:
            # 从文件名提取帧号（如 000000.txt -> 0）
            try:
                frame_id = int(frame_file.stem)
            except:
                continue
            
            with open(frame_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 15:
                        continue
                    try:
                        # 格式: class_name -1 -1 ... h w l x y z yaw score track_id
                        # 从实际文件: Car -1 -1 -1.537308 0.000000 0.000000 0.000000 0.000000 1.664100 1.899389 4.412335 6.157055 42.815037 -0.249330 -1.537308 0.419200 3
                        # 索引:       0    1  2  3         4         5         6         7         8         9         10        11        12        13          14         15         16        17
                        # h=8, w=9, l=10, x=11, y=12, z=13, yaw=14, score=15, track_id=16
                        if len(parts) >= 17:
                            h = float(parts[8])
                            w = float(parts[9])
                            l = float(parts[10])
                            x = float(parts[11])
                            y = float(parts[12])
                            z = float(parts[13])
                            yaw = float(parts[14])
                            score = float(parts[15]) if len(parts) > 15 else None
                            track_id = int(float(parts[16]))
                        else:
                            continue
                        
                        if frame_id not in results:
                            results[frame_id] = []
                        
                        box = Box3D()
                        box.h, box.w, box.l = h, w, l
                        box.x, box.y, box.z = x, y, z
                        box.ry = np.radians(yaw) if abs(yaw) > 10 else yaw  # 如果是度数则转换
                        box.id = track_id
                        box.s = score  # 设置检测分数
                        results[frame_id].append(box)
                    except Exception as e:
                        # 静默跳过解析失败的行
                        continue
        return results
    
    # 如果是单个文件，按原逻辑处理
    if not trk_file.exists():
        return results
    
    with open(trk_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                continue
            try:
                frame_id = int(float(parts[0]))
                track_id = int(float(parts[1]))
                
                # 尝试不同的格式
                # 格式1: frame_id track_id class_name ... h w l x y z yaw score ...
                # 格式2: frame_id h w l x y z yaw track_id ...
                
                # 检查第3个元素是否是类别名（字符串）
                if parts[2].isalpha():
                    # 格式: frame_id track_id class_name ... h w l x y z yaw score
                    # 根据实际文件格式，h w l x y z yaw在中间位置
                    # 从示例: 0 0 Car 0 0 1.564083 0.000000 0.000000 0.000000 0.000000 1.562596 1.831130 4.339756 0.067699 -19.737226 -2.603518 1.564083 0.689749
                    # 索引:   0 1 2    3 4 5         6         7         8         9         10        11        12        13        14          15         16        17
                    # h=10, w=11, l=12, x=13, y=14, z=15, yaw=16, score=17
                    if len(parts) >= 18:
                        h = float(parts[10])
                        w = float(parts[11])
                        l = float(parts[12])
                        x = float(parts[13])
                        y = float(parts[14])
                        z = float(parts[15])
                        yaw = float(parts[16])
                        score = float(parts[17]) if len(parts) > 17 else None
                    else:
                        continue
                else:
                    # 格式2: frame_id h w l x y z yaw track_id ...
                    h, w, l = float(parts[1]), float(parts[2]), float(parts[3])
                    x, y, z = float(parts[4]), float(parts[5]), float(parts[6])
                    yaw = float(parts[7])
                    track_id = int(float(parts[8]))
                
                if frame_id not in results:
                    results[frame_id] = []
                
                box = Box3D()
                box.h, box.w, box.l = h, w, l
                box.x, box.y, box.z = x, y, z
                box.ry = np.radians(yaw) if abs(yaw) > 10 else yaw  # 如果是度数则转换
                box.id = track_id
                box.s = score if 'score' in locals() else None  # 设置检测分数
                results[frame_id].append(box)
            except Exception as e:
                # 静默跳过解析失败的行
                continue
    
    return results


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


def load_point_cloud(nusc: NuScenes, sample_token: str, dataroot: Path) -> Optional[np.ndarray]:
    """从nuScenes加载点云数据"""
    try:
        sample = nusc.get('sample', sample_token)
        lidar_token = sample['data']['LIDAR_TOP']
        lidar_data = nusc.get('sample_data', lidar_token)
        
        # 获取点云文件路径
        pc_path = dataroot / lidar_data['filename']
        
        return load_point_cloud_from_file(pc_path)
    except Exception as e:
        print(f"Warning: Failed to load point cloud for sample {sample_token}: {e}")
        return None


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
    """创建方向箭头，从bbox中心指向yaw角方向
    
    Args:
        box: Box3D边界框对象
        color: 箭头颜色（如果use_bright_color=True，则使用明亮的白色/黄色）
        arrow_length: 箭头长度（如果为None，则使用box长度的1.2倍，更明显）
        use_bright_color: 是否使用明亮的颜色（白色/黄色）而不是框的颜色
    
    Returns:
        LineSet对象，包含箭头线条
    """
    # 计算箭头长度（增加长度使其更明显）
    if arrow_length is None:
        arrow_length = box.l * 1.2  # 使用box长度的120%作为箭头长度，更明显
    
    # box中心点
    center = np.array([box.x, box.y, box.z])
    
    # 计算方向向量（基于yaw角，box.ry是弧度）
    yaw = box.ry
    direction = np.array([np.cos(yaw), np.sin(yaw), 0])  # 水平方向
    
    # 箭头起点（从box前方边缘开始，而不是中心，更明显）
    # 从box中心向前移动半个长度
    start_offset = direction * (box.l * 0.5)
    start = center + start_offset
    
    # 箭头终点
    end = start + direction * arrow_length
    
    # 箭头头部（增大尺寸使其更明显）
    arrow_head_width = arrow_length * 0.3  # 从0.2增加到0.3
    arrow_head_length = arrow_length * 0.25  # 从0.15增加到0.25
    
    # 计算垂直方向（用于箭头头部）
    perp = np.array([-np.sin(yaw), np.cos(yaw), 0])  # 垂直于方向向量
    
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
    
    # 创建线条：主箭头线 + 箭头头部三角形
    lines = [
        [0, 1],  # 主箭头线
        [1, 2],  # 箭头头部左侧
        [1, 3],  # 箭头头部右侧
        [2, 3]   # 箭头头部底部（使箭头更明显）
    ]
    
    # 使用明亮的颜色（白色或黄色）使箭头更明显
    if use_bright_color:
        # 使用明亮的黄色（1.0, 1.0, 0.0）或白色（1.0, 1.0, 1.0）
        arrow_color = (1.0, 1.0, 0.0)  # 黄色，在深色背景下非常明显
    else:
        arrow_color = color
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([arrow_color] * len(lines))
    
    return line_set


def get_track_color(track_id: int) -> Tuple[float, float, float]:
    """根据track_id生成颜色"""
    np.random.seed(track_id)
    color = np.random.rand(3)
    return tuple(color.tolist())


def create_grid_lineset(range_m: float = 50.0, step: float = 10.0, z: float = -2.0) -> Tuple[o3d.geometry.LineSet, List[Tuple[float, float, str]]]:
    """创建网格线集，用于显示距离尺度
    
    Returns:
        line_set: 网格线集
        labels: 距离标签列表 [(x, y, label), ...]
    """
    lines = []
    points = []
    point_idx = 0
    labels = []  # 存储距离标签位置和文本
    
    # X方向的网格线（Y轴方向的线）
    for y in np.arange(-range_m, range_m + step, step):
        points.append([-range_m, y, z])
        points.append([range_m, y, z])
        lines.append([point_idx, point_idx + 1])
        point_idx += 2
        # 添加距离标签（在X轴负方向端点）
        if abs(y) < 1e-6:  # Y=0的线，不显示标签（避免与坐标轴重叠）
            continue
        labels.append((-range_m - 2.0, y, f"{int(y)}m"))
    
    # Y方向的网格线（X轴方向的线）
    for x in np.arange(-range_m, range_m + step, step):
        points.append([x, -range_m, z])
        points.append([x, range_m, z])
        lines.append([point_idx, point_idx + 1])
        point_idx += 2
        # 添加距离标签（在Y轴负方向端点）
        if abs(x) < 1e-6:  # X=0的线，不显示标签（避免与坐标轴重叠）
            continue
        labels.append((x, -range_m - 2.0, f"{int(x)}m"))
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.array(points))
    line_set.lines = o3d.utility.Vector2iVector(np.array(lines))
    # 网格线使用灰色
    line_set.colors = o3d.utility.Vector3dVector([(0.5, 0.5, 0.5)] * len(lines))
    
    return line_set, labels


def text_3d(text, pos, direction=None, degree=0.0, density=1,
            font=None, 
            font_size=200, text_color=(255, 255, 255)):
    """生成3D文本点云用于可视化（使用纤细字体）
    
    Args:
        text: 文本内容
        pos: 文本位置 (x, y, z)
        direction: 文本朝向（归一化向量），None表示默认朝向Z轴正方向
        degree: 文本旋转角度（度）
        density: 文本密度（缩放因子）
        font: 字体路径，None表示自动选择纤细字体
        font_size: 字体大小
        text_color: 文本颜色 (R, G, B)，范围0-255
    """
    if direction is None:
        direction = (0., 0., 1.)

    try:
        from PIL import Image, ImageFont, ImageDraw
        from pyquaternion import Quaternion

        # 尝试使用更纤细的字体（非Bold）
        if font is None:
            # 优先尝试使用更纤细的字体（ExtraLight > Regular > Bold）
            font_candidates = [
                '/usr/share/fonts/truetype/dejavu/DejaVuSans-ExtraLight.ttf',  # ExtraLight版本，最纤细 ⭐
                '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',  # 常规版本
                '/usr/share/fonts/truetype/dejavu/DejaVuSans-Regular.ttf',  # 明确标注Regular的版本
                '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',  # Liberation常规版
                '/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf',  # Noto常规版
                '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',  # 等宽字体常规版
                '/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf',  # Liberation等宽常规版
                '/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf',  # Noto等宽常规版
                '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',  # 备用（Bold，如果其他都不可用）
            ]
            font = None
            for font_path in font_candidates:
                if os.path.exists(font_path):
                    font = font_path
                    break
            # 如果都没找到，使用默认字体
            if font is None:
                font = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'
        
        try:
            font_obj = ImageFont.truetype(font, font_size * density)
        except Exception as e:
            # 如果指定字体加载失败，尝试使用默认字体
            print(f"Warning: Failed to load font {font}, using default: {e}")
            try:
                font_obj = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf', font_size * density)
            except:
                font_obj = ImageFont.load_default()

        # Use getbbox for newer PIL versions, fallback to getsize for older versions
        try:
            bbox = font_obj.getbbox(text)
            font_dim = (bbox[2] - bbox[0], bbox[3] - bbox[1])
        except AttributeError:
            font_dim = font_obj.getsize(text)

        # 创建图像：黑色背景，白色文本（便于检测）
        img = Image.new('RGB', font_dim, color=(0, 0, 0))  # 黑色背景
        draw = ImageDraw.Draw(img)
        # 绘制白色文本
        draw.text((0, 0), text, font=font_obj, fill=(255, 255, 255))
        # 对于鸟瞰图视角，需要水平翻转图像，使文本从上方看时正常显示
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        img = np.asarray(img)

        # 检测白色文本像素（非黑色背景）
        # 黑色背景是(0,0,0)，白色文本是(255,255,255)
        img_mask = np.sum(img, axis=2) > 0  # 非黑色像素（白色文本）

        if np.sum(img_mask) == 0:
            return None

        indices = np.indices([*img.shape[0:2], 1])[:, img_mask, 0].reshape(3, -1).T

        pcd = o3d.geometry.PointCloud()
        # 设置文本颜色为白色，不需要填充颜色（只显示轮廓）
        # 使用白色点云，但不填充
        text_colors = np.ones((len(indices), 3))  # 白色 (1.0, 1.0, 1.0)
        pcd.colors = o3d.utility.Vector3dVector(text_colors)
        # 减小点间距，使文本更填实（除以更大的值）
        pcd.points = o3d.utility.Vector3dVector(indices / 100.0 / density)

        # 归一化direction
        direction = np.array(direction)
        direction = direction / np.linalg.norm(direction)
        
        # 计算旋转：从默认方向(0,0,1)旋转到目标direction
        raxis = np.cross([0.0, 0.0, 1.0], direction)
        if np.linalg.norm(raxis) < 1e-6:
            # 如果direction已经是(0,0,1)，不需要旋转
            raxis = (1.0, 0.0, 0.0)  # 使用X轴作为旋转轴
            angle = 0.0
        else:
            raxis = raxis / np.linalg.norm(raxis)
            # 计算旋转角度
            cos_angle = np.clip(np.dot([0.0, 0.0, 1.0], direction), -1.0, 1.0)
            angle = np.arccos(cos_angle)
        
        # 应用旋转和平移
        # 对于水平文本，degree=0表示不旋转，文本水平放置
        trans = (Quaternion(axis=raxis, radians=angle) *
                 Quaternion(axis=direction, degrees=degree)).transformation_matrix
        trans[0:3, 3] = np.asarray(pos)
        pcd.transform(trans)
        return pcd
    except Exception as e:
        print(f"Warning: Failed to create 3D text: {e}")
        import traceback
        traceback.print_exc()
        return None


def create_axis_lineset(range_m: float = 50.0, z: float = -2.0) -> o3d.geometry.LineSet:
    """创建坐标轴"""
    points = [
        [0, 0, z],           # 原点
        [range_m, 0, z],     # X轴正方向
        [0, range_m, z],     # Y轴正方向
        [-range_m, 0, z],    # X轴负方向
        [0, -range_m, z],    # Y轴负方向
    ]
    lines = [
        [0, 1],  # X+
        [0, 2],  # Y+
        [0, 3],  # X-
        [0, 4],  # Y-
    ]
    colors = [
        (1, 0, 0),  # X轴红色
        (0, 1, 0),  # Y轴绿色
        (0.5, 0, 0),  # X-暗红色
        (0, 0.5, 0),  # Y-暗绿色
    ]
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.array(points))
    line_set.lines = o3d.utility.Vector2iVector(np.array(lines))
    line_set.colors = o3d.utility.Vector3dVector(colors)
    
    return line_set


def visualize_frame(
    points: np.ndarray,
    boxes: List[Box3D],
    output_path: Path,
    frame_idx: int,
    scene_name: str,
    range_m: float = 50.0,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    show_grid: bool = True
) -> bool:
    """可视化单帧点云和跟踪框
    
    Args:
        points: 点云数据 (N, 4) [x, y, z, intensity]
        boxes: 跟踪框列表
        output_path: 输出路径
        frame_idx: 帧索引
        scene_name: 场景名称
        range_m: 显示范围（米），前后各range_m米
        center: 显示中心点 (x, y, z)
    """
    try:
        # 过滤点云：只显示范围内的点
        mask = (
            (points[:, 0] >= center[0] - range_m) & 
            (points[:, 0] <= center[0] + range_m) &
            (points[:, 1] >= center[1] - range_m) & 
            (points[:, 1] <= center[1] + range_m)
        )
        filtered_points = points[mask]
        
        if len(filtered_points) == 0:
            print(f"Warning: No points in range for frame {frame_idx}")
            filtered_points = points  # 如果过滤后为空，使用全部点
        
        # 创建点云
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(filtered_points[:, :3])
        
        # 根据高度着色
        z_min, z_max = filtered_points[:, 2].min(), filtered_points[:, 2].max()
        if z_max > z_min:
            z_normalized = (filtered_points[:, 2] - z_min) / (z_max - z_min + 1e-6)
        else:
            z_normalized = np.zeros(len(filtered_points))
        colors = np.zeros((len(filtered_points), 3))
        colors[:, 0] = z_normalized  # 红色通道表示高度
        colors[:, 2] = 1.0 - z_normalized  # 蓝色通道
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
        # 创建可视化对象
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=False, width=1920, height=1080)
        vis.add_geometry(pcd)
        
        # 添加网格（距离尺度）和距离标签（可选）
        if show_grid:
            grid, grid_labels = create_grid_lineset(range_m=range_m, step=10.0, z=center[2] - 2.0)
            vis.add_geometry(grid)
            
            # 添加网格距离标签
            for label_x, label_y, label_text in grid_labels:
                label_pos = np.array([label_x, label_y, center[2] - 2.0])
                label_obj = text_3d(label_text, label_pos, direction=(0, 0, 1), 
                                   degree=0, density=2, font_size=100, 
                                   text_color=(200, 200, 200))  # 浅灰色标签
                if label_obj is not None and len(label_obj.points) > 0:
                    vis.add_geometry(label_obj)
            
            # 添加坐标轴
            axis = create_axis_lineset(range_m=range_m, z=center[2] - 2.0)
            vis.add_geometry(axis)
        
        # 添加边界框（只显示范围内的）
        for box in boxes:
            # 检查框是否在范围内
            if (abs(box.x - center[0]) <= range_m + box.l/2 and 
                abs(box.y - center[1]) <= range_m + box.w/2):
                corners = box3d_to_corners(box)
                color = get_track_color(box.id)
                line_set = create_box_lineset(corners, color)
                vis.add_geometry(line_set)
                
                # 添加方向箭头（使用明亮的黄色，更明显）
                arrow = create_direction_arrow(box, color, use_bright_color=True)
                vis.add_geometry(arrow)
                
                # 添加track ID文本标签
                # 文本位置：bbox顶部中心点上方
                text_pos = np.array([box.x, box.y, box.z + box.h/2 + 0.5])
                # 只显示track_id数字
                text_label = str(box.id)
                # 使用白色文本，确保在深色背景下可见
                text_color = (255, 255, 255)  # 白色
                try:
                    # 水平放置：degree=0，direction=(0,0,1)朝向相机
                    # 减小字体大小：font_size=120（较小）
                    # 增加density=3使文本更填实（减少点间距，避免虚线效果）
                    text_3d_obj = text_3d(text_label, text_pos, direction=(0, 0, 1), 
                                         degree=0, density=3, font_size=120, 
                                         text_color=text_color)
                    if text_3d_obj is not None and len(text_3d_obj.points) > 0:
                        vis.add_geometry(text_3d_obj)
                except Exception as e:
                    print(f"Warning: Error creating text for track {box.id} at frame {frame_idx}: {e}")
        
        # 设置固定的鸟瞰图视角（真正的俯视图）
        # 参照 visualize_simpletrack_with_pointcloud.py 的设置
        ctr = vis.get_view_control()
        
        # 固定视野角度（FOV），避免自动调整
        # 默认FOV约为60度，我们保持固定
        try:
            ctr.change_field_of_view(step=0)  # 不改变FOV，保持默认
        except:
            pass  # 某些版本的Open3D可能不支持此方法
        
        # 鸟瞰图：从上往下看，front指向下方，up指向Y轴正方向
        ctr.set_front([0, 0, -1])  # 相机朝向Z轴负方向（向下）
        ctr.set_lookat(list(center))  # 看向中心点
        ctr.set_up([0, 1, 0])  # Y轴向上（在屏幕坐标系中）
        
        # 使用固定的缩放值，确保每帧一致（重要：固定缩放避免图像时大时小）
        # 这个值需要根据显示范围调整，对于50米范围，0.35比较合适
        fixed_zoom = 0.35
        ctr.set_zoom(fixed_zoom)
        
        # 设置渲染选项
        render_option = vis.get_render_option()
        render_option.background_color = np.array([0.1, 0.1, 0.1])  # 深灰色背景
        render_option.point_size = 1.5
        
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


def create_video_from_images(image_dir: Path, output_video: Path, fps: int = 10):
    """从图像序列创建视频"""
    images = sorted(image_dir.glob("*.png"))
    if not images:
        print(f"No images found in {image_dir}")
        return False
    
    # 读取第一张图像获取尺寸
    first_img = cv2.imread(str(images[0]))
    if first_img is None:
        print(f"Failed to read first image: {images[0]}")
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
    print(f"Video saved to {output_video}")
    return True


def main():
    parser = argparse.ArgumentParser(description='Generate DMSTrack visualization video with point cloud')
    parser.add_argument('--result-dir', type=str, required=True,
                        help='Directory containing tracking results')
    parser.add_argument('--nuscenes-dataroot', type=str, default='nusences_mini',
                        help='nuScenes data root directory')
    parser.add_argument('--nuscenes-version', type=str, default='v1.0-mini',
                        help='nuScenes version')
    parser.add_argument('--scene-name', type=str, default=None,
                        help='Scene name to visualize (e.g., n008-2018-08-01-15-16-36-0400). If not specified, visualize first scene.')
    parser.add_argument('--pointcloud-dir', type=str, default=None,
                        help='Direct point cloud directory (e.g., nusences_mini/samples/LIDAR_TOP_scene0103). If specified, will load point clouds directly from this directory instead of using nuScenes API.')
    parser.add_argument('--output-dir', type=str, default='analysis/dmstrack_videos',
                        help='Output directory for video and frames')
    parser.add_argument('--fps', type=int, default=10,
                        help='Video FPS')
    parser.add_argument('--max-frames', type=int, default=None,
                        help='Maximum number of frames to visualize')
    parser.add_argument('--no-grid', action='store_true',
                        help='Hide grid lines and axis (default: show grid)')
    parser.add_argument('--range', type=float, default=50.0,
                        help='Display range in meters (default: 50.0, i.e., -50m to +50m)')
    parser.add_argument('--center-x', type=float, default=0.0,
                        help='Center X coordinate (default: 0.0)')
    parser.add_argument('--center-y', type=float, default=0.0,
                        help='Center Y coordinate (default: 0.0)')
    parser.add_argument('--center-z', type=float, default=0.0,
                        help='Center Z coordinate (default: 0.0)')
    
    args = parser.parse_args()
    
    # 初始化nuScenes
    print(f"Loading nuScenes dataset from {args.nuscenes_dataroot}...")
    nusc = NuScenes(version=args.nuscenes_version, dataroot=args.nuscenes_dataroot, verbose=True)
    
    # 查找跟踪结果文件
    result_dir = Path(args.result_dir)
    if not result_dir.exists():
        print(f"Error: Result directory not found: {result_dir}")
        return
    
    # 选择场景
    # 如果result_dir本身就是一个场景目录（包含000000.txt等文件），直接使用
    frame_files = list(result_dir.glob("*.txt"))
    if frame_files and all(f.stem.isdigit() for f in frame_files):
        # result_dir本身就是场景目录，包含帧文件
        trk_file = result_dir
        scene_name = result_dir.name
        print(f"Using result directory as scene directory: {scene_name}")
    elif args.scene_name:
        scene_name = args.scene_name
        # 先尝试查找单个文件
        trk_file = result_dir / f"{scene_name}.txt"
        if not trk_file.exists():
            # 尝试查找场景目录（如 trk_withid_0/scene_name/）
            scene_dirs = list(result_dir.glob(f"*/{scene_name}"))
            if scene_dirs:
                trk_file = scene_dirs[0]
                print(f"Found scene directory: {trk_file}")
            else:
                # 尝试直接查找场景目录
                scene_dir = result_dir / scene_name
                if scene_dir.exists() and scene_dir.is_dir():
                    trk_file = scene_dir
                else:
                    print(f"Error: Tracking file or directory not found for scene: {scene_name}")
                    print(f"  Tried: {result_dir / f'{scene_name}.txt'}")
                    print(f"  Tried: {result_dir / scene_name}")
                    return
    else:
        # 查找所有.txt文件（跟踪结果）
        trk_files = list(result_dir.glob("*.txt"))
        if trk_files:
            # 使用第一个文件
            trk_file = trk_files[0]
            scene_name = trk_file.stem
            print(f"Using scene: {scene_name}")
        else:
            # 查找子目录（场景目录）
            scene_dirs = [d for d in result_dir.iterdir() if d.is_dir()]
            if scene_dirs:
                # 查找 trk_withid_* 目录
                trk_dirs = [d for d in scene_dirs if 'trk_withid' in d.name]
                if trk_dirs:
                    # 使用第一个场景目录
                    scene_subdirs = list(trk_dirs[0].iterdir())
                    if scene_subdirs:
                        trk_file = scene_subdirs[0]
                        scene_name = trk_file.name
                        print(f"Using scene directory: {scene_name}")
                    else:
                        print(f"Error: No scene directories found in {result_dir}")
                        return
                else:
                    # 直接使用第一个目录
                    trk_file = scene_dirs[0]
                    scene_name = trk_file.name
                    print(f"Using scene directory: {scene_name}")
            else:
                print(f"Error: No tracking result files or directories found in {result_dir}")
                return
    
    # 加载跟踪结果
    print(f"Loading tracking results from {trk_file}...")
    print("Note: Tracking results are already filtered by score_threshold during generation.")
    tracking_results = load_tracking_results(trk_file)
    
    # 统计检测数量
    total_detections = sum(len(boxes) for boxes in tracking_results.values())
    print(f"Loaded {len(tracking_results)} frames with {total_detections} detections")
    
    # 查找对应的nuScenes场景
    scene = None
    for s in nusc.scene:
        if s['name'] == scene_name:
            scene = s
            break
        # 尝试通过log文件名匹配
        try:
            log = nusc.get('log', s['log_token'])
            if log.get('file', '') == scene_name:
                scene = s
                break
        except:
            pass
    
    if scene is None:
        print(f"Warning: Scene {scene_name} not found in nuScenes. Trying to load point clouds directly...")
        # 尝试直接从文件名推断sample_token
        pass
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / f"{scene_name}_frames"
    frames_dir.mkdir(exist_ok=True)
    
    # 处理每一帧
    frame_indices = sorted(tracking_results.keys())
    if args.max_frames:
        frame_indices = frame_indices[:args.max_frames]
    
    print(f"Processing {len(frame_indices)} frames...")
    
    # 获取场景的sample序列
    dataroot = Path(args.nuscenes_dataroot)
    
    # 如果指定了点云目录，直接使用该目录
    if args.pointcloud_dir:
        lidar_dir = Path(args.pointcloud_dir)
        print(f"Using direct point cloud directory: {lidar_dir}")
        # 获取所有点云文件并按文件名排序
        lidar_files = sorted(lidar_dir.glob("*.pcd.bin"))
        if not lidar_files:
            lidar_files = sorted(lidar_dir.glob("*.bin"))
        frame_to_lidar_file = {}
        for idx, lidar_file in enumerate(lidar_files):
            frame_to_lidar_file[idx] = lidar_file
        scene = None  # 不使用nuScenes API
        samples = []
    else:
        lidar_dir = dataroot / "samples" / "LIDAR_TOP"
        frame_to_lidar_file = {}
        
        if scene:
            sample_token = scene['first_sample_token']
            samples = []
            while sample_token:
                samples.append(sample_token)
                sample = nusc.get('sample', sample_token)
                sample_token = sample.get('next', '')
        else:
            samples = [None] * len(frame_indices)
        
        # 构建frame到sample_token的映射（从检测文件名）
        frame_to_sample = {}
        detections_dir = Path("detections_for_dmstrack")
        if detections_dir.exists():
            pattern = f"{scene_name}__LIDAR_TOP__*.pcd.txt"
            for det_file in detections_dir.glob(pattern):
                # 从文件名提取sample_token（去掉.txt后缀）
                sample_token_str = det_file.stem
                # 读取第一行获取frame_id
                try:
                    with open(det_file, 'r') as f:
                        first_line = f.readline().strip()
                        if first_line:
                            frame_id = int(first_line.split()[0])
                            frame_to_sample[frame_id] = sample_token_str
                except:
                    pass
    
    success_count = 0
    for i, frame_idx in enumerate(frame_indices):
        print(f"Processing frame {frame_idx} ({i+1}/{len(frame_indices)})...")
        
        boxes = tracking_results[frame_idx]
        
        # 加载点云
        points = None
        if args.pointcloud_dir:
            # 直接从指定目录加载点云文件
            if frame_idx in frame_to_lidar_file:
                lidar_file = frame_to_lidar_file[frame_idx]
                points = load_point_cloud_from_file(lidar_file)
            elif i < len(frame_to_lidar_file):
                # 使用索引而不是frame_idx
                lidar_file = list(frame_to_lidar_file.values())[i]
                points = load_point_cloud_from_file(lidar_file)
        elif scene and i < len(samples):
            points = load_point_cloud(nusc, samples[i], dataroot)
        elif frame_idx in frame_to_sample:
            # 从文件名直接加载
            sample_token_str = frame_to_sample[frame_idx]
            lidar_file = lidar_dir / f"{sample_token_str}.pcd.bin"
            if not lidar_file.exists():
                lidar_file = lidar_dir / f"{sample_token_str}.bin"
            points = load_point_cloud_from_file(lidar_file)
        
        if points is None or len(points) == 0:
            print(f"Warning: No point cloud data for frame {frame_idx}")
            continue
        
        # 可视化（使用固定的显示范围和中心点）
        frame_path = frames_dir / f"frame_{frame_idx:06d}.png"
        center = (args.center_x, args.center_y, args.center_z)
        if visualize_frame(points, boxes, frame_path, frame_idx, scene_name, 
                          range_m=args.range, center=center, show_grid=not args.no_grid):
            success_count += 1
    
    print(f"Successfully processed {success_count}/{len(frame_indices)} frames")
    
    # 创建视频
    if success_count > 0:
        output_video = output_dir / f"{scene_name}_tracking.mp4"
        print(f"Creating video from {success_count} frames...")
        if create_video_from_images(frames_dir, output_video, args.fps):
            print(f"✅ Video saved to: {output_video}")
        else:
            print("❌ Failed to create video")
    else:
        print("❌ No frames processed successfully")


if __name__ == '__main__':
    main()

