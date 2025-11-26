#!/usr/bin/env python3
"""
生成SimpleTrack跟踪结果的可视化视频，包含点云和3D边界框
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
from pyquaternion import Quaternion
import open3d as o3d

# Add paths for SimpleTrack
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'SimpleTrack'))
sys.path.insert(0, str(project_root / 'SimpleTrack' / 'mot_3d'))

from mot_3d.data_protos.bbox import BBox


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
    """将全局坐标的bbox转换到LIDAR坐标系（包括正确的yaw角度转换）"""
    from copy import deepcopy
    
    # 方法：先转换角点，然后重新计算中心点和yaw
    # 获取bbox的2D角点（底部4个角点）
    corners_2d = np.array(BBox.box2corners2d(bbox_global))  # 4个角点，每个是[x, y, z]
    
    # 全局 -> ego
    ego_inv = np.linalg.inv(ego_matrix)
    corners_ego = []
    for corner in corners_2d:
        corner_global = np.append(corner, 1.0)
        corner_ego = (ego_inv @ corner_global)[:3]
        corners_ego.append(corner_ego)
    corners_ego = np.array(corners_ego)
    
    # ego -> LIDAR
    calib_inv = transform_matrix(calib_trans, calib_rot, inverse=True)
    corners_lidar = []
    for corner_ego in corners_ego:
        corner_ego_homo = np.append(corner_ego, 1.0)
        corner_lidar = (calib_inv @ corner_ego_homo)[:3]
        corners_lidar.append(corner_lidar)
    corners_lidar = np.array(corners_lidar)
    
    # 计算LIDAR坐标系下的中心点（底部中心）
    center_lidar = corners_lidar.mean(axis=0)
    
    # 计算LIDAR坐标系下的yaw角度
    # 使用前两个角点的中点作为方向参考
    edge_mid_point = (corners_lidar[0] + corners_lidar[1]) / 2
    vec = edge_mid_point[:2] - center_lidar[:2]
    yaw_lidar = np.arctan2(vec[1], vec[0])
    
    # 创建LIDAR坐标的bbox
    bbox_lidar = deepcopy(bbox_global)
    bbox_lidar.x, bbox_lidar.y, bbox_lidar.z = center_lidar
    bbox_lidar.o = yaw_lidar
    
    return bbox_lidar


def load_simpletrack_results(summary_file: Path, class_name: str, 
                            data_folder: Optional[Path] = None,
                            scene_name: Optional[str] = None) -> Dict[int, List[Tuple[BBox, int, str]]]:
    """加载SimpleTrack跟踪结果文件
    
    Args:
        summary_file: SimpleTrack结果文件路径
        class_name: 类别名称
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


def bbox_to_corners(bbox: BBox) -> np.ndarray:
    """将SimpleTrack的BBox转换为8个角点"""
    # 使用SimpleTrack的box2corners3d方法
    center = np.array([bbox.x, bbox.y, bbox.z])
    
    # 计算旋转矩阵
    cos_yaw = np.cos(bbox.o)
    sin_yaw = np.sin(bbox.o)
    R = np.array([
        [cos_yaw, -sin_yaw, 0],
        [sin_yaw, cos_yaw, 0],
        [0, 0, 1]
    ])
    
    # 8个角点的局部坐标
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
    
    # 旋转和平移
    corners = (R @ corners_local.T).T + center
    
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


def create_direction_arrow(bbox: BBox, color: Tuple[float, float, float], 
                          arrow_length: Optional[float] = None,
                          use_bright_color: bool = True) -> o3d.geometry.LineSet:
    """创建方向箭头，从bbox中心指向yaw角方向
    
    Args:
        bbox: 边界框对象
        color: 箭头颜色（如果use_bright_color=True，则使用明亮的白色/黄色）
        arrow_length: 箭头长度（如果为None，则使用bbox长度的1.2倍，更明显）
        use_bright_color: 是否使用明亮的颜色（白色/黄色）而不是框的颜色
    
    Returns:
        LineSet对象，包含箭头线条
    """
    # 计算箭头长度（增加长度使其更明显）
    if arrow_length is None:
        arrow_length = bbox.l * 1.2  # 使用bbox长度的120%作为箭头长度，更明显
    
    # bbox中心点
    center = np.array([bbox.x, bbox.y, bbox.z])
    
    # 计算方向向量（基于yaw角）
    yaw = bbox.o
    direction = np.array([np.cos(yaw), np.sin(yaw), 0])  # 水平方向
    
    # 箭头起点（从bbox前方边缘开始，而不是中心，更明显）
    # 从bbox中心向前移动半个长度
    start_offset = direction * (bbox.l * 0.5)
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


def create_grid_lineset(range_m: float = 50.0, step: float = 10.0, z: float = -2.0, 
                        center_x: float = 0.0, center_y: float = 0.0) -> Tuple[o3d.geometry.LineSet, List[Tuple[float, float, str]]]:
    """创建网格线集，用于显示距离尺度
    
    Args:
        range_m: 显示范围（米）
        step: 网格步长（米）
        z: 网格z坐标（固定值，不依赖于center）
        center_x: 网格中心x坐标（用于生成以center为中心的网格）
        center_y: 网格中心y坐标（用于生成以center为中心的网格）
    
    Returns:
        line_set: 网格线集
        labels: 距离标签列表 [(x, y, label), ...]
    """
    lines = []
    points = []
    point_idx = 0
    labels = []  # 存储距离标签位置和文本
    
    # X方向的网格线（Y轴方向的线）- 以center为中心
    for y_offset in np.arange(-range_m, range_m + step, step):
        y = center_y + y_offset
        points.append([center_x - range_m, y, z])
        points.append([center_x + range_m, y, z])
        lines.append([point_idx, point_idx + 1])
        point_idx += 2
        # 添加距离标签（在X轴负方向端点，显示相对于center的偏移）
        if abs(y_offset) < 1e-6:  # Y=center_y的线，不显示标签（避免与坐标轴重叠）
            continue
        labels.append((center_x - range_m - 2.0, y, f"{int(y_offset)}m"))
    
    # Y方向的网格线（X轴方向的线）- 以center为中心
    for x_offset in np.arange(-range_m, range_m + step, step):
        x = center_x + x_offset
        points.append([x, center_y - range_m, z])
        points.append([x, center_y + range_m, z])
        lines.append([point_idx, point_idx + 1])
        point_idx += 2
        # 添加距离标签（在Y轴负方向端点，显示相对于center的偏移）
        if abs(x_offset) < 1e-6:  # X=center_x的线，不显示标签（避免与坐标轴重叠）
            continue
        labels.append((x, center_y - range_m - 2.0, f"{int(x_offset)}m"))
    
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.array(points))
    line_set.lines = o3d.utility.Vector2iVector(np.array(lines))
    # 网格线使用灰色
    line_set.colors = o3d.utility.Vector3dVector([(0.5, 0.5, 0.5)] * len(lines))
    
    return line_set, labels


def create_axis_lineset(range_m: float = 50.0, z: float = -2.0, 
                       center_x: float = 0.0, center_y: float = 0.0) -> o3d.geometry.LineSet:
    """创建坐标轴（以center为中心）"""
    points = [
        [center_x, center_y, z],                    # 原点（center位置）
        [center_x + range_m, center_y, z],          # X轴正方向
        [center_x, center_y + range_m, z],          # Y轴正方向
        [center_x - range_m, center_y, z],          # X轴负方向
        [center_x, center_y - range_m, z],          # Y轴负方向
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


def get_track_color(track_id) -> Tuple[float, float, float]:
    """根据track_id生成颜色"""
    # track_id可能是字符串（如"0_1"）或整数
    if isinstance(track_id, str):
        # 提取数字部分
        try:
            id_num = int(track_id.split('_')[-1])
        except:
            id_num = hash(track_id) % 1000
    else:
        id_num = int(track_id)
    
    np.random.seed(id_num)
    color = np.random.rand(3)
    return tuple(color.tolist())


def text_3d(text, pos, direction=None, degree=0.0, density=1,
            font=None, 
            font_size=200, text_color=(255, 255, 255)):
    """生成3D文本点云用于可视化
    
    Args:
        text: 文本内容
        pos: 文本位置 (x, y, z)
        direction: 文本朝向（归一化向量），None表示默认朝向Z轴正方向
        degree: 文本旋转角度（度）
        density: 文本密度（缩放因子）
        font: 字体路径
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
            # 按优先级排序：从最纤细到较粗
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
            raxis = (0.0, 0.0, 1.0)
        else:
            raxis = raxis / np.linalg.norm(raxis)
        
        # 计算旋转角度
        cos_angle = np.clip(np.dot([0.0, 0.0, 1.0], direction), -1.0, 1.0)
        angle = np.arccos(cos_angle)
        
        # 应用旋转和平移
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


def visualize_frame(
    points: np.ndarray,
    boxes_data: List[Tuple[BBox, int, str]],
    output_path: Path,
    frame_idx: int,
    scene_name: str,
    range_m: float = 50.0,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    show_track_id: bool = True,
    show_grid: bool = True
) -> bool:
    """可视化单帧点云和跟踪框
    
    Args:
        points: 点云数据 (N, 4) [x, y, z, intensity]
        boxes_data: 跟踪框列表 [(bbox, track_id, state), ...]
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
        
        # 根据高度着色（使用固定的z范围，避免每帧颜色映射不一致导致闪烁）
        # 固定z范围：-3米到3米（覆盖大部分地面和车辆高度）
        z_min_fixed = -3.0
        z_max_fixed = 3.0
        z_clipped = np.clip(filtered_points[:, 2], z_min_fixed, z_max_fixed)
        if z_max_fixed > z_min_fixed:
            z_normalized = (z_clipped - z_min_fixed) / (z_max_fixed - z_min_fixed + 1e-6)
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
            # 关键修复：
            # 1. 使用固定的z坐标（-2.0），不依赖于center[2]
            # 2. 网格以center的x、y为中心生成，确保网格位置相对于center固定
            # 3. 使用固定的center_x和center_y（如果center每帧不同，使用第一帧的center）
            fixed_grid_z = -2.0  # 固定网格高度，不依赖于center[2]
            # 使用center的x、y坐标，但确保每帧使用相同的center（如果center参数固定，这里就是固定的）
            grid, grid_labels = create_grid_lineset(range_m=range_m, step=10.0, z=fixed_grid_z,
                                                   center_x=center[0], center_y=center[1])
            vis.add_geometry(grid)
            
            # 添加网格距离标签（使用固定的z坐标）
            for label_x, label_y, label_text in grid_labels:
                label_pos = np.array([label_x, label_y, fixed_grid_z])
                label_obj = text_3d(label_text, label_pos, direction=(0, 0, 1), 
                                   degree=0, density=2, font_size=100, 
                                   text_color=(200, 200, 200))  # 浅灰色标签
                if label_obj is not None and len(label_obj.points) > 0:
                    vis.add_geometry(label_obj)
            
            # 添加坐标轴（使用固定的z坐标，以center为中心）
            axis = create_axis_lineset(range_m=range_m, z=fixed_grid_z,
                                      center_x=center[0], center_y=center[1])
            vis.add_geometry(axis)
        
        # 添加边界框（只显示范围内的）
        for bbox, track_id, state in boxes_data:
            # 检查框是否在范围内
            if (abs(bbox.x - center[0]) <= range_m + bbox.l/2 and 
                abs(bbox.y - center[1]) <= range_m + bbox.w/2):
                corners = bbox_to_corners(bbox)
                color = get_track_color(track_id)
                line_set = create_box_lineset(corners, color)
                vis.add_geometry(line_set)
                
                # 添加方向箭头（使用明亮的黄色，更明显）
                arrow = create_direction_arrow(bbox, color, use_bright_color=True)
                vis.add_geometry(arrow)
                
                # 添加track ID文本标签
                if show_track_id:
                    # 提取track_id的数字部分（去掉"0_"等前缀）
                    if isinstance(track_id, str):
                        # 如果格式是"0_123"，提取"123"
                        track_id_str = str(track_id).split('_')[-1]
                    else:
                        track_id_str = str(track_id)
                    
                    # 文本位置：bbox顶部中心点上方
                    text_pos = np.array([bbox.x, bbox.y, bbox.z + bbox.h/2 + 0.5])
                    # 只显示track_id，不显示距离
                    text_label = track_id_str
                    # 使用白色文本，确保在深色背景下可见
                    text_color = (255, 255, 255)  # 白色
                    try:
                        # 水平放置：degree=0，direction=(0,0,1)朝向相机
                        # 减小字体大小：font_size=120（原来200）
                        # 增加density=3使文本更填实（减少点间距，避免虚线效果）
                        text_3d_obj = text_3d(text_label, text_pos, direction=(0, 0, 1), 
                                             degree=0, density=3, font_size=120, 
                                             text_color=text_color)
                        if text_3d_obj is not None and len(text_3d_obj.points) > 0:
                            vis.add_geometry(text_3d_obj)
                        else:
                            print(f"Warning: Failed to create text for track {track_id} at frame {frame_idx}")
                    except Exception as e:
                        print(f"Warning: Error creating text for track {track_id} at frame {frame_idx}: {e}")
        
        # 设置渲染选项（在设置视图前）
        render_option = vis.get_render_option()
        render_option.background_color = np.array([0.1, 0.1, 0.1])  # 深灰色背景
        render_option.point_size = 1.5
        
        # 重要：先更新一次，让Open3D计算初始边界框
        vis.poll_events()
        vis.update_renderer()
        
        # 设置固定的鸟瞰图视角（真正的俯视图）
        # 必须在添加所有几何体后设置，避免自动调整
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


def build_frame_sample_map(scene_name: str, detections_root: Path) -> Dict[int, str]:
    """构建frame到sample_token的映射"""
    pattern_prefix = f"{scene_name}__LIDAR_TOP__"
    mapping: Dict[int, str] = {}
    
    if not detections_root.exists():
        return mapping
    
    for det_file in sorted(detections_root.glob(f"{pattern_prefix}*.pcd.txt")):
        # 从文件名提取sample_token（去掉.txt后缀）
        sample_token_str = det_file.stem
        # 读取第一行获取frame_id
        try:
            with open(det_file, 'r') as f:
                first_line = f.readline().strip()
                if first_line:
                    frame_id = int(first_line.split()[0])
                    mapping[frame_id] = sample_token_str
        except:
            pass
    
    return mapping


def main():
    parser = argparse.ArgumentParser(description='Generate SimpleTrack visualization video with point cloud')
    parser.add_argument('--summary-root', type=str, required=True,
                        help='Root directory containing SimpleTrack summary files (e.g., SimpleTrack/results/centerpoint_mini_val/summary)')
    parser.add_argument('--class-name', type=str, default='car',
                        help='Class name (e.g., car, pedestrian, bicycle)')
    parser.add_argument('--scene-name', type=str, required=True,
                        help='Scene name (e.g., scene-0103)')
    parser.add_argument('--nuscenes-dataroot', type=str, default='nusences_mini',
                        help='nuScenes data root directory')
    parser.add_argument('--nuscenes-version', type=str, default='v1.0-mini',
                        help='nuScenes version')
    parser.add_argument('--output-dir', type=str, default='analysis/simpletrack_videos',
                        help='Output directory for video and frames')
    parser.add_argument('--fps', type=int, default=5,
                        help='Video FPS (default: 5, half speed for better viewing)')
    parser.add_argument('--no-track-id', action='store_true',
                        help='Hide track ID labels')
    parser.add_argument('--no-grid', action='store_true',
                        help='Hide grid lines and axis (default: show grid)')
    parser.add_argument('--max-frames', type=int, default=None,
                        help='Maximum number of frames to visualize')
    parser.add_argument('--range', type=float, default=50.0,
                        help='Display range in meters (default: 50.0, i.e., -50m to +50m)')
    parser.add_argument('--center-x', type=float, default=0.0,
                        help='Center X coordinate (default: 0.0)')
    parser.add_argument('--center-y', type=float, default=0.0,
                        help='Center Y coordinate (default: 0.0)')
    parser.add_argument('--center-z', type=float, default=0.0,
                        help='Center Z coordinate (default: 0.0)')
    parser.add_argument('--data-folder', type=str, default=None,
                        help='SimpleTrack preprocessed data folder (for coordinate transformation, e.g., SimpleTrack/preprocessed/2hz)')
    
    args = parser.parse_args()
    
    # 加载SimpleTrack结果
    summary_file = Path(args.summary_root) / args.class_name / f"{args.scene_name}.npz"
    if not summary_file.exists():
        print(f"Error: SimpleTrack summary file not found: {summary_file}")
        return
    
    print(f"Loading SimpleTrack results from {summary_file}...")
    data_folder = Path(args.data_folder) if args.data_folder else None
    tracking_results = load_simpletrack_results(summary_file, args.class_name, 
                                                data_folder=data_folder, 
                                                scene_name=args.scene_name)
    print(f"Loaded {len(tracking_results)} frames")
    
    if len(tracking_results) == 0:
        print("Error: No tracking results found")
        return
    
    # 初始化nuScenes（用于获取点云路径）
    dataroot = Path(args.nuscenes_dataroot)
    lidar_dir = dataroot / "samples" / "LIDAR_TOP"
    
    # 构建frame到sample_token的映射
    frame_to_sample = {}
    
    # 方法1: 从SimpleTrack的token_info加载
    if args.data_folder:
        token_file = Path(args.data_folder) / "token_info" / f"{args.scene_name}.json"
        if token_file.exists():
            try:
                import json
                with open(token_file, 'r') as f:
                    tokens = json.load(f)
                for frame_idx, token in enumerate(tokens):
                    frame_to_sample[frame_idx] = token
                print(f"Loaded {len(frame_to_sample)} frame-to-token mappings from token_info")
            except Exception as e:
                print(f"Warning: Failed to load token_info: {e}")
    
    # 方法2: 从检测文件名推断（如果token_info不可用）
    if len(frame_to_sample) == 0:
        detections_dir = Path("detections_for_dmstrack")
        if detections_dir.exists():
            # 尝试从scene名称推断检测文件名格式
            possible_prefixes = [
                args.scene_name,
                args.scene_name.replace('scene-', 'n'),
            ]
            
            for prefix in possible_prefixes:
                pattern = f"{prefix}__LIDAR_TOP__*.pcd.txt"
                for det_file in detections_dir.glob(pattern):
                    sample_token_str = det_file.stem
                    try:
                        with open(det_file, 'r') as f:
                            first_line = f.readline().strip()
                            if first_line:
                                frame_id = int(first_line.split()[0])
                                frame_to_sample[frame_id] = sample_token_str
                    except:
                        pass
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / f"{args.scene_name}_{args.class_name}_frames"
    frames_dir.mkdir(exist_ok=True)
    
    # 处理每一帧
    frame_indices = sorted(tracking_results.keys())
    if args.max_frames:
        frame_indices = frame_indices[:args.max_frames]
    
    print(f"Processing {len(frame_indices)} frames...")
    
    success_count = 0
    center = (args.center_x, args.center_y, args.center_z)
    
    for i, frame_idx in enumerate(frame_indices):
        print(f"Processing frame {frame_idx} ({i+1}/{len(frame_indices)})...")
        
        boxes_data = tracking_results[frame_idx]
        
        # 加载点云
        points = None
        if frame_idx in frame_to_sample:
            # 使用nuScenes API加载点云
            try:
                from nuscenes import NuScenes
                nusc = NuScenes(version=args.nuscenes_version, dataroot=str(dataroot), verbose=False)
                sample_token = frame_to_sample[frame_idx]
                
                # 尝试作为sample_data token
                try:
                    sample_data = nusc.get('sample_data', sample_token)
                    if sample_data['sensor_modality'] == 'lidar':
                        lidar_path = dataroot / sample_data['filename']
                        points = load_point_cloud_from_file(lidar_path)
                except:
                    # 尝试作为sample token
                    try:
                        sample = nusc.get('sample', sample_token)
                        lidar_token = sample['data']['LIDAR_TOP']
                        lidar_data = nusc.get('sample_data', lidar_token)
                        lidar_path = dataroot / lidar_data['filename']
                        points = load_point_cloud_from_file(lidar_path)
                    except Exception as e:
                        print(f"Warning: Failed to load point cloud for frame {frame_idx}, token {sample_token}: {e}")
            except Exception as e:
                print(f"Warning: Failed to initialize nuScenes: {e}")
        else:
            print(f"Warning: Could not find point cloud mapping for frame {frame_idx}")
        
        if points is None or len(points) == 0:
            print(f"Warning: No point cloud data for frame {frame_idx}")
            continue
        
        # 可视化
        frame_path = frames_dir / f"frame_{frame_idx:06d}.png"
        if visualize_frame(points, boxes_data, frame_path, frame_idx, args.scene_name,
                          range_m=args.range, center=center, show_track_id=not args.no_track_id,
                          show_grid=not args.no_grid):
            success_count += 1
    
    print(f"Successfully processed {success_count}/{len(frame_indices)} frames")
    
    # 创建视频
    if success_count > 0:
        output_video = output_dir / f"{args.scene_name}_{args.class_name}_tracking.mp4"
        print(f"Creating video from {success_count} frames...")
        if create_video_from_images(frames_dir, output_video, args.fps):
            print(f"✅ Video saved to: {output_video}")
        else:
            print("❌ Failed to create video")
    else:
        print("❌ No frames processed successfully")


if __name__ == '__main__':
    main()

