#!/usr/bin/env python3
"""
实时检测和跟踪脚本
整合 CenterPoint 检测和 SimpleTrack 跟踪，输出可视化视频
"""

import os
os.environ['OPEN3D_CPU_RENDERING'] = '1'
from argparse import ArgumentParser
import sys
from pathlib import Path
import yaml

from mmdet3d.apis import inference_detector, init_model
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import open3d as o3d
import numpy as np
import torch
from mpl_toolkits.mplot3d import Axes3D

# ============================================================================
# SimpleTrack 跟踪器导入
# ============================================================================
# 添加 SimpleTrack-Realtime 路径到 sys.path
project_root = Path(__file__).parent
simpletrack_path = project_root / 'SimpleTrack-Realtime'
if simpletrack_path.exists():
    sys.path.insert(0, str(simpletrack_path))
    sys.path.insert(0, str(simpletrack_path / 'mot_3d'))
    
    # 导入 SimpleTrack 跟踪模块
    # 核心跟踪器类
    from mot_3d.mot import MOTModel  # SimpleTrack-Realtime/mot_3d/mot.py
    # 帧数据封装类
    from mot_3d.frame_data import FrameData  # SimpleTrack-Realtime/mot_3d/frame_data.py
    # 边界框数据结构
    from mot_3d.data_protos.bbox import BBox  # SimpleTrack-Realtime/mot_3d/data_protos/bbox.py
    # 状态验证类
    from mot_3d.data_protos.validity import Validity  # SimpleTrack-Realtime/mot_3d/data_protos/validity.py
    
    print("✓ SimpleTrack-Realtime modules imported successfully")
    print(f"  - MOTModel from: {simpletrack_path / 'mot_3d' / 'mot.py'}")
    print(f"  - FrameData from: {simpletrack_path / 'mot_3d' / 'frame_data.py'}")
    print(f"  - BBox from: {simpletrack_path / 'mot_3d' / 'data_protos' / 'bbox.py'}")
else:
    raise ImportError(
        f"SimpleTrack-Realtime not found at {simpletrack_path}.\n"
        f"Please ensure SimpleTrack-Realtime directory exists in the project root.\n"
        f"Expected path: {simpletrack_path}"
    )

# 注册自定义 transform
from mmdet3d.registry import TRANSFORMS
from mmcv.transforms.base import BaseTransform

@TRANSFORMS.register_module()
class PadPointsTo5D(BaseTransform):
    """将 4 维点云填充到 5 维（添加第 5 维，值为 0）"""
    
    def transform(self, results: dict) -> dict:
        """将点云从 4 维填充到 5 维"""
        points = results['points']
        if hasattr(points, 'tensor'):
            if points.tensor.shape[1] == 4:
                pad_dim = torch.zeros(points.tensor.shape[0], 1, 
                                     dtype=points.tensor.dtype, 
                                     device=points.tensor.device)
                points.tensor = torch.cat([points.tensor, pad_dim], dim=1)
                points.points_dim = 5
        elif isinstance(points, np.ndarray):
            if points.shape[1] == 4:
                pad_dim = np.zeros((points.shape[0], 1), dtype=points.dtype)
                points = np.concatenate([points, pad_dim], axis=1)
                results['points'] = points
        return results

class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]

# nuScenes 类别到 SimpleTrack 类型映射
NUCLASS_TO_TYPE = {
    'car': 0,
    'truck': 0,
    'construction_vehicle': 0,
    'bus': 0,
    'trailer': 0,
    'barrier': 0,
    'motorcycle': 0,
    'bicycle': 0,
    'pedestrian': 1,
    'traffic_cone': 0,
}

def convert_result_format(result, data):
    """将 inference_detector 返回的新格式转换为旧格式"""
    result_old = []
    
    if hasattr(result, 'pred_instances_3d') and result.pred_instances_3d is not None:
        pred_instances_3d = result.pred_instances_3d
        
        if hasattr(pred_instances_3d, 'bboxes_3d') and pred_instances_3d.bboxes_3d is not None:
            boxes_3d = pred_instances_3d.bboxes_3d
            scores_3d = pred_instances_3d.scores_3d if hasattr(pred_instances_3d, 'scores_3d') and pred_instances_3d.scores_3d is not None else None
            labels_3d = pred_instances_3d.labels_3d if hasattr(pred_instances_3d, 'labels_3d') and pred_instances_3d.labels_3d is not None else None
            
            result_dict = {
                "pts_bbox": {
                    "boxes_3d": boxes_3d,
                    "scores_3d": scores_3d,
                    "labels_3d": labels_3d
                },
                "boxes_3d": boxes_3d,
                "scores_3d": scores_3d,
                "labels_3d": labels_3d
            }
            result_old.append(result_dict)
    
    if len(result_old) == 0:
        result_old.append({
            "pts_bbox": {
                "boxes_3d": None,
                "scores_3d": None,
                "labels_3d": None
            },
            "boxes_3d": None,
            "scores_3d": None,
            "labels_3d": None
        })
    
    class PointsWrapper:
        def __init__(self, tensor):
            self.data = tensor
    
    data_old = {}
    if 'inputs' in data and 'points' in data['inputs']:
        points_tensor = data['inputs']['points']
        data_old['points'] = [[PointsWrapper(points_tensor)]]
    else:
        data_old['points'] = [[PointsWrapper(torch.empty(0, 3))]]
    
    return result_old, data_old

def convert_detections_to_simpletrack(result, score_thr=0.3):
    """将 CenterPoint 检测结果转换为 SimpleTrack 格式"""
    dets = []
    det_types = []
    
    if len(result) > 0 and result[0].get("pts_bbox"):
        boxes_3d = result[0]["pts_bbox"]['boxes_3d']
        scores_3d = result[0]["pts_bbox"]['scores_3d']
        labels_3d = result[0]["pts_bbox"]['labels_3d']
        
        if boxes_3d is not None and scores_3d is not None and labels_3d is not None:
            # 过滤低分检测
            if score_thr > 0:
                indices = scores_3d > score_thr
                boxes_3d = boxes_3d[indices]
                scores_3d = scores_3d[indices]
                labels_3d = labels_3d[indices]
            
            # 转换为 numpy
            boxes = boxes_3d.tensor.cpu().numpy() if hasattr(boxes_3d, 'tensor') else boxes_3d.cpu().numpy()
            scores = scores_3d.cpu().numpy()
            labels = labels_3d.cpu().numpy()
            
            # 转换为 SimpleTrack 格式: [x, y, z, heading, l, w, h, score]
            for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
                # box 格式: [x, y, z, l, w, h, yaw] 或 [x, y, z, l, w, h, yaw, ...]
                x, y, z = box[0], box[1], box[2]
                l, w, h = box[3], box[4], box[5]
                yaw = box[6] if len(box) > 6 else 0.0
                
                # SimpleTrack 格式: [x, y, z, heading, l, w, h, score]
                det_array = np.array([x, y, z, yaw, l, w, h, score])
                dets.append(det_array)
                
                # 类别映射
                label_int = int(label)
                if label_int < len(class_names):
                    class_name = class_names[label_int]
                    # 映射到 SimpleTrack 类型: 0=vehicle, 1=pedestrian
                    det_type = 0 if class_name != 'pedestrian' else 1
                else:
                    det_type = 0
                det_types.append(det_type)
    
    return dets, det_types

def draw_bbox_top_view(ax, x, y, l, w, yaw, color, label_text=None, linewidth=2):
    """在俯视图中绘制3D边界框的投影
    坐标系说明：
    - 输入：x向前，y向左，yaw绕z轴（从上方看逆时针为正）
    - 直接使用原始坐标，不进行旋转
    """
    # 直接使用原始坐标，不进行旋转
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    rotation_matrix = np.array([
        [cos_yaw, -sin_yaw],
        [sin_yaw, cos_yaw]
    ])
    
    # 边界框的四个角点（相对于中心点）
    x_corners = [l/2, l/2, -l/2, -l/2]  # 长度方向（x方向）
    y_corners = [w/2, -w/2, -w/2, w/2]  # 宽度方向（y方向）
    corners = np.vstack([x_corners, y_corners])
    rotated_corners = rotation_matrix @ corners
    world_corners = rotated_corners.T + np.array([x, y])
    
    edges = [[0, 1], [1, 2], [2, 3], [3, 0]]
    
    for edge in edges:
        ax.plot(world_corners[edge, 0], world_corners[edge, 1], 
               color=color, linewidth=linewidth, alpha=0.8)
    
    # 绘制朝向箭头（指向yaw方向，即前进方向）
    arrow_length = l / 2
    arrow_dx = arrow_length * cos_yaw
    arrow_dy = arrow_length * sin_yaw
    ax.arrow(x, y, arrow_dx, arrow_dy,
            head_width=0.3, head_length=0.3, fc=color, ec=color, linewidth=linewidth)
    
    # 添加标签
    if label_text:
        ax.text(x, y, label_text, color=color, fontsize=10, ha='center', va='center',
               bbox=dict(boxstyle="round,pad=0.3", facecolor='black', alpha=0.7))

def enhance_tracks_with_velocity_acceleration(track_results, tracker, velocity_history, current_timestamp=None, dt=0.1):
    """增强跟踪结果，添加速度和加速度信息
    
    Args:
        track_results: SimpleTrack 返回的原始跟踪结果
            - 格式: [(bbox, track_id, state_string, obj_type), ...]
        tracker: MOTModel 跟踪器对象
            - 包含所有活跃的 trackers，每个 tracker 有 motion_model.get_velocity()
        velocity_history: 速度历史字典（会被函数修改）
            - 格式: {track_id: [(timestamp, vx, vy, vz), ...]}
        current_timestamp: 当前帧的时间戳（可选，推荐提供）
            - 如果提供：使用精确的时间差计算加速度
            - 如果不提供（None）：使用默认的 dt 参数
        dt: 默认时间间隔（可选，默认 0.1 秒）
            - 当 current_timestamp 为 None 或无效时使用
    
    Returns:
        enhanced_tracks: 增强后的跟踪结果
            - 格式: [(bbox, track_id, state_string, obj_type, velocity, acceleration), ...]
            - velocity: numpy.ndarray, shape=(3,), [vx, vy, vz]，单位：m/s
            - acceleration: numpy.ndarray, shape=(3,), [ax, ay, az]，单位：m/s²
    """
    enhanced_tracks = []
    current_velocities = {}  # {track_id: [vx, vy, vz]}
    
    # 从 tracker 中提取当前速度
    for trk in tracker.trackers:
        track_id = trk.id
        velocity = None
        if hasattr(trk, 'get_velocity'):
            velocity = trk.get_velocity()
        elif hasattr(trk, 'motion_model') and hasattr(trk.motion_model, 'get_velocity'):
            velocity = trk.motion_model.get_velocity()
        
        if velocity is not None:
            # 确保速度是 numpy 数组格式
            if isinstance(velocity, list):
                velocity = np.array(velocity)
            elif not isinstance(velocity, np.ndarray):
                try:
                    velocity = np.array([velocity[0], velocity[1], velocity[2] if len(velocity) > 2 else 0.0])
                except (TypeError, IndexError):
                    velocity = np.array([0.0, 0.0, 0.0])
            
            # 确保是 3D 速度
            if len(velocity) < 3:
                velocity = np.append(velocity, [0.0] * (3 - len(velocity)))
            elif len(velocity) > 3:
                velocity = velocity[:3]
            
            current_velocities[track_id] = velocity
    
    # 计算加速度并增强跟踪结果
    for track_result in track_results:
        if len(track_result) >= 4:
            bbox, track_id, state, obj_type = track_result
            
            # 获取当前速度
            velocity = current_velocities.get(track_id, np.array([0.0, 0.0, 0.0]))
            
            # 计算加速度（通过速度变化）
            acceleration = np.array([0.0, 0.0, 0.0])
            if track_id in velocity_history and len(velocity_history[track_id]) > 0:
                # 获取上一帧的速度和时间戳
                prev_timestamp, prev_vx, prev_vy, prev_vz = velocity_history[track_id][-1]
                prev_velocity = np.array([prev_vx, prev_vy, prev_vz])
                
                # 计算实际时间差
                actual_dt = dt
                if current_timestamp is not None and prev_timestamp is not None:
                    actual_dt = current_timestamp - prev_timestamp
                    if actual_dt <= 0:
                        actual_dt = dt  # 如果时间差无效，使用默认值
                
                # 计算加速度：a = (v_current - v_previous) / dt
                if actual_dt > 0:
                    acceleration = (velocity - prev_velocity) / actual_dt
            
            # 增强跟踪结果：添加速度和加速度
            enhanced_result = track_result + (velocity, acceleration)
            enhanced_tracks.append(enhanced_result)
            
            # 更新速度历史
            if track_id not in velocity_history:
                velocity_history[track_id] = []
            velocity_history[track_id].append((current_timestamp, velocity[0], velocity[1], velocity[2]))
            # 只保留最近 10 帧的速度历史
            if len(velocity_history[track_id]) > 10:
                velocity_history[track_id].pop(0)
        else:
            # 如果格式不正确，保持原样
            enhanced_tracks.append(track_result)
    
    return enhanced_tracks

def visualize_frame_with_tracking(points, detections, tracks, output_path, score_thr=0.3):
    """可视化单帧：点云 + 检测框 + 跟踪ID + 速度和加速度"""
    fig = plt.figure(figsize=(16, 12), facecolor='black')
    ax = fig.add_subplot(111)
    ax.set_facecolor('black')
    fig.patch.set_facecolor('black')
    
    # 绘制点云（直接使用原始坐标）
    if len(points) > 0 and points.shape[1] >= 3:
        z = points[:, 2]
        ax.scatter(points[:, 0], points[:, 1], c=z, cmap='viridis', s=1, alpha=0.8)
    
    # 颜色映射
    color_map = {
        0: [1, 0, 0],  # vehicle - 红色
        1: [0, 1, 0],  # pedestrian - 绿色
    }
    
    # 绘制跟踪结果（优先显示跟踪框）
    active_tracks = []
    for track_result in tracks:
        # 增强后的格式：[(bbox, id, state, obj_type, velocity, acceleration), ...]
        # 或原始格式：[(bbox, id, state, obj_type), ...]
        if len(track_result) >= 4:
            bbox, track_id, state, obj_type = track_result[0], track_result[1], track_result[2], track_result[3]
            # 检查状态字符串是否以 'alive' 开头（包括 'alive_1_0', 'alive_0_1' 等）
            if isinstance(state, str) and state.startswith('alive'):
                # 提取速度和加速度（如果存在）
                velocity = track_result[4] if len(track_result) > 4 else None
                acceleration = track_result[5] if len(track_result) > 5 else None
                active_tracks.append((bbox, track_id, obj_type, velocity, acceleration))
    
    # 如果有跟踪结果，绘制跟踪框
    if len(active_tracks) > 0:
        print(f"  Drawing {len(active_tracks)} active tracks")
        for track_info in active_tracks:
            bbox, track_id, obj_type = track_info[0], track_info[1], track_info[2]
            velocity = track_info[3] if len(track_info) > 3 else None
            acceleration = track_info[4] if len(track_info) > 4 else None
            
            # 处理 BBox 对象
            if isinstance(bbox, BBox):
                x, y, z = bbox.x, bbox.y, bbox.z
                l, w, h = bbox.l, bbox.w, bbox.h
                yaw = bbox.o if bbox.o is not None else 0.0
            elif isinstance(bbox, np.ndarray):
                # 数组格式: [x, y, z, heading, l, w, h, score]
                if len(bbox) >= 7:
                    x, y, z = bbox[0], bbox[1], bbox[2]
                    yaw = bbox[3] if len(bbox) > 3 else 0.0
                    l, w, h = bbox[4], bbox[5], bbox[6]
                else:
                    continue
            else:
                print(f"  Warning: Unknown bbox type: {type(bbox)}")
                continue
            
            color = color_map.get(obj_type, [1, 1, 1])
            
            # 构建标签文本，包含速度和加速度信息
            label_parts = [f'ID:{track_id}']
            if velocity is not None:
                if isinstance(velocity, np.ndarray):
                    speed = np.sqrt(velocity[0]**2 + velocity[1]**2 + velocity[2]**2)
                    label_parts.append(f'v:{speed:.1f}m/s')
                elif isinstance(velocity, (list, tuple)) and len(velocity) >= 2:
                    speed = np.sqrt(velocity[0]**2 + velocity[1]**2 + (velocity[2]**2 if len(velocity) > 2 else 0))
                    label_parts.append(f'v:{speed:.1f}m/s')
            
            if acceleration is not None:
                if isinstance(acceleration, np.ndarray):
                    accel_mag = np.sqrt(acceleration[0]**2 + acceleration[1]**2 + acceleration[2]**2)
                    label_parts.append(f'a:{accel_mag:.1f}m/s²')
                elif isinstance(acceleration, (list, tuple)) and len(acceleration) >= 2:
                    accel_mag = np.sqrt(acceleration[0]**2 + acceleration[1]**2 + (acceleration[2]**2 if len(acceleration) > 2 else 0))
                    label_parts.append(f'a:{accel_mag:.1f}m/s²')
            
            label_text = '\n'.join(label_parts)
            draw_bbox_top_view(ax, x, y, l, w, yaw, color, label_text, linewidth=2.5)
    
    # 如果没有跟踪结果，绘制检测框（用于调试）
    if len(active_tracks) == 0 and len(detections) > 0:
        print(f"  Warning: No active tracks, drawing {len(detections)} detections instead")
        for i, det in enumerate(detections):
            if isinstance(det, np.ndarray) and len(det) >= 7:
                x, y, z = det[0], det[1], det[2]
                yaw = det[3] if len(det) > 3 else 0.0
                l, w, h = det[4], det[5], det[6]
                color = [1, 0.5, 0]  # 橙色表示检测框
                label_text = f'Det:{i}'
                draw_bbox_top_view(ax, x, y, l, w, yaw, color, label_text, linewidth=2)
    
    # 隐藏坐标轴
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    
    ax.set_aspect('equal')
    
    # 自动调整坐标范围（直接使用原始坐标）
    if len(points) > 0:
        x_min, x_max = points[:, 0].min(), points[:, 0].max()
        y_min, y_max = points[:, 1].min(), points[:, 1].max()
        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        x_range = x_max - x_min
        y_range = y_max - y_min
        max_range = max(x_range, y_range) * 1.1
        ax.set_xlim(x_center - max_range/2, x_center + max_range/2)
        ax.set_ylim(y_center - max_range/2, y_center + max_range/2)
    
    plt.tight_layout(pad=0)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                pad_inches=0, facecolor='black', edgecolor='none')
    plt.close()

def create_video_from_images(image_folder, output_video, fps=10):
    """将图像序列合成为视频"""
    images = [img for img in os.listdir(image_folder) if img.endswith((".png", ".jpg"))]
    images.sort()
    
    if not images:
        print("No images found to create video")
        return False
    
    # 读取第一张图像获取尺寸
    first_image = cv2.imread(os.path.join(image_folder, images[0]))
    if first_image is None:
        print(f"Failed to read first image: {images[0]}")
        return False
        
    height, width = first_image.shape[:2]
    
    # 确保尺寸是偶数（某些编码器要求）
    if width % 2 != 0:
        width += 1
    if height % 2 != 0:
        height += 1
    
    # 尝试使用不同的编码器
    # 优先使用 H.264，如果失败则使用 mp4v
    fourcc_list = [
        ('avc1', 'H.264'),
        ('mp4v', 'MPEG-4'),
        ('XVID', 'XVID'),
    ]
    
    video_writer = None
    for fourcc_code, codec_name in fourcc_list:
        try:
            fourcc = cv2.VideoWriter_fourcc(*fourcc_code)
            video_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
            if video_writer.isOpened():
                print(f"Using codec: {codec_name} ({fourcc_code})")
                break
            else:
                video_writer.release()
                video_writer = None
        except Exception as e:
            print(f"Failed to initialize {codec_name}: {e}")
            if video_writer is not None:
                video_writer.release()
                video_writer = None
    
    if video_writer is None or not video_writer.isOpened():
        print(f"Error: Failed to create video writer. Trying alternative method...")
        # 如果所有编码器都失败，尝试使用 libx264（需要系统支持）
        try:
            fourcc = cv2.VideoWriter_fourcc(*'H264')
            video_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
            if not video_writer.isOpened():
                print("Error: All video codecs failed. Video creation aborted.")
                return False
        except:
            print("Error: All video codecs failed. Video creation aborted.")
            return False
    
    success_count = 0
    for i, image_name in enumerate(images):
        image_path = os.path.join(image_folder, image_name)
        image = cv2.imread(image_path)
        if image is not None:
            # 确保图像尺寸一致
            if image.shape[:2] != (height, width):
                image = cv2.resize(image, (width, height))
            
            # 确保图像是 BGR 格式（3通道）
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            
            ret = video_writer.write(image)
            if ret:
                success_count += 1
            else:
                print(f"Warning: Failed to write frame {i+1}/{len(images)}: {image_name}")
        else:
            print(f"Failed to read image: {image_name}")
    
    video_writer.release()
    
    if success_count > 0:
        print(f"Video saved to: {output_video} ({success_count}/{len(images)} frames written)")
        return True
    else:
        print(f"Error: No frames were written to video")
        return False

def main():
    parser = ArgumentParser()
    parser.add_argument('--config', default="configs/centerpoint/centerpoint_voxel01_second_secfpn_head-circlenms_8xb4-cyclic-20e_nus-3d.py", 
                       help='Config file')
    parser.add_argument('--checkpoint', 
                       default="checkpoint/centerpoint_01voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220810_030004-9061688e.pth", 
                       help='Checkpoint file')
    parser.add_argument('--path', default="data_ZSKJ", help='Point cloud data path')
    parser.add_argument('--device', default='cuda:0', help='Device used for inference')
    parser.add_argument('--score-thr', type=float, default=0.3, help='Detection score threshold')
    parser.add_argument('--out-dir', type=str, default='work_dirs/test_tracking', help='Output directory')
    parser.add_argument('--track-config', type=str, 
                       default='SimpleTrack-Realtime/configs/nuscenes_giou.yaml',
                       help='SimpleTrack-Realtime config file')
    parser.add_argument('--fps', type=int, default=10, help='FPS for output video')
    parser.add_argument('--create-video', action='store_true', default=True, help='Create video from result images')
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    images_dir = os.path.join(args.out_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    # 初始化检测模型
    print("Initializing detection model...")
    model = init_model(args.config, args.checkpoint, device=args.device)
    print("Detection model initialized successfully!")
    
    # 加载 SimpleTrack 配置
    print(f"Loading SimpleTrack config from {args.track_config}")
    with open(args.track_config, 'r') as f:
        track_configs = yaml.load(f, Loader=yaml.Loader)
    
    # 初始化跟踪器
    print("Initializing SimpleTrack tracker...")
    tracker = MOTModel(track_configs)
    print("Tracker initialized successfully!")
    
    # 检查点云文件格式
    files = sorted([f for f in os.listdir(args.path) if f.endswith('.bin')])
    if not files:
        print(f"No point cloud files found in {args.path}")
        return
    
    # 检查第一个文件的维度
    first_file = os.path.join(args.path, files[0])
    try:
        points_data = np.fromfile(first_file, dtype=np.float32)
        total_floats = len(points_data)
        for dim in [4, 5, 6, 3]:
            if total_floats % dim == 0:
                detected_dim = dim
                n_points = total_floats // dim
                print(f"Detected point cloud dimension: {detected_dim}D ({n_points} points)")
                break
        else:
            detected_dim = 4
            print(f"Warning: Could not determine point cloud dimension, using default: {detected_dim}D")
        
        # 调整配置
        if detected_dim != model.cfg.test_dataloader.dataset.pipeline[0].get('load_dim', 5):
            print(f"Adjusting load_dim from {model.cfg.test_dataloader.dataset.pipeline[0].get('load_dim', 5)} to {detected_dim}")
            model.cfg.test_dataloader.dataset.pipeline[0]['load_dim'] = detected_dim
            model.cfg.test_dataloader.dataset.pipeline[0]['use_dim'] = detected_dim
            if isinstance(model.cfg.test_dataloader.dataset.pipeline[0].get('use_dim'), list):
                model.cfg.test_dataloader.dataset.pipeline[0]['use_dim'] = list(range(detected_dim))
        
        # 处理 4 维点云
        if detected_dim == 4:
            pipeline = model.cfg.test_dataloader.dataset.pipeline
            indices_to_remove = []
            for i, step in enumerate(pipeline):
                if step.get('type') == 'LoadPointsFromMultiSweeps':
                    print(f"Removing LoadPointsFromMultiSweeps from pipeline")
                    indices_to_remove.append(i)
            
            for i in reversed(indices_to_remove):
                pipeline.pop(i)
            
            load_file_idx = -1
            for i, step in enumerate(pipeline):
                if step.get('type') == 'LoadPointsFromFile':
                    load_file_idx = i
                    break
            
            if load_file_idx >= 0:
                print(f"Adding PadPointsTo5D transform after LoadPointsFromFile")
                pad_transform = dict(type='PadPointsTo5D')
                pipeline.insert(load_file_idx + 1, pad_transform)
    except Exception as e:
        print(f"Warning: Could not check point cloud format: {e}")
        print("Using default configuration (load_dim=5)")
    
    # 处理每一帧
    print(f"\nProcessing {len(files)} frames...")
    frame_timestamp = 0.0
    dt = 0.1  # 假设 10Hz，每帧 0.1 秒
    
    # 用于跟踪位置变化历史（诊断平滑性）
    track_history = {}  # {track_id: [(frame_idx, x, y, z), ...]}
    # 用于跟踪速度历史（计算加速度）
    velocity_history = {}  # {track_id: [(timestamp, vx, vy, vz), ...]}
    
    for i, file in enumerate(files):
        print(f"\nProcessing frame {i+1}/{len(files)}: {file}")
        file_path = os.path.join(args.path, file)
        
        # 0. 验证点云文件
        try:
            points_data = np.fromfile(file_path, dtype=np.float32)
            if len(points_data) == 0:
                print(f"  ⚠️  Warning: Empty point cloud file, skipping...")
                continue
            # 检查点云维度
            total_floats = len(points_data)
            valid_dims = [3, 4, 5, 6]
            valid_dim = None
            for dim in valid_dims:
                if total_floats % dim == 0:
                    valid_dim = dim
                    n_points = total_floats // dim
                    if n_points > 0:
                        break
            if valid_dim is None or n_points == 0:
                print(f"  ⚠️  Warning: Invalid point cloud format (total_floats={total_floats}), skipping...")
                continue
            if n_points < 10:
                print(f"  ⚠️  Warning: Too few points ({n_points}), skipping...")
                continue
        except Exception as e:
            print(f"  ⚠️  Warning: Failed to read point cloud file: {e}, skipping...")
            continue
        
        # 1. 检测（添加错误处理）
        try:
            result, data = inference_detector(model, file_path)
            result, data = convert_result_format(result, data)
        except RuntimeError as e:
            error_msg = str(e)
            if "cuda" in error_msg.lower() or "out of memory" in error_msg.lower() or "cuda execution failed" in error_msg.lower():
                print(f"  ❌ CUDA Error: {error_msg[:200]}...")
                print(f"  ⚠️  Skipping this frame due to CUDA error (may be OOM or invalid data)...")
                # 清理 GPU 缓存
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                continue
            else:
                print(f"  ❌ Runtime Error: {error_msg[:200]}...")
                print(f"  ⚠️  Skipping this frame...")
                continue
        except Exception as e:
            print(f"  ❌ Error during detection: {str(e)[:200]}...")
            print(f"  ⚠️  Skipping this frame...")
            # 清理 GPU 缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        
        # 1.1 打印原始检测结果（在转换之前）
        raw_detection_count = 0
        if len(result) > 0 and result[0].get("pts_bbox"):
            boxes_3d = result[0]["pts_bbox"].get('boxes_3d')
            scores_3d = result[0]["pts_bbox"].get('scores_3d')
            labels_3d = result[0]["pts_bbox"].get('labels_3d')
            
            if boxes_3d is not None and scores_3d is not None and labels_3d is not None:
                # 获取检测数量
                if hasattr(boxes_3d, '__len__'):
                    raw_detection_count = len(boxes_3d)
                elif hasattr(boxes_3d, 'shape'):
                    raw_detection_count = boxes_3d.shape[0] if len(boxes_3d.shape) > 0 else 0
                else:
                    raw_detection_count = 0
                
                if raw_detection_count > 0:
                    # 转换为 numpy 以便打印
                    try:
                        scores_np = scores_3d.cpu().numpy() if hasattr(scores_3d, 'cpu') else np.array(scores_3d)
                        labels_np = labels_3d.cpu().numpy() if hasattr(labels_3d, 'cpu') else np.array(labels_3d)
                        print(f"  ✓ Raw detections from model: {raw_detection_count} objects")
                        print(f"    Score range: [{scores_np.min():.3f}, {scores_np.max():.3f}]")
                        above_thr = (scores_np > args.score_thr).sum()
                        print(f"    Scores above threshold ({args.score_thr}): {above_thr}/{raw_detection_count}")
                        # 显示各类别的检测数量
                        unique_labels, counts = np.unique(labels_np, return_counts=True)
                        for label, count in zip(unique_labels, counts):
                            class_name = class_names[int(label)] if int(label) < len(class_names) else f"unknown_{int(label)}"
                            print(f"    {class_name}: {count} detections")
                    except Exception as e:
                        print(f"  Raw detections from model: {raw_detection_count} objects (error printing details: {e})")
                else:
                    print(f"  ✗ Raw detections from model: 0 objects (boxes_3d is empty)")
            else:
                print(f"  ✗ Raw detections from model: None (boxes_3d={boxes_3d is not None}, "
                      f"scores_3d={scores_3d is not None}, labels_3d={labels_3d is not None})")
        else:
            print(f"  ✗ Raw detections from model: No result or no pts_bbox")
        
        # 2. 获取点云
        points = data['points'][0][0].data.cpu().numpy()
        
        # 3. 转换检测结果为 SimpleTrack 格式
        dets, det_types = convert_detections_to_simpletrack(result, args.score_thr)
        print(f"  Detections after filtering (score_thr={args.score_thr}): {len(dets)} objects")
        
        # 4. 准备 ego 位姿（如果没有真实数据，使用单位矩阵）
        ego_matrix = np.eye(4)
        
        # 5. 准备 aux_info（根据配置决定是否需要 velos）
        aux_info = {'is_key_frame': True}
        # 如果配置中启用了速度跟踪，需要提供 velos（即使没有真实速度数据）
        if track_configs.get('running', {}).get('has_velo', False):
            # 为每个检测提供速度（如果没有真实数据，使用 [0, 0]）
            aux_info['velos'] = [[0.0, 0.0] for _ in dets] if len(dets) > 0 else None
        
        # 6. 准备 FrameData
        frame_data = FrameData(
            dets=dets,
            ego=ego_matrix,
            time_stamp=frame_timestamp,
            pc=points[:, :3] if len(points) > 0 else None,  # 只取 xyz
            det_types=det_types,
            aux_info=aux_info
        )
        
        # 诊断信息：时间戳和帧间隔
        if i > 0:
            prev_timestamp = frame_timestamp - dt
            time_lag = frame_timestamp - prev_timestamp
            print(f"  Time info: timestamp={frame_timestamp:.3f}s, time_lag={time_lag:.3f}s (dt={dt:.3f}s)")
        else:
            print(f"  Time info: timestamp={frame_timestamp:.3f}s (first frame)")
        
        # 7. 执行跟踪
        track_results = tracker.frame_mot(frame_data)
        
        # 7.1 增强跟踪结果，添加速度和加速度信息
        enhanced_track_results = enhance_tracks_with_velocity_acceleration(
            track_results, tracker, velocity_history, current_timestamp=frame_timestamp, dt=dt
        )
        
        # SimpleTrack 返回的状态格式是 'alive_{recent_state}_{time_since_update}'
        # 例如: 'alive_1_0' 表示活跃且有高分数关联，'alive_0_1' 表示活跃但无高分数关联
        # 显示所有以 'alive' 开头的轨迹
        active_tracks = [r for r in enhanced_track_results if len(r) >= 4 and 
                        isinstance(r[2], str) and r[2].startswith('alive')]
        print(f"  Tracks: {len(active_tracks)} active tracks (all alive states)")
        
        # 调试信息：打印跟踪结果详情
        print(f"  Total track results: {len(enhanced_track_results)}")
        print(f"  Tracker internal state: {len(tracker.trackers)} trackers maintained")
        
        # 诊断：检查跟踪的平滑性（跨帧位置变化）和速度/加速度信息
        if len(active_tracks) > 0:
            print(f"  === Tracking Analysis (Position, Velocity, Acceleration) ===")
            for track_result in active_tracks[:5]:  # 分析前5个轨迹
                track_bbox = track_result[0]
                track_id = track_result[1]
                state = track_result[2]
                velocity = track_result[4] if len(track_result) > 4 else None
                acceleration = track_result[5] if len(track_result) > 5 else None
                
                # 获取当前位置
                if isinstance(track_bbox, BBox):
                    track_pos = np.array([track_bbox.x, track_bbox.y, track_bbox.z])
                    x, y, z = track_bbox.x, track_bbox.y, track_bbox.z
                elif isinstance(track_bbox, np.ndarray):
                    track_pos = track_bbox[:3]
                    x, y, z = track_bbox[0], track_bbox[1], track_bbox[2]
                else:
                    continue
                
                # 记录位置历史
                if track_id not in track_history:
                    track_history[track_id] = []
                track_history[track_id].append((i, x, y, z))
                
                # 计算跨帧位移（如果有多帧历史）
                displacement_info = ""
                if len(track_history[track_id]) >= 2:
                    prev_frame, prev_x, prev_y, prev_z = track_history[track_id][-2]
                    displacement = np.sqrt((x - prev_x)**2 + (y - prev_y)**2 + (z - prev_z)**2)
                    frames_diff = i - prev_frame
                    if frames_diff > 0:
                        avg_displacement = displacement / frames_diff
                        displacement_info = f", displacement={displacement:.3f}m over {frames_diff} frames (avg={avg_displacement:.3f}m/frame)"
                
                # 速度和加速度信息
                velo_info = ""
                if velocity is not None:
                    if isinstance(velocity, np.ndarray):
                        vx, vy, vz = velocity[0], velocity[1], velocity[2] if len(velocity) > 2 else 0.0
                        speed = np.sqrt(vx**2 + vy**2 + vz**2)
                        velo_info = f", velocity=({vx:.2f}, {vy:.2f}, {vz:.2f}) m/s, speed={speed:.2f} m/s"
                    elif isinstance(velocity, (list, tuple)) and len(velocity) >= 2:
                        vx, vy = velocity[0], velocity[1]
                        vz = velocity[2] if len(velocity) > 2 else 0.0
                        speed = np.sqrt(vx**2 + vy**2 + vz**2)
                        velo_info = f", velocity=({vx:.2f}, {vy:.2f}, {vz:.2f}) m/s, speed={speed:.2f} m/s"
                
                accel_info = ""
                if acceleration is not None:
                    if isinstance(acceleration, np.ndarray):
                        ax, ay, az = acceleration[0], acceleration[1], acceleration[2] if len(acceleration) > 2 else 0.0
                        accel_mag = np.sqrt(ax**2 + ay**2 + az**2)
                        accel_info = f", acceleration=({ax:.2f}, {ay:.2f}, {az:.2f}) m/s², magnitude={accel_mag:.2f} m/s²"
                    elif isinstance(acceleration, (list, tuple)) and len(acceleration) >= 2:
                        ax, ay = acceleration[0], acceleration[1]
                        az = acceleration[2] if len(acceleration) > 2 else 0.0
                        accel_mag = np.sqrt(ax**2 + ay**2 + az**2)
                        accel_info = f", acceleration=({ax:.2f}, {ay:.2f}, {az:.2f}) m/s², magnitude={accel_mag:.2f} m/s²"
                
                print(f"    Track ID {track_id}: pos=({x:.2f}, {y:.2f}, {z:.2f}){displacement_info}{velo_info}{accel_info}, state={state}")
        
        if len(active_tracks) > 0:
            sample_track = active_tracks[0]
            track_id = sample_track[1]
            state = sample_track[2]
            obj_type = sample_track[3] if len(sample_track) > 3 else None
            velocity = sample_track[4] if len(sample_track) > 4 else None
            acceleration = sample_track[5] if len(sample_track) > 5 else None
            
            print(f"  Sample track: ID={track_id}, state={state}, type={obj_type}")
            bbox = sample_track[0]
            if isinstance(bbox, BBox):
                print(f"    BBox: x={bbox.x:.2f}, y={bbox.y:.2f}, z={bbox.z:.2f}, "
                      f"l={bbox.l:.2f}, w={bbox.w:.2f}, h={bbox.h:.2f}, yaw={bbox.o:.2f}")
            elif isinstance(bbox, np.ndarray):
                print(f"    BBox array: {bbox}")
            
            if velocity is not None:
                if isinstance(velocity, np.ndarray):
                    speed = np.sqrt(velocity[0]**2 + velocity[1]**2 + (velocity[2]**2 if len(velocity) > 2 else 0))
                    print(f"    Velocity: ({velocity[0]:.2f}, {velocity[1]:.2f}, {velocity[2] if len(velocity) > 2 else 0.0:.2f}) m/s, speed={speed:.2f} m/s")
            
            if acceleration is not None:
                if isinstance(acceleration, np.ndarray):
                    accel_mag = np.sqrt(acceleration[0]**2 + acceleration[1]**2 + (acceleration[2]**2 if len(acceleration) > 2 else 0))
                    print(f"    Acceleration: ({acceleration[0]:.2f}, {acceleration[1]:.2f}, {acceleration[2] if len(acceleration) > 2 else 0.0:.2f}) m/s², magnitude={accel_mag:.2f} m/s²")
        else:
            print(f"  No active tracks! All states: {[r[2] for r in enhanced_track_results[:5]]}")
        
        # 8. 可视化（使用增强后的跟踪结果）
        output_image_path = os.path.join(images_dir, f'frame_{i:04d}.png')
        visualize_frame_with_tracking(points, dets, enhanced_track_results, output_image_path, args.score_thr)
        print(f"  Saved: {output_image_path}")
        
        # 更新时间戳
        frame_timestamp += dt
    
    # 创建视频
    if args.create_video:
        video_path = os.path.join(args.out_dir, 'tracking_result.mp4')
        create_video_from_images(images_dir, video_path, args.fps)
        print(f"\nDetection and tracking completed!")
        print(f"Results saved to: {args.out_dir}")
        print(f"Video saved to: {video_path}")

if __name__ == '__main__':
    main()
