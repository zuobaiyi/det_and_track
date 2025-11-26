# Copyright (c) OpenMMLab. All rights reserved.
import os
os.environ['OPEN3D_CPU_RENDERING'] = '1'
from argparse import ArgumentParser

from mmdet3d.apis import inference_detector, init_model
#from mmdet3d.core.visualizer import  visualize_lidar, visualize_map
import cv2
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import open3d as o3d
import numpy as np
import torch
from mpl_toolkits.mplot3d import Axes3D

class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]

# 注册一个自定义的 transform 来将 4 维点云填充到 5 维
from mmdet3d.registry import TRANSFORMS
from mmcv.transforms.base import BaseTransform

@TRANSFORMS.register_module()
class PadPointsTo5D(BaseTransform):
    """将 4 维点云填充到 5 维（添加第 5 维，值为 0）"""
    
    def transform(self, results: dict) -> dict:
        """将点云从 4 维填充到 5 维"""
        points = results['points']
        if hasattr(points, 'tensor'):
            # 如果是 BasePoints 对象
            if points.tensor.shape[1] == 4:
                # 添加第 5 维（全为 0）
                pad_dim = torch.zeros(points.tensor.shape[0], 1, 
                                     dtype=points.tensor.dtype, 
                                     device=points.tensor.device)
                points.tensor = torch.cat([points.tensor, pad_dim], dim=1)
                # 更新 points_dim
                points.points_dim = 5
        elif isinstance(points, np.ndarray):
            # 如果是 numpy 数组
            if points.shape[1] == 4:
                pad_dim = np.zeros((points.shape[0], 1), dtype=points.dtype)
                points = np.concatenate([points, pad_dim], axis=1)
                results['points'] = points
        return results

def convert_result_format(result, data):
    """
    将 inference_detector 返回的新格式转换为旧格式，以兼容现有的可视化函数
    
    Args:
        result: Det3DDataSample 对象（新格式）
        data: dict 包含 'inputs' 和 'data_samples'（新格式）
    
    Returns:
        result_old: 旧格式的 result，格式为 [{"pts_bbox": {...}}] 或 [{"boxes_3d": ..., "scores_3d": ..., "labels_3d": ...}]
        data_old: 旧格式的 data，格式为 {"points": [[<object with .data attribute>]]}
    """
    # 转换 result 格式
    result_old = []
    
    # 检查是否有预测结果
    if hasattr(result, 'pred_instances_3d') and result.pred_instances_3d is not None:
        pred_instances_3d = result.pred_instances_3d
        
        # 提取检测结果
        if hasattr(pred_instances_3d, 'bboxes_3d') and pred_instances_3d.bboxes_3d is not None:
            boxes_3d = pred_instances_3d.bboxes_3d
            scores_3d = pred_instances_3d.scores_3d if hasattr(pred_instances_3d, 'scores_3d') and pred_instances_3d.scores_3d is not None else None
            labels_3d = pred_instances_3d.labels_3d if hasattr(pred_instances_3d, 'labels_3d') and pred_instances_3d.labels_3d is not None else None
            
            # 创建旧格式的 result
            result_dict = {
                "pts_bbox": {
                    "boxes_3d": boxes_3d,
                    "scores_3d": scores_3d,
                    "labels_3d": labels_3d
                },
                # 也提供直接访问的格式（用于 save_pointcloud_visualization_2d）
                "boxes_3d": boxes_3d,
                "scores_3d": scores_3d,
                "labels_3d": labels_3d
            }
            result_old.append(result_dict)
    
    # 如果没有检测结果，返回空列表（保持兼容性）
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
    
    # 转换 data 格式：从 data['inputs']['points'] 转换为 data['points'][0][0].data 格式
    data_old = {}
    
    # 创建一个包装类，使其有 .data 属性
    class PointsWrapper:
        def __init__(self, tensor):
            self.data = tensor
    
    # 从新格式提取 points
    if 'inputs' in data and 'points' in data['inputs']:
        points_tensor = data['inputs']['points']
        # 创建旧格式：data['points'] = [[PointsWrapper(points_tensor)]]
        # 这样 data['points'][0][0].data 就能访问到 tensor
        data_old['points'] = [[PointsWrapper(points_tensor)]]
    else:
        # 如果没有 points，创建一个空结构
        data_old['points'] = [[PointsWrapper(torch.empty(0, 3))]]
    
    return result_old, data_old

def draw_3d_bbox(ax, box, label, score, color_map):
    """绘制3D边界框"""
    # 提取框参数
    center = box[:3]
    dimensions = box[3:6]  # [长, 宽, 高]
    yaw = box[6] if len(box) > 6 else 0  # 偏航角
    
    # 定义局部坐标系的8个顶点
    l, w, h = dimensions
    x_corners = [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2]
    y_corners = [w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2]
    z_corners = [h/2, h/2, h/2, h/2, -h/2, -h/2, -h/2, -h/2]
    
    # 旋转矩阵 (绕Z轴)
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)
    rotation_matrix = np.array([
        [cos_yaw, -sin_yaw, 0],
        [sin_yaw, cos_yaw, 0],
        [0, 0, 1]
    ])
    
    # 转换到世界坐标系
    corners = np.vstack([x_corners, y_corners, z_corners])
    rotated_corners = rotation_matrix @ corners
    world_corners = rotated_corners.T + center
    
    # 定义边界框的边
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # 顶面
        [4, 5], [5, 6], [6, 7], [7, 4],  # 底面
        [0, 4], [1, 5], [2, 6], [3, 7]   # 侧面
    ]
    
    # 设置颜色
    color = color_map.get(label, [1, 1, 1])  # 默认白色
    
    # 绘制边
    for edge in edges:
        ax.plot3D(*world_corners[edge].T, color=color, linewidth=2, alpha=0.8)
    
    # 在框中心添加标签文本
    label_text = f'{class_names[label]}'
    ax.text(center[0], center[1], center[2] + h/2, label_text, 
            color=color, fontsize=8, ha='center')


def draw_bbox_top_view(ax, box, label, score, color_map):
    """在俯视图中绘制3D边界框的投影"""
    try:
        center = box[:3]
        dimensions = box[3:6]  # [长, 宽, 高]
        yaw = box[6] if len(box) > 6 else 0  # 偏航角
        
        l, w, h = dimensions
        
        # 定义局部坐标系的4个顶点（俯视图只需要X-Y平面）
        x_corners = [l/2, l/2, -l/2, -l/2]
        y_corners = [w/2, -w/2, -w/2, w/2]
        
        # 旋转矩阵 (绕Z轴)
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        rotation_matrix = np.array([
            [cos_yaw, -sin_yaw],
            [sin_yaw, cos_yaw]
        ])
        
        # 转换到世界坐标系
        corners = np.vstack([x_corners, y_corners])
        rotated_corners = rotation_matrix @ corners
        world_corners = rotated_corners.T + center[:2]  # 只取X,Y坐标
        
        # 定义矩形的边（闭合）
        edges = [
            [0, 1], [1, 2], [2, 3], [3, 0]
        ]
        
        # 设置颜色
        color = color_map.get(label, [1, 1, 1])  # 默认白色
        
        # 绘制边
        for edge in edges:
            ax.plot(world_corners[edge, 0], world_corners[edge, 1], 
                   color=color, linewidth=2, alpha=0.8)
        
        # 在框中心添加标签文本（可选，如果不想要文字可以注释掉）
        label_text = f'{label}:{score:.2f}'
        ax.text(center[0], center[1], label_text, 
               color=color, fontsize=8, ha='center', va='center',
               bbox=dict(boxstyle="round,pad=0.1", facecolor='black', alpha=0.7))
            
    except Exception as e:
        print(f"Error drawing top view bbox: {e}")

def save_pointcloud_visualization_2d(data, result, output_path, score_thr=0.3):
    """保存点云可视化结果 - 俯视视角，无坐标轴，全屏显示"""
    points = data['points'][0][0].data.cpu().numpy()
    
    # 创建图形 - 设置合适的尺寸比例
    fig = plt.figure(figsize=(16, 12), facecolor='black')
    
    # 创建单个子图 - 俯视视角
    ax = fig.add_subplot(111)
    
    # 设置背景色
    ax.set_facecolor('black')
    fig.patch.set_facecolor('black')
    
    # 绘制点云 - 俯视图 (X-Y)
    if len(points) > 0 and points.shape[1] >= 3:
        # 使用高度信息着色
        z = points[:, 2]
        scatter = ax.scatter(points[:, 0], points[:, 1], 
                           c=z, cmap='viridis', s=1, alpha=0.8)
    
    # 定义类别颜色映射
    color_map = {
        0: [1, 0, 0],  # 车 - 红色
        1: [0, 1, 0],  # 行人 - 绿色
        2: [0, 0, 1],  # 自行车 - 蓝色
        3: [1, 1, 0],  # 卡车 - 黄色
        4: [1, 0, 1],  # 其他 - 紫色
    }
    
    # 获取检测结果
    if len(result) > 0 and 'boxes_3d' in result[0]:
        boxes_3d = result[0]['boxes_3d']
        scores_3d = result[0]['scores_3d']
        labels_3d = result[0]['labels_3d']
        
        # 过滤低分检测框
        if score_thr > 0:
            indices = scores_3d > score_thr
            boxes_3d = boxes_3d[indices]
            scores_3d = scores_3d[indices]
            labels_3d = labels_3d[indices]
        
        # 绘制检测框
        boxes = boxes_3d.tensor.cpu().numpy() if hasattr(boxes_3d, 'tensor') else boxes_3d.cpu().numpy()
        scores = scores_3d.cpu().numpy()
        labels = labels_3d.cpu().numpy()
        
        for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            draw_bbox_top_view(ax, box, int(label), score, color_map)
    
    # 完全隐藏坐标轴
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    
    # 隐藏所有边框
    for spine in ax.spines.values():
        spine.set_visible(False)
    
    # 设置等比例，确保点云不变形
    ax.set_aspect('equal')
    
    # 自动调整坐标范围，让点云铺满整个图像
    if len(points) > 0:
        # 计算点云的边界
        x_min, x_max = points[:, 0].min(), points[:, 0].max()
        y_min, y_max = points[:, 1].min(), points[:, 1].max()
        
        # 计算中心点和范围
        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        x_range = x_max - x_min
        y_range = y_max - y_min
        
        # 使用较大的范围，确保点云不会太靠近边界
        max_range = max(x_range, y_range) * 1.1  # 增加10%的边距
        
        # 设置坐标范围
        ax.set_xlim(x_center - max_range/2, x_center + max_range/2)
        ax.set_ylim(y_center - max_range/2, y_center + max_range/2)
    
    # 调整布局，去除所有边距
    plt.tight_layout(pad=0)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    # 保存图像，去除所有边距
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                pad_inches=0, facecolor='black', edgecolor='none')
    plt.close()


def save_pointcloud_visualization_3d(data, result, output_path, score_thr=0.3):
    """保存点云可视化结果"""
    # 获取点云数
    print(f"data is {data}")
    points = data['points'][0][0].data.cpu().numpy()
    
    # 创建图形
    fig = plt.figure(figsize=(16, 12),facecolor="black")
    ax = fig.add_subplot(111, projection='3d')
    # 设置背景色
    ax.set_facecolor('black')
    fig.patch.set_facecolor('black')
    
    # 绘制点云 - 使用高度信息着色
    if points.shape[1] >= 3:
        # 使用Z坐标（高度）作为颜色
        z = points[:, 2]
        scatter = ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                           c=z, cmap='viridis', s=1, alpha=0.6)
        #plt.colorbar(scatter, ax=ax, label='Height')
    else:
        ax.scatter(points[:, 0], points[:, 1], np.zeros_like(points[:, 0]), 
                   s=1, alpha=0.6, c='blue')
    
    # 定义类别颜色映射
    color_map = {
        0: [1, 0, 0],  # 车 - 红色
        1: [0, 1, 0],  # 行人 - 绿色
        2: [0, 0, 1],  # 自行车 - 蓝色
        3: [1, 1, 0],  # 卡车 - 黄色
        4: [1, 0, 1],  # 其他 - 紫色
    }
    
    # 获取检测结果
    if len(result) > 0:
        boxes_3d = result[0]["pts_bbox"]['boxes_3d']
        scores_3d = result[0]["pts_bbox"]['scores_3d']
        labels_3d = result[0]["pts_bbox"]['labels_3d']
        
        # 过滤低分检测框
        if score_thr > 0:
            indices = scores_3d > score_thr
            boxes_3d = boxes_3d[indices]
            scores_3d = scores_3d[indices]
            labels_3d = labels_3d[indices]
        
        # 绘制检测框
        boxes = boxes_3d.tensor.cpu().numpy() if hasattr(boxes_3d, 'tensor') else boxes_3d.cpu().numpy()
        scores = scores_3d.cpu().numpy()
        labels = labels_3d.cpu().numpy()
        
        for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            draw_3d_bbox(ax, box, int(label), score, color_map)
    
    # 隐藏所有边框
    ax.set_axis_off() 
    ax._axis3don = False
    ax.grid(False)
        
    # for spine in ax.spines.values():
    #     spine.set_visible(False)
    # 设置视角
    ax.view_init(elev=80, azim=0)
    ax.set_box_aspect([1, 1, 0.3])  # Z轴压缩，更适合俯视视角
    # 设置坐标范围 - 优化俯视视角的范围
    # if len(points) > 0:
    #     x_range = points[:, 0].max() - points[:, 0].min()
    #     y_range = points[:, 1].max() - points[:, 1].min()
    #     z_range = points[:, 2].max() - points[:, 2].min()
        
    #     max_xy_range = max(x_range, y_range) * 1.5  # XY平面增加20%边距
        
    #     mid_x = (points[:, 0].max() + points[:, 0].min()) * 0.5
    #     mid_y = (points[:, 1].max() + points[:, 1].min()) * 0.5
    #     mid_z = (points[:, 2].max() + points[:, 2].min()) * 0.5
        
    #     # 设置范围
    #     ax.set_xlim(mid_x - max_xy_range/2, mid_x + max_xy_range/2)
    #     ax.set_ylim(mid_y - max_xy_range/2, mid_y + max_xy_range/2)
    #     ax.set_zlim(mid_z - z_range/2, mid_z + z_range/2)
    # # 设置相等的比例尺
    max_range = np.array([points[:, 0].max()-points[:, 0].min(), 
                         points[:, 1].max()-points[:, 1].min(), 
                         points[:, 2].max()-points[:, 2].min()]).max() / 2.0
    
    mid_x = (points[:, 0].max()+points[:, 0].min()) * 0.5
    mid_y = (points[:, 1].max()+points[:, 1].min()) * 0.5
    mid_z = (points[:, 2].max()+points[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
    # 调整布局，去除所有边距
    plt.tight_layout(pad=0)
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    
    
    # 保存图像
    plt.tight_layout()
        # 保存图像，去除所有边距
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                pad_inches=0, facecolor='black', edgecolor='none',transparent=False)
    plt.close()
    
def save_pointcloud_detection(data, result, output_path, score_thr=0.3):    
    # 获取点云数据
    points = data['points'][0][0].data.cpu().numpy()
    # 创建点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])
    
    # 设置点云颜色（根据强度或高度）
    if points.shape[1] >= 4:
        intensities = points[:, 3]
        intensities = (intensities - intensities.min()) / (
        intensities.max() - intensities.min() + 1e-6)
        colors = np.stack([intensities, intensities, intensities], axis=1)
        pcd.colors = o3d.utility.Vector3dVector(colors)
    else:
        heights = points[:, 2]
        norm_heights = (heights - heights.min()) / (
            heights.max() - heights.min() + 1e-6)
        colors = plt.cm.viridis(norm_heights)[:, :3]
        pcd.colors = o3d.utility.Vector3dVector(colors)
    
    boxes_3d = result[0]["pts_bbox"]['boxes_3d']
    scores_3d = result[0]["pts_bbox"]['scores_3d']
    labels_3d = result[0]["pts_bbox"]['labels_3d']

    if score_thr > 0:
        keep = scores_3d > score_thr
        boxes_3d = boxes_3d[keep]
        scores_3d = scores_3d[keep]
        labels_3d = labels_3d[keep]

    boxes = boxes_3d.tensor.cpu().numpy() \
        if hasattr(boxes_3d, 'tensor') else boxes_3d.cpu().numpy()
    labels = labels_3d.cpu().numpy()

    # 创建无头渲染器
    width, height = 1280, 720
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([0, 0, 0, 1])

    # 点云材质
    pcd_mat = o3d.visualization.rendering.MaterialRecord()
    pcd_mat.shader = "defaultUnlit"
    pcd_mat.point_size = 1.5
    renderer.scene.add_geometry("pointcloud", pcd, pcd_mat)

    # 定义边
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7]
    ]

    def box_lineset(center, extent, yaw, color):
        rotation = o3d.geometry.get_rotation_matrix_from_axis_angle([0, 0, yaw])
        obb = o3d.geometry.OrientedBoundingBox(center, rotation, extent)
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(obb.get_box_points())
        line_set.lines = o3d.utility.Vector2iVector(edges)
        colors = np.tile(np.asarray(color)[None, :], (len(edges), 1))
        line_set.colors = o3d.utility.Vector3dVector(colors)
        return line_set

    for idx, box in enumerate(boxes):
        yaw = box[6] if box.shape[0] > 6 else 0.0
        label = int(labels[idx])
        if label == 0:
            color = [1, 0, 0]
        elif label == 1:
            color = [0, 1, 0]
        elif label == 2:
            color = [0, 0, 1]
        else:
            color = [1, 1, 0]
        line_set = box_lineset(box[:3], box[3:6], yaw, color)
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "unlitLine"
        mat.line_width = 2.0
        renderer.scene.add_geometry(f"bbox_{idx}", line_set, mat)

    # 相机视角
    xyz = points[:, :3]
    center = xyz.mean(axis=0)
    extent = np.max(np.linalg.norm(xyz - center, axis=1)) + 1e-3
    eye = center + np.array([0, -extent, extent])
    renderer.scene.camera.look_at(center.tolist(),
                                  eye.tolist(),
                                  [0, 0, 1])
    renderer.scene.camera.set_projection(
        45.0, width / height, 0.1, 1000.0,
        o3d.visualization.rendering.Camera.FovType.Vertical)

    # 渲染输出
    image = renderer.render_to_image()
    o3d.io.write_image(output_path, image)
    

def save_pointcloud_detection_novaild(data, result, output_path, score_thr=0.3):
    """使用Open3D保存点云检测结果"""
    
    # 获取点云数据
    points = data['points'][0][0].data.cpu().numpy()
    
    # 创建点云对象
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])
    
    # 设置点云颜色（根据强度或高度）
    if points.shape[1] >= 4:
        # 使用强度值作为颜色
        intensities = points[:, 3]
        colors = np.zeros((points.shape[0], 3))
        colors[:, 0] = intensities  # 红色通道
        colors[:, 1] = intensities  # 绿色通道
        pcd.colors = o3d.utility.Vector3dVector(colors)
    else:
        # 使用高度作为颜色
        heights = points[:, 2]
        norm_heights = (heights - heights.min()) / (heights.max() - heights.min())
        colors = plt.cm.viridis(norm_heights)[:, :3]
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
    geometries = [pcd]
    # 获取检测框
    boxes_3d = result[0]["pts_bbox"]['boxes_3d']
    scores_3d = result[0]["pts_bbox"]['scores_3d']
    labels_3d = result[0]["pts_bbox"]['labels_3d']
    
    # 过滤低分检测框
    if score_thr > 0:
        indices = scores_3d > score_thr
        boxes_3d = boxes_3d[indices]
        scores_3d = scores_3d[indices]
        labels_3d = labels_3d[indices]
    
    # 创建可视化对象
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=1280, height=720, visible=False)
    vis.add_geometry(pcd)
    
    # 添加检测框
    boxes = boxes_3d.tensor.numpy() if hasattr(boxes_3d, 'tensor') else boxes_3d.cpu().numpy()
    
    for i, box in enumerate(boxes):
        # 创建3D边界框
        bbox = o3d.geometry.OrientedBoundingBox()
        bbox.center = box[:3]
        bbox.extent = box[3:6]
        bbox.R = np.eye(3)  # 简化处理，实际需要根据方向设置
        
        # 设置框的颜色（根据类别）
        label = labels_3d[i].numpy()
        if label == 0:  # 车
            color = [1, 0, 0]  # 红色
        elif label == 1:  # 行人
            color = [0, 1, 0]  # 绿色
        else:  # 其他
            color = [0, 0, 1]  # 蓝色
            
        bbox.color = color
        geometries.append(bbox)
        #vis.add_geometry(bbox)
        

    # 设置渲染器
    render = o3d.visualization.rendering.OffscreenRenderer(1280, 720)
    
    # 设置材质
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    
    # 添加几何体到场景
    for i, geometry in enumerate(geometries):
        render.scene.add_geometry(f"geometry_{i}", geometry, mat)
    
    # 设置相机
    render.scene.camera.look_at([0, 0, 0], [0, -10, 10], [0, 0, 1])
    render.scene.camera.set_projection(60.0, 1280/720, 0.1, 1000.0, o3d.visualization.rendering.Camera.FovType.Vertical)
    
    # 设置背景色
    render.scene.set_background([0, 0, 0, 1])  # 黑色背景
    
    # 渲染图像
    image = render.render_to_image()
    
    # 保存图像
    o3d.io.write_image(output_path, image)
    
     # 设置渲染选项
    # render_option = vis.get_render_option()
    # render_option.background_color = np.array([0, 0, 0])  # 黑色背景
    # render_option.point_size = 2.0  # 点大小
    # render_option.light_on = True
    # render_option.mesh_show_back_face = True
    
    # 设置视角
    # view_control = vis.get_view_control()
    # view_control.set_front([0, -1, 0])  # 设置相机前方
    # view_control.set_up([0, 0, 1])      # 设置相机上方
    # view_control.set_zoom(0.8)          # 设置缩放
    # 保存图像
    # vis.poll_events()
    # vis.update_renderer()
    # vis.capture_screen_image(output_path)
    # vis.destroy_window()
    
def create_video_from_images(image_folder, output_video, fps=10):
    """将图像序列合成为视频"""
    images = [img for img in os.listdir(image_folder) if img.endswith((".png", ".jpg"))]
    images.sort()
    
    if not images:
        print("No images found to create video")
        return
    
    # 读取第一张图像获取尺寸
    first_image = cv2.imread(os.path.join(image_folder, images[0]))
    if first_image is None:
        print(f"Failed to read first image: {images[0]}")
        return
        
    height, width, _ = first_image.shape
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    for image_name in images:
        image_path = os.path.join(image_folder, image_name)
        image = cv2.imread(image_path)
        if image is not None:
            video_writer.write(image)
        else:
            print(f"Failed to read image: {image_name}")
    
    video_writer.release()
    print(f"Video saved to: {output_video}")


def main():
    parser = ArgumentParser()
    parser.add_argument('--config',default="configs/centerpoint/centerpoint_01voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus.py", help='Config file')
    parser.add_argument('--checkpoint',default="checkpoints/centerpoint_01voxel_second_secfpn_circlenms_4x8_cyclic_20e_nus_20220810_030004-9061688e.pth", help='Checkpoint file')
    parser.add_argument('--path',default="data/nuscenes/samples/LIDAR_TOP", help='data path')
    #parser.add_argument('--path',default="data/sqdata", help='data path')
    parser.add_argument(
        '--device', default='cuda:0', help='Device used for inference')
    parser.add_argument(
        '--score-thr', type=float, default=0.3, help='bbox score threshold')
    parser.add_argument(
        '--out-dir', type=str, default='work_dirs/test', help='dir to save results')

    parser.add_argument('--fps', type=int, default=10, help='FPS for output video')
    parser.add_argument('--create-video', action='store_true',default=True, help='Create video from result images')
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    images_dir = os.path.join(args.out_dir,"images")
    os.makedirs(images_dir, exist_ok=True)
    
    # 初始化模型
    print("Initializing model...")
    model = init_model(args.config, args.checkpoint, device=args.device)
    print("Model initialized successfully!")
    
    # 检查点云文件格式并调整配置
    # 先检查第一个文件来确定维度
    files = sorted([f for f in os.listdir(args.path) if f.endswith('.bin')])
    if not files:
        print(f"No point cloud files found in {args.path}")
        return
    
    # 检查第一个文件的维度
    first_file = os.path.join(args.path, files[0])
    try:
        points_data = np.fromfile(first_file, dtype=np.float32)
        total_floats = len(points_data)
        # 尝试不同的维度
        for dim in [4, 5, 6, 3]:
            if total_floats % dim == 0:
                detected_dim = dim
                n_points = total_floats // dim
                print(f"Detected point cloud dimension: {detected_dim}D ({n_points} points)")
                break
        else:
            detected_dim = 4  # 默认使用4维
            print(f"Warning: Could not determine point cloud dimension, using default: {detected_dim}D")
        
        # 如果检测到的维度与配置不同，修改配置
        if detected_dim != model.cfg.test_dataloader.dataset.pipeline[0].get('load_dim', 5):
            print(f"Adjusting load_dim from {model.cfg.test_dataloader.dataset.pipeline[0].get('load_dim', 5)} to {detected_dim}")
            model.cfg.test_dataloader.dataset.pipeline[0]['load_dim'] = detected_dim
            model.cfg.test_dataloader.dataset.pipeline[0]['use_dim'] = detected_dim
            # 如果 use_dim 是列表，也需要调整
            if isinstance(model.cfg.test_dataloader.dataset.pipeline[0].get('use_dim'), list):
                model.cfg.test_dataloader.dataset.pipeline[0]['use_dim'] = list(range(detected_dim))
        
        # 如果点云是 4 维，需要：
        # 1. 从 pipeline 中移除 LoadPointsFromMultiSweeps（因为它需要 5 维）
        # 2. 在 LoadPointsFromFile 之后添加填充步骤，将 4 维填充到 5 维（模型需要 5 维）
        if detected_dim == 4:
            pipeline = model.cfg.test_dataloader.dataset.pipeline
            # 1. 移除 LoadPointsFromMultiSweeps
            indices_to_remove = []
            for i, step in enumerate(pipeline):
                if step.get('type') == 'LoadPointsFromMultiSweeps':
                    print(f"Removing LoadPointsFromMultiSweeps from pipeline (requires 5D points, but detected {detected_dim}D)")
                    indices_to_remove.append(i)
            
            # 从后往前删除，避免索引变化
            for i in reversed(indices_to_remove):
                pipeline.pop(i)
            
            # 2. 在 LoadPointsFromFile 之后添加填充步骤
            # 找到 LoadPointsFromFile 的位置
            load_file_idx = -1
            for i, step in enumerate(pipeline):
                if step.get('type') == 'LoadPointsFromFile':
                    load_file_idx = i
                    break
            
            if load_file_idx >= 0:
                # 在 LoadPointsFromFile 之后插入填充步骤
                print(f"Adding PadPointsTo5D transform after LoadPointsFromFile to pad 4D points to 5D")
                pad_transform = dict(type='PadPointsTo5D')
                pipeline.insert(load_file_idx + 1, pad_transform)
    except Exception as e:
        print(f"Warning: Could not check point cloud format: {e}")
        print("Using default configuration (load_dim=5)")
    
    for i,file in enumerate(files):
        # build the model from a config file and a checkpoint file
        file = os.path.join(args.path,file)
        result, data = inference_detector(model,file)
        # 转换格式以兼容现有的可视化函数
        result, data = convert_result_format(result, data)
        # 保存点云图像
        output_image_path = os.path.join(images_dir, f'frame_{i:04d}.png')
        save_pointcloud_visualization_3d(data, result, output_image_path, args.score_thr)
        #save_pointcloud_detection(data, result, output_image_path, args.score_thr)
        print(f"Saved visualization: {output_image_path}") 
               
    # 创建视频
    if args.create_video:
        video_path = os.path.join(args.out_dir, 'sq2.mp4')
        create_video_from_images(images_dir, video_path, args.fps)
        print(f"Detection completed! Results saved to: {args.out_dir}")
        print(f"Video saved to: {video_path}")


if __name__ == '__main__':
    main()
