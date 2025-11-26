#!/usr/bin/env python
"""
从 no_fusion_keep_all 数据生成 pos-only 特征数据
只保留位置特征（7维：x,y,z,h,w,l,theta），去除 BEV fusion 特征
"""

import os
import numpy as np
import shutil
from tqdm import tqdm

def convert_bbox_corners_to_7params(corners):
    """
    将8个角点的3D框转换为7参数表示 (x, y, z, h, w, l, theta)
    
    Args:
        corners: (8, 3) array of 3D bounding box corners
    Returns:
        7-element array: [x, y, z, h, w, l, theta]
    """
    # 计算中心点
    center = corners.mean(axis=0)
    x, y, z = center
    
    # 计算尺寸
    # 假设corners的顺序：底面4个点(逆时针)，顶面4个点(逆时针)
    # 底面: 0-1-2-3, 顶面: 4-5-6-7
    length = np.linalg.norm(corners[0] - corners[1])  # x方向
    width = np.linalg.norm(corners[1] - corners[2])   # y方向
    height = np.linalg.norm(corners[0] - corners[4])  # z方向
    
    # 计算朝向角（yaw angle）
    # 使用底面的两个点来计算
    dx = corners[1][0] - corners[0][0]
    dy = corners[1][1] - corners[0][1]
    theta = np.arctan2(dy, dx)
    
    return np.array([x, y, z, height, width, length, theta], dtype=np.float32)

def create_pos_feature_from_bbox(bbox_7params):
    """
    从7参数框生成位置特征（用于ObservationCovarianceNet的输入）
    
    Args:
        bbox_7params: (N, 7) array of bounding boxes
    Returns:
        pos_feature: (N, 7) array - 直接使用7个参数作为特征
    """
    # 对于pos特征，直接使用7个参数即可
    # ObservationCovarianceNet会进一步处理这些特征
    return bbox_7params

def process_sequence(source_dir, target_det_dir, target_feature_dir, cav_id, seq_idx, dataset='v2v4real', global_frame_offset=0):
    """
    处理单个序列的数据
    
    Args:
        source_dir: 源数据目录 (no_fusion_keep_all/npy/)
        target_det_dir: 目标检测文件目录
        target_feature_dir: 目标特征文件目录
        cav_id: CAV ID ('ego' or '1')
        seq_idx: 序列索引
        dataset: 数据集类型 ('v2v4real' or 'nuscenes')
        global_frame_offset: 全局帧偏移（V2V4Real按累积帧数编号）
    
    Returns:
        num_frames: 该序列的帧数（用于累加全局偏移）
    """
    seq_name = f"{seq_idx:04d}"
    
    # V2V4Real: 每个序列有不同的帧数
    if dataset == 'v2v4real':
        # V2V4Real验证集每个序列的帧数（从评测配置中获得）
        v2v4real_val_seq_lengths = {
            0: 147, 1: 103, 2: 139, 3: 243, 4: 136, 
            5: 138, 6: 243, 7: 421, 8: 423
        }
        # V2V4Real训练集每个序列的帧数
        v2v4real_train_seq_lengths = {
            0: 246, 1: 203, 2: 236, 3: 243, 4: 257,
            5: 174, 6: 243, 7: 243, 8: 421, 9: 146,
            10: 205, 11: 205, 12: 226, 13: 114, 14: 200,
            15: 195, 16: 186, 17: 230, 18: 243, 19: 243
        }
        
        # 根据数据集选择长度映射
        if 'train' in source_dir:
            seq_lengths = v2v4real_train_seq_lengths
        else:
            seq_lengths = v2v4real_val_seq_lengths
        
        num_frames = seq_lengths.get(seq_idx, 147)
        
        if num_frames == 0:
            print(f"[WARN] Unknown sequence {seq_name}")
            return 0
    else:
        num_frames = 40  # nuScenes固定40帧
    
    print(f"Processing sequence {seq_name} ({cav_id}): {num_frames} frames (global offset: {global_frame_offset})")
    
    # 创建检测文件
    det_file_path = os.path.join(target_det_dir, cav_id, f"{seq_name}.txt")
    os.makedirs(os.path.dirname(det_file_path), exist_ok=True)
    
    det_lines = []
    
    for frame_idx in tqdm(range(num_frames), desc=f"Seq {seq_name}"):
        # V2V4Real使用全局帧编号
        global_frame_idx = global_frame_offset + frame_idx
        
        # 读取原始数据
        frame_name = f"{global_frame_idx:04d}"
        pred_file = os.path.join(source_dir, cav_id, f"{frame_name}_pred.npy")
        score_file = os.path.join(source_dir, cav_id, f"{frame_name}_pred_score.npy")
        trans_file = os.path.join(source_dir, cav_id, f"{frame_name}_transformation_matrix.npy")
        
        if not os.path.exists(pred_file):
            print(f"[WARN] Missing file: {pred_file}")
            continue
        
        # 加载数据
        pred_corners = np.load(pred_file)  # (N, 8, 3)
        pred_scores = np.load(score_file)   # (N,)
        
        # 转换为AB3DMOT格式并保存
        for det_idx, (corners, score) in enumerate(zip(pred_corners, pred_scores)):
            # 转换为7参数
            bbox_7 = convert_bbox_corners_to_7params(corners)
            x, y, z, h, w, l, theta = bbox_7
            
            # AB3DMOT格式：frame,id,2D_bbox(4个-1.00),h,w,l,x,y,z,theta,score
            line = f"{frame_idx},2,-1.00,-1.00,-1.00,-1.00,{h:.2f},{w:.2f},{l:.2f},{x:.2f},{y:.2f},{z:.2f},{theta:.2f},{score:.2f},-10.00\n"
            det_lines.append(line)
        
        # 复制transformation_matrix（坐标变换需要）
        if os.path.exists(trans_file):
            target_trans_file = os.path.join(target_feature_dir, cav_id, f"{frame_name}_transformation_matrix.npy")
            os.makedirs(os.path.dirname(target_trans_file), exist_ok=True)
            shutil.copy(trans_file, target_trans_file)
    
    # 写入检测文件
    with open(det_file_path, 'w') as f:
        f.writelines(det_lines)
    
    print(f"✓ Saved {len(det_lines)} detections to {det_file_path}")
    
    return num_frames

def main():
    # 配置路径
    source_base = '/home/zhihua/下载/codes/DMSTrack_master/V2V4Real/official_models'
    target_base = '/home/zhihua/下载/codes/DMSTrack_master/V2V4Real/official_models'
    
    # 源数据（包含检测和BEV特征）
    source_train_dir = os.path.join(source_base, 'train_no_fusion_keep_all/npy')
    source_val_dir = os.path.join(source_base, 'no_fusion_keep_all/npy')
    
    # 目标数据（只包含pos特征）
    target_train_name = 'train_pos_only'
    target_val_name = 'pos_only'
    
    target_train_det = os.path.join(target_base, target_train_name, 'detection')
    target_train_feature = os.path.join(target_base, target_train_name, 'npy')
    
    target_val_det = os.path.join(target_base, target_val_name, 'detection')
    target_val_feature = os.path.join(target_base, target_val_name, 'npy')
    
    # V2V4Real数据集配置
    train_sequences = list(range(20))  # 训练集：0000-0019
    val_sequences = list(range(9))     # 验证集：0000-0008
    cav_ids = ['ego', '1']
    
    print("=" * 60)
    print("生成 pos-only 特征数据")
    print("=" * 60)
    print(f"源目录（训练）: {source_train_dir}")
    print(f"源目录（验证）: {source_val_dir}")
    print(f"目标目录（训练）: {target_train_det}")
    print(f"目标目录（验证）: {target_val_det}")
    print("=" * 60)
    
    # 处理验证集
    print("\n[1/2] 处理验证集...")
    for cav_id in cav_ids:
        print(f"\nCAV: {cav_id}")
        global_offset = 0
        for seq_idx in val_sequences:
            try:
                num_frames = process_sequence(
                    source_val_dir,
                    target_val_det,
                    target_val_feature,
                    cav_id,
                    seq_idx,
                    dataset='v2v4real',
                    global_frame_offset=global_offset
                )
                global_offset += num_frames
            except Exception as e:
                print(f"[ERROR] Failed to process seq {seq_idx:04d} ({cav_id}): {e}")
                import traceback
                traceback.print_exc()
    
    # 处理训练集
    print("\n[2/2] 处理训练集...")
    for cav_id in cav_ids:
        print(f"\nCAV: {cav_id}")
        global_offset = 0
        for seq_idx in train_sequences:
            try:
                num_frames = process_sequence(
                    source_train_dir,
                    target_train_det,
                    target_train_feature,
                    cav_id,
                    seq_idx,
                    dataset='v2v4real',
                    global_frame_offset=global_offset
                )
                global_offset += num_frames
            except Exception as e:
                print(f"[ERROR] Failed to process seq {seq_idx:04d} ({cav_id}): {e}")
                import traceback
                traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("✓ 数据生成完成！")
    print("=" * 60)
    print(f"验证集检测文件: {target_val_det}")
    print(f"验证集特征文件: {target_val_feature}")
    print(f"训练集检测文件: {target_train_det}")
    print(f"训练集特征文件: {target_train_feature}")
    print("\n使用方法:")
    print("  python main_dkf.py --det_name pos_only --feature pos --seq_eval_mode all")
    print("=" * 60)

if __name__ == '__main__':
    main()
