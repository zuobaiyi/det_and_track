#!/usr/bin/env python
"""
为pos_only数据创建占位符特征文件
pos特征不需要BEV特征，但代码仍然尝试加载，所以创建空占位符
"""

import os
import numpy as np
from tqdm import tqdm

def create_dummy_features(target_dir, num_frames, cav_id):
    """
    创建占位符特征文件（全零向量）
    
    对于pos特征，ObservationCovarianceNet实际上不使用这些特征
    它只使用检测框的7个参数 (x, y, z, h, w, l, theta)
    """
    os.makedirs(os.path.join(target_dir, cav_id), exist_ok=True)
    
    for frame_idx in tqdm(range(num_frames), desc=f"Creating dummy features ({cav_id})"):
        frame_name = f"{frame_idx:04d}"
        
        # 创建4D占位符 (1, 1, 1, 1) - 满足forward()的shape检查
        # forward_pos()实际不使用这个特征，只使用dets_in_gt_order
        dummy_feature = np.zeros((1, 1, 1, 1), dtype=np.float32)
        dummy_early_feature = np.zeros((1, 1, 1, 1), dtype=np.float32)
        
        feature_file = os.path.join(target_dir, cav_id, f"{frame_name}_feature.npy")
        early_feature_file = os.path.join(target_dir, cav_id, f"{frame_name}_early_feature.npy")
        
        np.save(feature_file, dummy_feature)
        np.save(early_feature_file, dummy_early_feature)

def main():
    # V2V4Real验证集：9个序列，总计1993帧
    val_target_dir = '/home/zhihua/下载/codes/DMSTrack_master/V2V4Real/official_models/pos_only/npy'
    val_total_frames = 1993
    
    # V2V4Real训练集：20个序列，总计7105帧
    train_target_dir = '/home/zhihua/下载/codes/DMSTrack_master/V2V4Real/official_models/train_pos_only/npy'
    train_total_frames = 7105
    
    cav_ids = ['ego', '1']
    
    print("=" * 60)
    print("创建pos_only占位符特征文件")
    print("=" * 60)
    print("注意：这些是空占位符，pos特征不使用BEV特征图")
    print("ObservationCovarianceNet会从检测框直接提取7参数特征")
    print("=" * 60)
    
    # 验证集
    print(f"\n[1/2] 验证集: {val_total_frames} 帧")
    for cav_id in cav_ids:
        create_dummy_features(val_target_dir, val_total_frames, cav_id)
    
    # 训练集
    print(f"\n[2/2] 训练集: {train_total_frames} 帧")
    for cav_id in cav_ids:
        create_dummy_features(train_target_dir, train_total_frames, cav_id)
    
    print("\n" + "=" * 60)
    print("✓ 占位符特征文件创建完成")
    print("=" * 60)
    print(f"验证集: {val_target_dir}")
    print(f"训练集: {train_target_dir}")
    print("\n现在可以运行:")
    print("  python main_dkf.py --det_name pos_only --feature pos --seq_eval_mode all")
    print("=" * 60)

if __name__ == '__main__':
    main()
