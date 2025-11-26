#!/usr/bin/env python3
"""
自动生成 nuScenes → V2V4Real 转换后的 len_record 配置
读取转换后的检测文件，统计每个序列的帧数，生成累积帧数列表
"""

import argparse
import csv
from pathlib import Path
from typing import List


def count_frames_in_sequence(seq_file: Path) -> int:
    """统计序列文件中的帧数"""
    frames = set()
    with seq_file.open() as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                frames.add(int(float(row[0])))
    return len(frames)


def generate_len_record(detection_dir: Path) -> List[int]:
    """
    生成 len_record（累积帧数列表）
    
    Args:
        detection_dir: 检测文件目录（如 .../ego/）
    
    Returns:
        累积帧数列表，如 [40, 80, 120, ...]
    """
    # 获取所有序列文件，按名称排序
    seq_files = sorted(detection_dir.glob("*.txt"))
    
    if not seq_files:
        raise ValueError(f"在 {detection_dir} 中未找到检测文件")
    
    len_record = []
    cumulative_frames = 0
    
    print(f"📊 统计序列帧数:")
    print("-" * 60)
    
    for seq_file in seq_files:
        seq_name = seq_file.stem
        frame_count = count_frames_in_sequence(seq_file)
        cumulative_frames += frame_count
        len_record.append(cumulative_frames)
        
        print(f"  {seq_name}: {frame_count:4d} 帧 (累积: {cumulative_frames:5d})")
    
    print("-" * 60)
    print(f"✅ 总共 {len(seq_files)} 个序列，{cumulative_frames} 帧")
    
    return len_record


def generate_seq_eval(detection_dir: Path) -> List[str]:
    """生成 seq_eval 列表（序列名称列表）"""
    seq_files = sorted(detection_dir.glob("*.txt"))
    return [f.stem for f in seq_files]


def main():
    parser = argparse.ArgumentParser(
        description="生成 DMSTrack 所需的 len_record 配置"
    )
    parser.add_argument(
        "--detection-dir",
        type=Path,
        required=True,
        help="检测文件目录（如 AB3DMOT/data/v2v4real/detection/centerpoint_pillar_pos_Car_val/ego）"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="输出 Python 代码片段到文件（可选）"
    )
    
    args = parser.parse_args()
    
    if not args.detection_dir.exists():
        print(f"❌ 错误: 目录不存在 {args.detection_dir}")
        return 1
    
    print("\n" + "=" * 70)
    print("DMSTrack len_record 配置生成器")
    print("=" * 70)
    print(f"\n📂 检测目录: {args.detection_dir}\n")
    
    # 生成配置
    try:
        seq_eval = generate_seq_eval(args.detection_dir)
        len_record = generate_len_record(args.detection_dir)
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        return 1
    
    # 生成 Python 代码
    print("\n" + "=" * 70)
    print("生成的配置代码（复制到 main_dkf.py）")
    print("=" * 70)
    
    code = f"""
# 自动生成的 nuScenes 配置
nuscenes_seq_eval = {seq_eval}
nuscenes_len_record = {len_record}

# 在 get_config() 函数中使用:
if 'centerpoint_pillar_nuscenes' in cfg.det_name:
    val_seq_eval = nuscenes_seq_eval
    val_len_record = nuscenes_len_record
    val_detection_feature_path = '../V2V4Real/official_models/centerpoint_pillar_pos/npy/'
"""
    
    print(code)
    
    # 保存到文件
    if args.output:
        args.output.write_text(code)
        print(f"\n✅ 配置已保存到: {args.output}")
    
    # 生成快速测试命令
    print("\n" + "=" * 70)
    print("测试命令")
    print("=" * 70)
    
    seq_mode = "all" if len(seq_eval) > 1 else seq_eval[0]
    
    test_cmd = f"""
cd DMSTrack

# 方式 1: 测试所有序列
python3 main_dkf.py \\
    --dataset v2v4real \\
    --det_name centerpoint_pillar_pos \\
    --feature pos \\
    --num_epochs 0 \\
    --seq_eval_mode all \\
    --run_evaluation_every_epoch \\
    --evaluation_split val \\
    --load_model_path ./official_models/model_ego_epoch_3.pth

# 方式 2: 测试单个序列
python3 main_dkf.py \\
    --dataset v2v4real \\
    --det_name centerpoint_pillar_pos \\
    --feature pos \\
    --num_epochs 0 \\
    --seq_eval_mode {seq_eval[0]} \\
    --evaluation_split val \\
    --load_model_path ./official_models/model_ego_epoch_3.pth
"""
    
    print(test_cmd)
    
    return 0


if __name__ == "__main__":
    exit(main())
