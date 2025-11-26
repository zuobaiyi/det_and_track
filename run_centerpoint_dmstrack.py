#!/usr/bin/env python3
"""
使用 CenterPoint 检测结果 + DMSTrack 深度模型进行 3D 多目标跟踪

这个脚本会：
1. 将 CenterPoint 检测结果转换为 DMSTrack 需要的格式
2. 使用 DMSTrack 的深度模型（ObservationCovarianceNet）进行跟踪
3. 支持 nuScenes 数据集
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

def convert_detections(input_dir, output_root, dataset='nuScenes', split='val', det_name='centerpoint', score_thr=0.0):
    """转换 CenterPoint 检测结果为 DMSTrack 格式"""
    print("="*60)
    print("步骤 1: 转换 CenterPoint 检测结果为 DMSTrack 格式")
    print("="*60)
    
    # 自动检测输入文件格式（JSON 或 TXT）
    input_path = Path(input_dir)
    json_files = list(input_path.glob("*.json"))
    txt_files = list(input_path.glob("*.txt"))
    
    if json_files and not txt_files:
        # 使用 JSON 转换脚本
        convert_script = os.path.join(os.path.dirname(__file__), 'convert_centerpoint_json_to_dmstrack.py')
        print(f"检测到 JSON 格式文件，使用 JSON 转换脚本")
    elif txt_files and not json_files:
        # 使用 TXT 转换脚本
        convert_script = os.path.join(os.path.dirname(__file__), 'convert_centerpoint_to_dmstrack.py')
        print(f"检测到 TXT 格式文件，使用 TXT 转换脚本")
    elif json_files and txt_files:
        # 两种格式都存在，优先使用 JSON
        convert_script = os.path.join(os.path.dirname(__file__), 'convert_centerpoint_json_to_dmstrack.py')
        print(f"检测到 JSON 和 TXT 格式文件，优先使用 JSON 转换脚本")
    else:
        print(f"❌ 在 {input_dir} 中未找到 .json 或 .txt 文件")
        return False
    
    cmd = [
        sys.executable, convert_script,
        '--input-dir', input_dir,
        '--output-root', output_root,
        '--dataset', dataset,
        '--split', split,
        '--det-name', det_name,
        '--score-thr', str(score_thr)
    ]
    
    print(f"执行命令: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"❌ 转换失败:")
        print(result.stderr)
        return False
    
    print(result.stdout)
    print("✅ 检测结果转换完成")
    return True


def run_dmstrack_tracking(
    dataset='nuScenes',
    split='val',
    det_name='centerpoint',
    load_model_path='DMSTrack/official_models/model_ego_epoch_3.pth',
    feature='fusion',
    num_epochs=0,
    seq_eval_mode='all',
    save_dir_prefix='centerpoint_dmstrack',
    use_static_default_R=False,
    num_frames_backprop=-1,
    num_frames_per_sub_seq=-1
):
    """运行 DMSTrack 深度模型跟踪"""
    print("\n" + "="*60)
    print("步骤 2: 运行 DMSTrack 深度模型跟踪")
    print("="*60)
    
    # 获取项目根目录和DMSTrack目录
    project_root = os.path.dirname(os.path.abspath(__file__))
    dmstrack_dir = os.path.join(project_root, 'DMSTrack_master/DMSTrack')
    main_script = 'main_dkf_centerpoint.py'  # 使用专门为 CenterPoint 准备的版本
    
    # 检查主程序是否存在
    main_script_full = os.path.join(dmstrack_dir, main_script)
    if not os.path.exists(main_script_full):
        print(f"❌ DMSTrack 主程序不存在: {main_script_full}")
        return False
    
    # 处理模型路径：如果是相对路径，转换为绝对路径
    if not os.path.isabs(load_model_path):
        load_model_path = os.path.join(project_root, load_model_path)
    
    if not os.path.exists(load_model_path):
        print(f"❌ 模型权重文件不存在: {load_model_path}")
        print("请确保模型文件存在，或使用 --use-static-R 参数使用静态协方差矩阵")
        if not use_static_default_R:
            return False
    
    cmd = [
        sys.executable, main_script,  # 使用相对路径，因为会切换到dmstrack_dir
        '--dataset', dataset,
        '--split', split,
        '--det_name', det_name,
        '--load_model_path', load_model_path,  # 使用绝对路径
        '--feature', feature,
        '--num_epochs', str(num_epochs),
        '--seq_eval_mode', seq_eval_mode,
        '--save_dir_prefix', save_dir_prefix,
        '--num_frames_backprop', str(num_frames_backprop),
        '--num_frames_per_sub_seq', str(num_frames_per_sub_seq),
        '--training_split', 'train',
        '--evaluation_split', split,
        '--regression_loss_weight', '0.75',
        '--association_loss_weight', '0.25',
        '--det_neg_log_likelihood_loss_weight', '0.2',
    ]
    
    if use_static_default_R:
        cmd.append('--use_static_default_R')
    
    print(f"执行命令: {' '.join(cmd)}")
    print(f"工作目录: {dmstrack_dir}")
    print(f"模型路径: {load_model_path}")
    
    # 切换到 DMSTrack 目录执行
    # 注意：load_model_path 需要使用绝对路径，因为工作目录已切换
    result = subprocess.run(cmd, cwd=dmstrack_dir, capture_output=False, text=True)
    
    if result.returncode != 0:
        print(f"❌ 跟踪失败，返回码: {result.returncode}")
        return False
    
    print("✅ DMSTrack 跟踪完成")
    return True


def main():
    parser = argparse.ArgumentParser(
        description='使用 CenterPoint 检测结果 + DMSTrack 深度模型进行 3D 多目标跟踪',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 基本用法（使用预训练模型）
  python run_centerpoint_dmstrack.py \\
    --input-dir detections_for_dmstrack \\
    --model-path DMSTrack/official_models/model_ego_epoch_3.pth

  # 使用静态协方差矩阵（不需要模型权重）
  python run_centerpoint_dmstrack.py \\
    --input-dir detections_for_dmstrack \\
    --use-static-R

  # 指定数据集和分割
  python run_centerpoint_dmstrack.py \\
    --input-dir detections_for_dmstrack \\
    --dataset nuScenes \\
    --split val \\
    --det-name centerpoint
        """
    )
    
    # 数据转换参数
    parser.add_argument('--input-dir', 
                        default='detections_for_dmstrack',
                        help='CenterPoint 检测结果目录（包含 .txt 文件）')
    parser.add_argument('--output-root', 
                        default='DMSTrack/data',
                        help='DMSTrack 数据根目录')
    parser.add_argument('--dataset', 
                        default='nuScenes',
                        help='数据集名称 (nuScenes)')
    parser.add_argument('--split', 
                        default='val',
                        help='数据划分 (train/val/test)')
    parser.add_argument('--det-name', 
                        default='centerpoint-pillar',
                        help='检测器名称（用于目录名）')
    parser.add_argument('--score-thr', 
                        type=float, default=0.0,
                        help='检测分数阈值（低于此分数的检测将被过滤）')
    
    # DMSTrack 跟踪参数
    parser.add_argument('--model-path',
                        default='DMSTrack_master/DMSTrack/official_models/model_ego_epoch_3.pth',
                        help='DMSTrack 模型权重路径')
    parser.add_argument('--feature',
                        default='fusion',
                        choices=['fusion', 'bev', 'pos'],
                        help='模型特征类型: fusion (BEV+位置), bev (仅BEV), pos (仅位置)')
    parser.add_argument('--num-epochs',
                        type=int, default=0,
                        help='训练轮数（0 表示仅推理）')
    parser.add_argument('--seq-eval-mode',
                        default='all',
                        help='序列评估模式: all 或单个序列如 0000')
    parser.add_argument('--save-dir-prefix',
                        default='centerpoint_dmstrack',
                        help='结果保存目录前缀')
    parser.add_argument('--use-static-R',
                        action='store_true',
                        help='使用静态默认观测协方差矩阵（不需要模型权重）')
    parser.add_argument('--num-frames-backprop',
                        type=int, default=-1,
                        help='反向传播的帧数（-1 表示整个序列）')
    parser.add_argument('--num-frames-per-sub-seq',
                        type=int, default=-1,
                        help='每个子序列的帧数（-1 表示每个序列是一个子序列）')
    
    # 控制选项
    parser.add_argument('--skip-convert',
                        action='store_true',
                        help='跳过检测结果转换步骤（如果已经转换过）')
    parser.add_argument('--skip-tracking',
                        action='store_true',
                        help='仅转换检测结果，不运行跟踪')
    
    args = parser.parse_args()
    
    print("="*60)
    print("CenterPoint + DMSTrack 深度模型跟踪")
    print("="*60)
    print(f"输入目录: {args.input_dir}")
    print(f"数据集: {args.dataset}")
    print(f"分割: {args.split}")
    print(f"检测器名称: {args.det_name}")
    print(f"模型路径: {args.model_path}")
    print(f"特征类型: {args.feature}")
    print("="*60)
    
    # 检查输入目录
    if not args.skip_convert and not os.path.exists(args.input_dir):
        print(f"❌ 检测结果目录不存在: {args.input_dir}")
        print("请先运行 CenterPoint 检测或指定正确的目录")
        return
    
    # 步骤 1: 转换检测结果
    if not args.skip_convert:
        success = convert_detections(
            input_dir=args.input_dir,
            output_root=args.output_root,
            dataset=args.dataset,
            split=args.split,
            det_name=args.det_name,
            score_thr=args.score_thr
        )
        if not success:
            print("❌ 检测结果转换失败，退出")
            return
    else:
        print("⏭️  跳过检测结果转换步骤")
    
    # 步骤 2: 运行跟踪
    if not args.skip_tracking:
        # 检查是否需要特征文件
        if not args.use_static_R and not os.path.exists(args.model_path):
            print("\n⚠️  警告: 模型权重文件不存在，且未使用 --use-static-R")
            print("DMSTrack 深度模型需要以下之一：")
            print("  1. 模型权重文件（--model-path）")
            print("  2. 检测特征文件（从检测器中间层提取）")
            print("  3. 使用静态协方差矩阵（--use-static-R）")
            print("\n建议：使用 --use-static-R 参数以使用静态协方差矩阵（不需要模型权重）")
            response = input("是否继续使用静态协方差矩阵？(y/n): ")
            if response.lower() == 'y':
                args.use_static_R = True
            else:
                print("退出")
                return
        
        success = run_dmstrack_tracking(
            dataset=args.dataset,
            split=args.split,
            det_name=args.det_name,
            load_model_path=args.model_path,
            feature=args.feature,
            num_epochs=args.num_epochs,
            seq_eval_mode=args.seq_eval_mode,
            save_dir_prefix=args.save_dir_prefix,
            use_static_default_R=args.use_static_R,
            num_frames_backprop=args.num_frames_backprop,
            num_frames_per_sub_seq=args.num_frames_per_sub_seq
        )
        if not success:
            print("❌ 跟踪失败")
            return
        
        print("\n" + "="*60)
        print("✅ 处理完成！")
        print("="*60)
        print(f"跟踪结果保存在: DMSTrack/results/{args.dataset}/{args.save_dir_prefix}/")
        print("\n注意：")
        if args.use_static_R:
            print("✓ 使用了静态协方差矩阵（不需要模型权重）")
        else:
            print("✓ 使用了深度模型进行跟踪")
            print("  如果性能不理想，可能需要检测特征文件（从检测器中间层提取）")
    else:
        print("⏭️  跳过跟踪步骤")


if __name__ == '__main__':
    main()

