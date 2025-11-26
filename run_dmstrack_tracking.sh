#!/bin/bash
# 运行 DMSTrack 跟踪脚本

cd /home/zhihua/Downloads/codes/mmdetection3d-dev-1.x/DMSTrack_master/DMSTrack

# 检查是否在正确的目录
if [ ! -f "main_dkf.py" ]; then
    echo "❌ 错误: 找不到 main_dkf.py"
    exit 1
fi

# 运行跟踪
echo "=========================================="
echo "开始运行 DMSTrack 跟踪"
echo "=========================================="
echo "数据集: nuScenes"
echo "分割: val"
echo "检测器: centerpoint"
echo "序列: 0000"
echo "=========================================="

python main_dkf.py \
    --dataset nuScenes \
    --split val \
    --det_name centerpoint_pillar \
    --load_model_path official_models/model_ego_epoch_3.pth \
    --feature fusion \
    --save_dir_prefix centerpoint_dmstrack \
    --num_epochs 0 \
    --seq_eval_mode 0000 \
    --training_split train \
    --evaluation_split val \
    --use_static_default_R \
    --regression_loss_weight 0 \
    --association_loss_weight 0 \
    --det_neg_log_likelihood_loss_weight 0 \
    --pcd_dir ../../nusences_mini/samples/LIDAR_TOP_scene0103 \
    --save_vis

echo ""
echo "=========================================="
echo "跟踪完成！"
echo "=========================================="

