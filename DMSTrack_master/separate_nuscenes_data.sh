#!/bin/bash
# 将 nuScenes 数据从 V2V4Real 检测目录分离出来
# 避免数据冲突，支持两个数据集独立评测

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

echo "========================================"
echo "分离 nuScenes 和 V2V4Real 数据"
echo "========================================"
echo ""

# 当前 nuScenes 数据位置（覆盖了 V2V4Real 数据）
CURRENT_NUSCENES_DET="AB3DMOT/data/v2v4real/detection/centerpoint_pillar_pos_Car_val"
CURRENT_NUSCENES_FEAT="V2V4Real/official_models/centerpoint_pillar_pos/npy"

# 新的独立 nuScenes 目录
NEW_NUSCENES_DET="AB3DMOT/data/nuscenes/detection/centerpoint_pillar_pos_Car_val"
NEW_NUSCENES_FEAT="V2V4Real/official_models/centerpoint_pillar_nuscenes_pos/npy"

echo "[步骤 1/3] 备份当前 nuScenes 数据..."
mkdir -p "$NEW_NUSCENES_DET"
mkdir -p "$NEW_NUSCENES_FEAT"

# 移动检测文件（只有4个序列，是 nuScenes 的）
if [ -d "$CURRENT_NUSCENES_DET/ego" ]; then
  cp -r "$CURRENT_NUSCENES_DET/ego" "$NEW_NUSCENES_DET/"
  echo "✅ 检测文件已复制到: $NEW_NUSCENES_DET/ego"
fi

# 移动特征文件
if [ -d "$CURRENT_NUSCENES_FEAT" ]; then
  # 检查是否有 nuScenes 特征文件（0-159.npy）
  if [ -f "$CURRENT_NUSCENES_FEAT/early_feature/0000.npy" ]; then
    cp -r "$CURRENT_NUSCENES_FEAT"/* "$NEW_NUSCENES_FEAT/"
    echo "✅ 特征文件已复制到: $NEW_NUSCENES_FEAT"
  else
    echo "⚠️  未找到 nuScenes 特征文件，可能已被清理"
  fi
fi

echo ""
echo "[步骤 2/3] V2V4Real 原始数据状态..."
echo ""
echo "⚠️  centerpoint_pillar_pos 检测数据已被 nuScenes 覆盖（只有4个序列）"
echo "✅  可以使用其他检测器的数据："
echo "    - multi_sensor_differentiable_kalman_filter_Car_val (9个序列)"
echo "    - cobevt_Car_val (9个序列)"
echo "    - late_fusion_Car_val (9个序列)"
echo ""

echo "[步骤 3/3] 后续操作建议..."
echo ""
echo "方案1：使用其他检测器评测 V2V4Real（推荐）"
echo "----------------------------------------"
echo "cd DMSTrack"
echo "python main_dkf.py \\"
echo "  --dataset v2v4real \\"
echo "  --det_name multi_sensor_differentiable_kalman_filter \\"
echo "  --feature fusion \\"
echo "  --num_epochs 0 \\"
echo "  --seq_eval_mode all \\"
echo "  --run_evaluation_every_epoch \\"
echo "  --evaluation_split val \\"
echo "  --load_model_path ./official_models/model_ego_epoch_3.pth"
echo ""
echo "方案2：推理 nuScenes 数据（无精度）"
echo "----------------------------------------"
echo "数据位置: $NEW_NUSCENES_DET"
echo "需要修改 main_dkf.py 中的检测路径配置"
echo ""
echo "方案3：从其他来源恢复 centerpoint_pillar_pos 原始数据"
echo "----------------------------------------"
echo "如果您有原始的 V2V4Real centerpoint_pillar_pos 数据备份"
echo ""
echo "========================================"
echo "✅ 数据分离完成！"
echo "========================================"
