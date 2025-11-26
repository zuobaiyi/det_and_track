#!/bin/bash
# V2V4Real 数据集评测脚本（带精度指标）
# 使用 V2V4Real 原始检测数据和 GT 标注

set -e

# 保存项目根目录
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

echo "========================================"
echo "V2V4Real 数据集评测（带精度指标）"
echo "========================================"
echo ""

# 检查必需文件
echo "[步骤 1/3] 检查 V2V4Real 数据文件..."

# 检查检测数据
DETECTION_DIR="AB3DMOT/data/v2v4real/detection/centerpoint_pillar_pos_Car_val/ego"
if [ ! -d "$DETECTION_DIR" ]; then
  echo "❌ 错误: V2V4Real 检测数据不存在"
  echo "   期望路径: $DETECTION_DIR"
  exit 1
fi

# 检查序列数量
NUM_SEQS=$(ls -1 "$DETECTION_DIR"/*.txt 2>/dev/null | wc -l)
if [ "$NUM_SEQS" -lt 9 ]; then
  echo "❌ 错误: V2V4Real 应该有 9 个验证序列，当前只有 $NUM_SEQS 个"
  exit 1
fi
echo "✅ 检测数据: $NUM_SEQS 个序列"

# 检查 GT 标注
GT_DIR="AB3DMOT/scripts/KITTI/v2v4real_val_label"
if [ ! -d "$GT_DIR" ]; then
  echo "❌ 错误: GT 标注目录不存在"
  echo "   期望路径: $GT_DIR"
  exit 1
fi

NUM_GT=$(ls -1 "$GT_DIR"/*.txt 2>/dev/null | wc -l)
if [ "$NUM_GT" -lt 9 ]; then
  echo "❌ 错误: GT 标注应该有 9 个文件，当前只有 $NUM_GT 个"
  exit 1
fi
echo "✅ GT 标注: $NUM_GT 个序列"

# 检查 seqmap 文件
SEQMAP_FILE="AB3DMOT/scripts/KITTI/v2v4real_val_evaluate_tracking.seqmap.val"
if [ ! -f "$SEQMAP_FILE" ]; then
  echo "❌ 错误: seqmap 文件不存在"
  exit 1
fi

# 验证 seqmap 是 V2V4Real 的（应该有9行）
NUM_SEQMAP_LINES=$(wc -l < "$SEQMAP_FILE")
if [ "$NUM_SEQMAP_LINES" -ne 9 ]; then
  echo "⚠️  警告: seqmap 文件不是 V2V4Real 配置（应该有9行，当前有 $NUM_SEQMAP_LINES 行）"
  echo "   可能被 nuScenes 配置覆盖，正在恢复..."
  
  # 检查备份
  if [ -f "$SEQMAP_FILE.v2v4real_orig" ]; then
    cp "$SEQMAP_FILE.v2v4real_orig" "$SEQMAP_FILE"
    echo "✅ 已恢复 V2V4Real seqmap 配置"
  else
    echo "❌ 错误: 找不到 V2V4Real seqmap 备份"
    exit 1
  fi
else
  echo "✅ seqmap 配置正确（V2V4Real）"
fi

echo ""
echo "[步骤 2/3] 检查特征文件..."

FEATURE_DIR="V2V4Real/official_models/centerpoint_pillar_pos/npy"
if [ ! -d "$FEATURE_DIR" ]; then
  echo "❌ 错误: 特征文件目录不存在"
  exit 1
fi

# 检查是否有特征文件（V2V4Real 应该有大量 .npy 文件）
NUM_FEATURES=$(find "$FEATURE_DIR" -name "*.npy" -type f 2>/dev/null | wc -l)
if [ "$NUM_FEATURES" -lt 100 ]; then
  echo "⚠️  警告: 特征文件数量较少 ($NUM_FEATURES 个)"
else
  echo "✅ 特征文件: $NUM_FEATURES 个"
fi

echo ""
echo "[步骤 3/3] 运行 DMSTrack 评测..."
echo ""

# 激活环境并运行评测
cd DMSTrack

# 单序列快速验证
echo "运行单序列验证 (序列 0000)..."
echo "命令: python main_dkf.py --dataset v2v4real --det_name centerpoint_pillar_pos --feature pos --num_epochs 0 --seq_eval_mode 0000 --run_evaluation_every_epoch --evaluation_split val --load_model_path ./official_models/model_ego_epoch_3.pth"
echo ""

python main_dkf.py \
  --dataset v2v4real \
  --det_name centerpoint_pillar_pos \
  --feature pos \
  --num_epochs 0 \
  --seq_eval_mode 0000 \
  --run_evaluation_every_epoch \
  --evaluation_split val \
  --load_model_path ./official_models/model_ego_epoch_3.pth 2>&1 | tee /tmp/v2v4real_eval.log

# 检查是否成功获取精度指标
if grep -q "sAMOTA" /tmp/v2v4real_eval.log && grep -q "AMOTA" /tmp/v2v4real_eval.log; then
  echo ""
  echo "========================================"
  echo "✅ 评测成功！精度指标："
  echo "========================================"
  grep -A 3 "sAMOTA\|AMOTA\|AMOTP" /tmp/v2v4real_eval.log | tail -10
  echo ""
  echo "完整日志: /tmp/v2v4real_eval.log"
else
  echo ""
  echo "⚠️  警告: 未检测到精度指标，可能评测失败"
  echo "完整日志: /tmp/v2v4real_eval.log"
fi

echo ""
echo "如需完整评测所有序列，运行："
echo "python main_dkf.py --dataset v2v4real --det_name centerpoint_pillar_pos --feature pos --num_epochs 0 --seq_eval_mode all --run_evaluation_every_epoch --evaluation_split val --load_model_path ./official_models/model_ego_epoch_3.pth"
