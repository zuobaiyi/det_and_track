#!/bin/bash
# DMSTrack nuScenes 测试 - 演示流程（使用模拟数据）

set -e

echo "========================================================================"
echo "DMSTrack nuScenes 测试演示"
echo "========================================================================"
echo ""
echo "这个脚本演示完整的测试流程，使用模拟的 nuScenes 检测数据"
echo ""

# ======================== 配置 ========================
DEMO_DIR="/tmp/dmstrack_nuscenes_demo"
NUSCENES_DET_DIR="$DEMO_DIR/nuscenes_detections"
SCENE_MAP_FILE="$DEMO_DIR/scene_map_demo.json"
OUTPUT_DET_ROOT="$DEMO_DIR/v2v4real/detection"
OUTPUT_FEAT_ROOT="$DEMO_DIR/v2v4real/features"

echo "📂 演示目录: $DEMO_DIR"
echo ""

# ======================== 步骤 1: 创建模拟数据 ========================
echo "[步骤 1] 创建模拟 nuScenes 检测数据..."
echo "------------------------------------------------------------------------"

mkdir -p "$NUSCENES_DET_DIR"

# 创建 2 个模拟场景的检测文件
python3 - <<'EOF'
import csv
import numpy as np
from pathlib import Path

det_dir = Path("/tmp/dmstrack_nuscenes_demo/nuscenes_detections")

# 场景 1: scene-0003 (30 帧)
print("生成 scene-0003.txt (30 帧)...")
with open(det_dir / "scene-0003.txt", "w", newline="") as f:
    writer = csv.writer(f)
    for frame in range(30):
        # 模拟 3-5 个检测
        num_dets = np.random.randint(3, 6)
        for _ in range(num_dets):
            x = np.random.uniform(-20, 20)
            y = np.random.uniform(-10, 30)
            z = 0.0
            h = np.random.uniform(1.4, 1.7)
            w = np.random.uniform(1.7, 2.0)
            l = np.random.uniform(4.0, 5.0)
            yaw = np.random.uniform(-np.pi, np.pi)
            score = np.random.uniform(0.7, 0.99)
            
            row = [
                frame, -1,  # frame, type
                0, 0, 0, 0,  # 2D bbox (不使用)
                score,  # score
                h, w, l,  # 尺寸
                x, y, z,  # 位置
                yaw, 0  # yaw, alpha
            ]
            writer.writerow(row)

# 场景 2: scene-0109 (25 帧)
print("生成 scene-0109.txt (25 帧)...")
with open(det_dir / "scene-0109.txt", "w", newline="") as f:
    writer = csv.writer(f)
    for frame in range(25):
        num_dets = np.random.randint(2, 5)
        for _ in range(num_dets):
            x = np.random.uniform(-15, 25)
            y = np.random.uniform(-5, 20)
            z = 0.0
            h = np.random.uniform(1.4, 1.7)
            w = np.random.uniform(1.7, 2.0)
            l = np.random.uniform(4.0, 5.0)
            yaw = np.random.uniform(-np.pi, np.pi)
            score = np.random.uniform(0.7, 0.99)
            
            row = [
                frame, -1,
                0, 0, 0, 0,
                score,
                h, w, l,
                x, y, z,
                yaw, 0
            ]
            writer.writerow(row)

print("✅ 模拟数据生成完成")
EOF

# 创建场景映射文件
echo "创建场景映射文件..."
cat > "$SCENE_MAP_FILE" << 'EOF'
{
  "scene-0003": "0000",
  "scene-0109": "0001"
}
EOF

echo "✅ 模拟数据创建完成"
echo ""

# ======================== 步骤 2: 数据转换 ========================
echo "[步骤 2] 转换为 V2V4Real 格式..."
echo "------------------------------------------------------------------------"

cd DMSTrack

python3 scripts/centerpoint_pillar_to_v2v4real.py \
    --src-det "$NUSCENES_DET_DIR" \
    --scene-map "$SCENE_MAP_FILE" \
    --dst-det-root "$OUTPUT_DET_ROOT" \
    --dst-feat-root "$OUTPUT_FEAT_ROOT" \
    --det-name centerpoint_pillar_demo \
    --split demo

echo ""
echo "✅ 数据转换完成"

# ======================== 步骤 3: 生成配置 ========================
echo ""
echo "[步骤 3] 生成 DMSTrack 配置..."
echo "------------------------------------------------------------------------"

python3 scripts/generate_len_record.py \
    --detection-dir "$OUTPUT_DET_ROOT/centerpoint_pillar_demo_Car_demo/ego"

echo ""
echo "✅ 配置生成完成"

cd ..

# ======================== 步骤 4: 说明下一步 ========================
echo ""
echo "========================================================================"
echo "演示完成！下一步操作："
echo "========================================================================"
echo ""
echo "1. 查看转换后的检测文件:"
echo "   ls -l $OUTPUT_DET_ROOT/centerpoint_pillar_demo_Car_demo/ego/"
echo ""
echo "2. 查看生成的特征文件:"
echo "   ls -l $OUTPUT_FEAT_ROOT/ego/ | head -20"
echo ""
echo "3. 修改 DMSTrack/main_dkf.py，添加测试配置:"
echo "   - 复制上面输出的 nuscenes_seq_eval 和 nuscenes_len_record"
echo "   - 在 get_config() 函数中添加 centerpoint_pillar_demo 分支"
echo ""
echo "4. 运行 DMSTrack 测试:"
echo "   cd DMSTrack"
echo "   python3 main_dkf.py \\"
echo "     --dataset v2v4real \\"
echo "     --det_name centerpoint_pillar_demo \\"
echo "     --feature pos \\"
echo "     --num_epochs 0 \\"
echo "     --seq_eval_mode all \\"
echo "     --evaluation_split demo \\"
echo "     --load_model_path ./official_models/model_ego_epoch_3.pth"
echo ""
echo "注意: 这只是演示流程，使用的是随机生成的检测数据"
echo "实际测试需要真实的 CenterPoint-Pillar 检测结果"
echo ""
echo "========================================================================"
echo ""
echo "📁 演示数据位置: $DEMO_DIR"
echo "📄 详细说明: ../nuScenes测试指南.md"
echo ""
