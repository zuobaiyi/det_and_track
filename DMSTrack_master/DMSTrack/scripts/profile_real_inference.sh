#!/bin/bash
# DMSTrack 真实推理性能分析脚本
# 使用真实数据运行一次完整的推理并分析各阶段耗时

echo "========================================================================"
echo "DMSTrack Real Inference Profiling (pos feature)"
echo "========================================================================"

cd /home/zhihua/下载/codes/DMSTrack_master/DMSTrack

# 安装 profiling 工具
pip install line_profiler memory_profiler psutil > /dev/null 2>&1

echo ""
echo "[INFO] Running inference with Python profiler..."
echo "Sequence: 0000 (first 50 frames)"
echo "Feature: pos"
echo "========================================================================"

# 使用 Python cProfile 进行性能分析
python3 -m cProfile -o inference_profile.stats main_dkf.py \
  --dataset v2v4real \
  --det_name multi_sensor_differentiable_kalman_filter \
  --feature pos \
  --num_epochs 0 \
  --seq_eval_mode 0000 \
  --evaluation_split val \
  --load_model_path ./official_models/model_ego_epoch_3.pth \
  2>&1 | grep -E "Frame|Processing|AMOTA|sAMOTA"

echo ""
echo "========================================================================"
echo "[INFO] Analyzing profiling results..."
echo "========================================================================"

# 分析 profiling 结果
python3 - <<'EOF'
import pstats
from pstats import SortKey

# 加载性能分析数据
stats = pstats.Stats('inference_profile.stats')

print("\n" + "=" * 70)
print("Top 20 Functions by Total Time")
print("=" * 70)
stats.strip_dirs().sort_stats(SortKey.TIME).print_stats(20)

print("\n" + "=" * 70)
print("Top 20 Functions by Cumulative Time")
print("=" * 70)
stats.strip_dirs().sort_stats(SortKey.CUMULATIVE).print_stats(20)

print("\n" + "=" * 70)
print("Key Function Call Analysis")
print("=" * 70)

# 查找关键函数
key_functions = [
    'forward',  # 神经网络前向传播
    'hungarian',  # 匈牙利匹配
    'kalman',  # 卡尔曼滤波
    'update',  # 状态更新
    'associate',  # 数据关联
]

for func_name in key_functions:
    print(f"\n[{func_name}] related functions:")
    stats.print_stats(func_name)

EOF

echo ""
echo "========================================================================"
echo "[INFO] GPU Memory Usage (CUDA profiling)"
echo "========================================================================"

# 使用 torch.cuda.memory_summary() 检查显存占用
python3 - <<'EOF'
import torch
if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"Total Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"Allocated Memory: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    print(f"Cached Memory: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")
else:
    print("CUDA not available")
EOF

echo ""
echo "========================================================================"
echo "[INFO] Profiling complete!"
echo "Detailed results saved to: inference_profile.stats"
echo "Use: python3 -m pstats inference_profile.stats"
echo "========================================================================"
