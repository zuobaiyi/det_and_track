#!/bin/bash
# 实时监控 DMSTrack 推理的 CPU/GPU 资源占用

echo "========================================================================"
echo "DMSTrack Real-time Resource Monitoring"
echo "========================================================================"

# 检查依赖
if ! command -v nvidia-smi &> /dev/null; then
    echo "[ERROR] nvidia-smi not found!"
    exit 1
fi

# 创建临时目录
MONITOR_DIR="/tmp/dmstrack_monitor_$$"
mkdir -p "$MONITOR_DIR"

# 输出文件
GPU_LOG="$MONITOR_DIR/gpu_usage.log"
CPU_LOG="$MONITOR_DIR/cpu_usage.log"
SUMMARY="$MONITOR_DIR/summary.txt"

echo "[INFO] Starting resource monitoring..."
echo "[INFO] Logs will be saved to: $MONITOR_DIR"

# 启动 GPU 监控（后台）
(
    while true; do
        nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total \
            --format=csv,noheader,nounits >> "$GPU_LOG"
        sleep 0.5
    done
) &
GPU_MONITOR_PID=$!

# 启动 CPU 监控（后台）
(
    while true; do
        echo "$(date +%s.%N),$(top -bn1 | grep "Cpu(s)" | sed "s/.*, *\([0-9.]*\)%* id.*/\1/" | awk '{print 100 - $1}')" >> "$CPU_LOG"
        sleep 0.5
    done
) &
CPU_MONITOR_PID=$!

echo "[INFO] Monitoring started (PIDs: GPU=$GPU_MONITOR_PID, CPU=$CPU_MONITOR_PID)"
echo ""
echo "========================================================================"
echo "Running DMSTrack inference (seq 0000)..."
echo "========================================================================"

# 运行 DMSTrack 推理
START_TIME=$(date +%s.%N)

python3 main_dkf.py \
  --dataset v2v4real \
  --det_name multi_sensor_differentiable_kalman_filter \
  --feature pos \
  --num_epochs 0 \
  --seq_eval_mode 0000 \
  --run_evaluation_every_epoch \
  --evaluation_split val \
  --load_model_path ./official_models/model_ego_epoch_3.pth 2>&1 | \
  grep -E "Tracking speed:|sAMOTA|AMOTA|evaluation_metrics"

END_TIME=$(date +%s.%N)
RUNTIME=$(echo "$END_TIME - $START_TIME" | bc)

# 停止监控
kill $GPU_MONITOR_PID $CPU_MONITOR_PID 2>/dev/null
sleep 1

echo ""
echo "========================================================================"
echo "Resource Usage Analysis"
echo "========================================================================"

# 分析 GPU 使用率
if [ -f "$GPU_LOG" ] && [ -s "$GPU_LOG" ]; then
    echo ""
    echo "[GPU Statistics]"
    awk -F, '{
        gpu_util += $2; 
        mem_util += $3; 
        mem_used += $4; 
        count++
    } END {
        printf "  Average GPU Utilization:    %.1f%%\n", gpu_util/count;
        printf "  Average Memory Utilization: %.1f%%\n", mem_util/count;
        printf "  Peak Memory Usage:          %.0f MB\n", mem_used/count;
    }' "$GPU_LOG"
    
    # 查找峰值
    MAX_GPU=$(awk -F, '{if($2>max)max=$2}END{print max}' "$GPU_LOG")
    MAX_MEM=$(awk -F, '{if($4>max)max=$4}END{print max}' "$GPU_LOG")
    echo "  Peak GPU Utilization:       $MAX_GPU%"
    echo "  Peak Memory Usage:          $MAX_MEM MB"
fi

# 分析 CPU 使用率
if [ -f "$CPU_LOG" ] && [ -s "$CPU_LOG" ]; then
    echo ""
    echo "[CPU Statistics]"
    awk -F, '{
        cpu_util += $2; 
        if($2 > max) max = $2;
        count++
    } END {
        printf "  Average CPU Utilization:    %.1f%%\n", cpu_util/count;
        printf "  Peak CPU Utilization:       %.1f%%\n", max;
    }' "$CPU_LOG"
fi

echo ""
echo "[Runtime]"
printf "  Total Inference Time:       %.2f seconds\n" $RUNTIME

echo ""
echo "========================================================================"
echo "[INFO] Detailed logs saved to:"
echo "  GPU: $GPU_LOG"
echo "  CPU: $CPU_LOG"
echo "========================================================================"

# 生成汇总报告
{
    echo "DMSTrack Resource Monitoring Summary"
    echo "===================================="
    echo ""
    echo "Configuration:"
    echo "  Feature: pos"
    echo "  Sequence: 0000 (147 frames)"
    echo ""
    echo "GPU Usage:"
    awk -F, 'NR==1{min=max=$2} {if($2<min)min=$2; if($2>max)max=$2; sum+=$2; count++} END {
        printf "  Average: %.1f%%, Peak: %.1f%%, Min: %.1f%%\n", sum/count, max, min
    }' "$GPU_LOG"
    echo ""
    echo "CPU Usage:"
    awk -F, 'NR==1{min=max=$2} {if($2<min)min=$2; if($2>max)max=$2; sum+=$2; count++} END {
        printf "  Average: %.1f%%, Peak: %.1f%%, Min: %.1f%%\n", sum/count, max, min
    }' "$CPU_LOG"
    echo ""
    echo "Memory:"
    awk -F, '{sum+=$4; count++} END {printf "  GPU Avg: %.0f MB\n", sum/count}' "$GPU_LOG"
    echo ""
    printf "Runtime: %.2f seconds\n" $RUNTIME
} > "$SUMMARY"

cat "$SUMMARY"
