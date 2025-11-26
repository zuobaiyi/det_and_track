#!/bin/bash
# 详细的性能评测脚本 - 监控 CPU 单核和多核利用率

set -e

echo "========================================"
echo "DMSTrack 详细性能评测"
echo "========================================"
echo ""

# 获取 CPU 核心数
NUM_CORES=$(nproc)
echo "CPU 核心数: $NUM_CORES"
echo ""

# 创建日志目录
LOG_DIR="/tmp/dmstrack_benchmark_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
echo "日志目录: $LOG_DIR"
echo ""

# 启动资源监控（后台）
echo "[1/4] 启动资源监控..."
{
    while true; do
        timestamp=$(date +%H:%M:%S)
        
        # GPU 信息
        gpu_util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null || echo "N/A")
        gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo "N/A")
        
        # CPU 总体利用率
        cpu_total=$(top -bn1 | grep "Cpu(s)" | awk '{print $2}' | cut -d'%' -f1)
        
        # 每个核心的利用率
        cpu_per_core=$(mpstat -P ALL 1 1 | awk '/Average:/ && $2 ~ /[0-9]/ {print $2":"$3}' | tr '\n' ' ')
        
        # 内存使用
        mem_used=$(free -m | awk '/Mem:/ {print $3}')
        mem_total=$(free -m | awk '/Mem:/ {print $2}')
        
        echo "$timestamp,GPU:$gpu_util%,GPU_MEM:${gpu_mem}MB,CPU_TOTAL:${cpu_total}%,CPU_CORES:$cpu_per_core,MEM:${mem_used}/${mem_total}MB" >> "$LOG_DIR/resources.log"
        
        sleep 1
    done
} &
MONITOR_PID=$!

sleep 2
echo "✅ 监控进程启动 (PID: $MONITOR_PID)"
echo ""

# 运行评测
echo "[2/4] 运行 DMSTrack 评测（所有9个序列）..."
echo ""

cd /home/zhihua/下载/codes/DMSTrack_master/DMSTrack

START_TIME=$(date +%s)

conda run -n dmstrack python main_dkf.py \
  --dataset v2v4real \
  --det_name multi_sensor_differentiable_kalman_filter \
  --feature fusion \
  --num_epochs 0 \
  --seq_eval_mode all \
  --run_evaluation_every_epoch \
  --evaluation_split val \
  --load_model_path ./official_models/model_ego_epoch_3.pth \
  2>&1 | tee "$LOG_DIR/inference.log"

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo ""
echo "[3/4] 停止监控..."
kill $MONITOR_PID 2>/dev/null || true
sleep 1
echo "✅ 监控已停止"
echo ""

# 分析结果
echo "[4/4] 生成性能报告..."
echo ""

# 提取关键指标
TRACKING_SPEED=$(grep "Tracking speed:" "$LOG_DIR/inference.log" | tail -1 | awk '{print $3}')
TOTAL_FRAMES=$(grep "total frames:" "$LOG_DIR/inference.log" | tail -1 | awk '{print $6}' | tr -d ',')

# 计算资源使用统计
GPU_AVG=$(awk -F'GPU:|%' '{sum+=$2; count++} END {if(count>0) print sum/count; else print "N/A"}' "$LOG_DIR/resources.log")
GPU_MAX=$(awk -F'GPU:|%' '{max=0} {if($2>max) max=$2} END {print max}' "$LOG_DIR/resources.log")

CPU_AVG=$(awk -F'CPU_TOTAL:|%' '{sum+=$2; count++} END {if(count>0) print sum/count; else print "N/A"}' "$LOG_DIR/resources.log")
CPU_MAX=$(awk -F'CPU_TOTAL:|%' '{max=0} {if($2>max) max=$2} END {print max}' "$LOG_DIR/resources.log")

# 分析单核最高利用率
echo "正在分析每个 CPU 核心的利用率..."
python3 << 'EOF' > "$LOG_DIR/cpu_analysis.txt"
import re

log_file = "$LOG_DIR/resources.log"
try:
    with open(log_file.replace('$LOG_DIR', '$LOG_DIR')) as f:
        lines = f.readlines()
    
    # 存储每个核心的最大利用率
    core_max = {}
    
    for line in lines:
        if 'CPU_CORES:' in line:
            cores_part = line.split('CPU_CORES:')[1].split(',')[0]
            # 解析格式: 0:5.2 1:3.1 2:8.9 ...
            for core_info in cores_part.strip().split():
                if ':' in core_info:
                    core_id, util = core_info.split(':')
                    try:
                        util_val = float(util)
                        if core_id not in core_max:
                            core_max[core_id] = util_val
                        else:
                            core_max[core_id] = max(core_max[core_id], util_val)
                    except:
                        pass
    
    # 输出结果
    if core_max:
        print(f"发现 {len(core_max)} 个 CPU 核心")
        print("\n各核心最大利用率:")
        sorted_cores = sorted(core_max.items(), key=lambda x: float(x[1]), reverse=True)
        for core_id, util in sorted_cores[:5]:  # 显示前5个最忙的核心
            print(f"  核心 {core_id}: {util:.1f}%")
        
        max_core = sorted_cores[0]
        print(f"\n最繁忙核心: 核心 {max_core[0]} ({max_core[1]:.1f}%)")
        
        # 计算有效利用率（>10%的核心）
        active_cores = [v for v in core_max.values() if v > 10]
        if active_cores:
            print(f"活跃核心数 (>10%): {len(active_cores)}")
            print(f"活跃核心平均利用率: {sum(active_cores)/len(active_cores):.1f}%")
except Exception as e:
    print(f"分析出错: {e}")
EOF

# 显示报告
echo ""
echo "========================================"
echo "性能评测报告"
echo "========================================"
echo ""
echo "【推理性能】"
echo "  推理速度: $TRACKING_SPEED FPS"
echo "  总帧数: $TOTAL_FRAMES"
echo "  总耗时: ${DURATION} 秒"
echo ""
echo "【GPU 资源】"
echo "  平均利用率: ${GPU_AVG}%"
echo "  峰值利用率: ${GPU_MAX}%"
echo ""
echo "【CPU 资源】"
echo "  总体平均利用率: ${CPU_AVG}% (所有核心)"
echo "  总体峰值利用率: ${CPU_MAX}%"
echo ""
cat "$LOG_DIR/cpu_analysis.txt" 2>/dev/null || echo "  CPU 核心分析失败"
echo ""
echo "【精度指标】"
grep -A 3 "sAMOTA\|AMOTA\|AMOTP" "$LOG_DIR/inference.log" | tail -10 || echo "  待提取..."
echo ""
echo "========================================"
echo "详细日志已保存到: $LOG_DIR"
echo "  - resources.log: 资源监控数据"
echo "  - inference.log: 推理完整日志"
echo "  - cpu_analysis.txt: CPU 核心分析"
echo "========================================"
