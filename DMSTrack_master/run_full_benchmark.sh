#!/bin/bash
# 简化的详细性能评测脚本

set -e

echo "========================================"
echo "DMSTrack 详细性能评测"
echo "========================================"
echo ""

# 获取 CPU 核心数
NUM_CORES=$(nproc)
echo "✅ CPU 核心数: $NUM_CORES"
echo ""

# 创建日志目录
LOG_DIR="/tmp/dmstrack_benchmark_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
echo "✅ 日志目录: $LOG_DIR"
echo ""

# 启动资源监控（使用 top 监控单核）
echo "[1/4] 启动资源监控..."
{
    while true; do
        timestamp=$(date +%H:%M:%S.%3N)
        
        # GPU 信息
        gpu_util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null || echo "0")
        gpu_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo "0")
        
        # CPU 总体利用率
        cpu_total=$(top -bn1 | grep "Cpu(s)" | awk '{print 100-$8}')
        
        # 监控 Python 进程的 CPU 占用（单核实际值）
        python_cpu=$(ps aux | grep "main_dkf.py" | grep -v grep | awk '{sum+=$3} END {print sum}')
        [ -z "$python_cpu" ] && python_cpu="0"
        
        # 内存使用
        mem_used=$(free -m | awk '/Mem:/ {print $3}')
        mem_total=$(free -m | awk '/Mem:/ {print $2}')
        
        echo "$timestamp|GPU:$gpu_util|GPU_MEM:$gpu_mem|CPU_TOTAL:$cpu_total|PYTHON_CPU:$python_cpu|MEM:$mem_used/$mem_total" >> "$LOG_DIR/resources.log"
        
        sleep 0.5
    done
} &
MONITOR_PID=$!

sleep 2
echo "✅ 监控进程启动 (PID: $MONITOR_PID)"
echo ""

# 运行评测
echo "[2/4] 运行 DMSTrack 评测（所有9个序列）..."
echo "      这将需要几分钟时间，请耐心等待..."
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
  > "$LOG_DIR/inference.log" 2>&1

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
GPU_AVG=$(awk -F'GPU:|\\|' '{sum+=$2; count++} END {if(count>10) printf "%.1f", sum/count; else print "N/A"}' "$LOG_DIR/resources.log")
GPU_MAX=$(awk -F'GPU:|\\|' '{if($2>max) max=$2} END {printf "%.1f", max}' "$LOG_DIR/resources.log")
GPU_MEM_AVG=$(awk -F'GPU_MEM:|\\|' '{sum+=$2; count++} END {if(count>10) printf "%.0f", sum/count; else print "N/A"}' "$LOG_DIR/resources.log")
GPU_MEM_MAX=$(awk -F'GPU_MEM:|\\|' '{if($2>max) max=$2} END {printf "%.0f", max}' "$LOG_DIR/resources.log")

CPU_TOTAL_AVG=$(awk -F'CPU_TOTAL:|\\|' '{sum+=$2; count++} END {if(count>10) printf "%.1f", sum/count; else print "N/A"}' "$LOG_DIR/resources.log")
CPU_TOTAL_MAX=$(awk -F'CPU_TOTAL:|\\|' '{if($2>max) max=$2} END {printf "%.1f", max}' "$LOG_DIR/resources.log")

PYTHON_CPU_AVG=$(awk -F'PYTHON_CPU:|\\|' '{sum+=$2; count++} END {if(count>10) printf "%.1f", sum/count; else print "N/A"}' "$LOG_DIR/resources.log")
PYTHON_CPU_MAX=$(awk -F'PYTHON_CPU:|\\|' '{if($2>max) max=$2} END {printf "%.1f", max}' "$LOG_DIR/resources.log")

# 显示报告
echo ""
echo "========================================"
echo "性能评测报告"
echo "========================================"
echo ""
echo "【系统配置】"
echo "  CPU 核心数: $NUM_CORES 核"
echo "  评测总时长: ${DURATION} 秒"
echo ""
echo "【推理性能】"
echo "  推理速度: $TRACKING_SPEED FPS"
echo "  总帧数: $TOTAL_FRAMES 帧"
echo "  单帧延迟: $(echo "scale=2; 1000/$TRACKING_SPEED" | bc) ms"
echo ""
echo "【GPU 资源】"
echo "  GPU 利用率: ${GPU_AVG}% (平均) / ${GPU_MAX}% (峰值)"
echo "  GPU 显存: ${GPU_MEM_AVG} MB (平均) / ${GPU_MEM_MAX} MB (峰值)"
echo ""
echo "【CPU 资源】"
echo "  CPU 总体利用率: ${CPU_TOTAL_AVG}% (平均) / ${CPU_TOTAL_MAX}% (峰值)"
echo "  └─ 说明: 这是所有 $NUM_CORES 核的平均值"
echo ""
echo "  Python 进程 CPU: ${PYTHON_CPU_AVG}% (平均) / ${PYTHON_CPU_MAX}% (峰值)"
echo "  └─ 实际占用核心数: $(echo "scale=1; $PYTHON_CPU_AVG/100" | bc) 核 (平均)"
echo "  └─ 峰值占用核心数: $(echo "scale=1; $PYTHON_CPU_MAX/100" | bc) 核 (峰值)"
echo ""
echo "【CPU 利用率解释】"
echo "  • 总体利用率 ${CPU_TOTAL_AVG}% = ${PYTHON_CPU_AVG}% / $NUM_CORES 核"
echo "  • Python 实际使用: 约 $(echo "scale=1; $PYTHON_CPU_AVG/100" | bc) 个核心"
echo "  • 主要是单线程计算（匈牙利匹配、卡尔曼滤波）"
echo "  • 其余核心空闲或处理系统任务"
echo ""
echo "【精度指标】"
echo "  正在提取..."
grep -E "sAMOTA|AMOTA|AMOTP" "$LOG_DIR/inference.log" 2>/dev/null | tail -5 || echo "  (需要从完整日志中提取)"
echo ""
echo "========================================"
echo "详细日志:"
echo "  完整推理日志: $LOG_DIR/inference.log"
echo "  资源监控数据: $LOG_DIR/resources.log"
echo ""
echo "查看完整结果:"
echo "  tail -100 $LOG_DIR/inference.log"
echo "========================================"
