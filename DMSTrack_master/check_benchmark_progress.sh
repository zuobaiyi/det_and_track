#!/bin/bash
# 检查评测进度脚本

LOG_DIR=$(ls -td /tmp/dmstrack_benchmark_* 2>/dev/null | head -1)

if [ -z "$LOG_DIR" ]; then
    echo "❌ 未找到评测日志目录"
    exit 1
fi

echo "========================================"
echo "DMSTrack 评测进度检查"
echo "========================================"
echo "日志目录: $LOG_DIR"
echo ""

if [ -f "$LOG_DIR/inference.log" ]; then
    # 检查是否完成
    if grep -q "Done!" "$LOG_DIR/inference.log" 2>/dev/null; then
        echo "✅ 评测已完成！"
        echo ""
        echo "【最终结果】"
        tail -50 "$LOG_DIR/inference.log" | grep -E "Tracking speed:|sAMOTA|AMOTA|MOTP|evaluation_metrics_dict"
    else
        echo "⏳ 评测进行中..."
        echo ""
        echo "【当前进度】"
        tail -10 "$LOG_DIR/inference.log" | grep -E "frame:|seq:|Tracking"
    fi
    echo ""
    echo "【资源使用】"
    if [ -f "$LOG_DIR/resources.log" ]; then
        LINES=$(wc -l < "$LOG_DIR/resources.log")
        echo "  监控数据点: $LINES 个"
        echo "  最近记录:"
        tail -3 "$LOG_DIR/resources.log"
    fi
else
    echo "⏳ 等待评测开始..."
fi

echo ""
echo "========================================"
echo "查看完整日志: tail -f $LOG_DIR/inference.log"
echo "========================================"
