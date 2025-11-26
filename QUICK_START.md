# 快速开始指南

## 最简单的使用方法

### 1. 使用静态协方差矩阵（推荐新手）

```bash
python run_centerpoint_dmstrack.py --input-dir detections_for_dmstrack --use-static-R
```

**优点**：
- ✅ 不需要模型权重文件
- ✅ 运行速度快
- ✅ 适合快速测试

### 2. 使用预训练模型（推荐，性能更好）

```bash
python run_centerpoint_dmstrack.py \
    --input-dir detections_for_dmstrack \
    --model-path DMSTrack/official_models/model_ego_epoch_3.pth \
    --feature fusion
```

**优点**：
- ✅ 使用深度学习模型，性能更好
- ✅ 模型权重文件已存在

## 参数说明

### 必需参数
- `--input-dir`: 检测结果目录（你已经有了：`detections_for_dmstrack`）

### 常用可选参数
- `--use-static-R`: 使用静态协方差矩阵（不需要模型）
- `--model-path`: 模型权重路径
- `--feature`: 特征类型（fusion/bev/pos），默认 fusion
- `--score-thr`: 检测分数阈值，默认 0.0（不过滤）
- `--save-dir-prefix`: 结果保存目录前缀

## 输出结果位置

跟踪结果保存在：
```
DMSTrack/results/nuScenes/centerpoint_dmstrack/evaluation_centerpoint_{类别}_val_all_H1_epoch_0/
```

例如：
- `evaluation_centerpoint_Car_val_all_H1_epoch_0/` - 车辆跟踪结果
- `evaluation_centerpoint_Pedestrian_val_all_H1_epoch_0/` - 行人跟踪结果

## 常见问题

### Q: 我应该用哪个方法？
**A**: 
- 如果只是想快速测试 → 使用方法1（`--use-static-R`）
- 如果需要更好的性能 → 使用方法2（使用模型）

### Q: 运行需要多长时间？
**A**: 取决于数据量，通常几分钟到十几分钟

### Q: 如何查看跟踪结果？
**A**: 结果文件在 `DMSTrack/results/nuScenes/` 目录下，每个类别一个文件夹

## 下一步

运行完成后，你可以：
1. 查看跟踪结果文件
2. 使用 DMSTrack 的评估工具评估性能
3. 可视化跟踪结果（如果支持）




