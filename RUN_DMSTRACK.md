# 运行 DMSTrack 跟踪指南

## 准备工作

### 1. 检查依赖

DMSTrack 需要以下依赖：
- PyTorch
- NumPy
- Matplotlib
- Open3D (可选，用于可视化)

如果缺少依赖，请先安装：

```bash
# 检查是否有 conda 环境
conda env list

# 或者安装 PyTorch
pip install torch torchvision numpy matplotlib
```

### 2. 确认文件位置

已准备好的文件：
- ✅ 检测文件: `DMSTrack_master/AB3DMOT/data/nuScenes/detection/centerpoint_Car_val/ego/0000.txt`
- ✅ 模型文件: `DMSTrack_master/DMSTrack/official_models/model_ego_epoch_3.pth`
- ✅ 配置文件: `DMSTrack_master/DMSTrack/configs/nuScenes.yml`

## 运行方式

### 方式 1: 使用脚本（推荐）

```bash
cd /home/zhihua/Downloads/codes/mmdetection3d-dev-1.x
./run_dmstrack_tracking.sh
```

### 方式 2: 直接运行

```bash
cd /home/zhihua/Downloads/codes/mmdetection3d-dev-1.x/DMSTrack_master/DMSTrack

python main_dkf.py \
    --dataset nuScenes \
    --split val \
    --det_name centerpoint \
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
    --det_neg_log_likelihood_loss_weight 0
```

## 参数说明

- `--dataset nuScenes`: 数据集名称
- `--split val`: 数据分割（val/test）
- `--det_name centerpoint`: 检测器名称
- `--load_model_path`: 模型权重路径
- `--feature fusion`: 特征类型（fusion/bev/pos）
- `--num_epochs 0`: 0 表示只推理，不训练
- `--seq_eval_mode 0000`: 评估的序列（0000 或 all）
- `--use_static_default_R`: 使用静态协方差矩阵（不需要检测特征文件）
- `--save_dir_prefix`: 结果保存目录前缀

## 输出结果

跟踪结果将保存在：
```
DMSTrack_master/results/nuScenes/centerpoint_dmstrack/evaluation_centerpoint_Car_val_0000_H1_epoch_0/
```

包含：
- `data_0/`: 跟踪结果文件（每帧一个文件）
- `summary_*.txt`: 评估摘要文件

## 注意事项

1. **检测特征文件**: 
   - 如果使用 `--use_static_default_R`，不需要检测特征文件
   - 如果不使用，需要从检测器中间层提取特征文件

2. **模型权重**:
   - 预训练模型是在 V2V4Real 数据集上训练的
   - 对于 nuScenes 数据集，可能需要重新训练或使用静态协方差矩阵

3. **序列名称**:
   - 当前使用 `0000` 作为序列名称
   - 如果数据有多个序列，可以使用 `all` 评估所有序列

## 故障排除

### 问题 1: ModuleNotFoundError: No module named 'torch'

**解决方案**:
```bash
# 安装 PyTorch
pip install torch torchvision

# 或使用 conda
conda install pytorch torchvision -c pytorch
```

### 问题 2: 找不到检测文件

**检查**:
```bash
ls -lh DMSTrack_master/AB3DMOT/data/nuScenes/detection/centerpoint_Car_val/ego/0000.txt
```

### 问题 3: 找不到模型文件

**检查**:
```bash
ls -lh DMSTrack_master/DMSTrack/official_models/model_ego_epoch_3.pth
```

## 下一步

跟踪完成后，可以：
1. 查看跟踪结果文件
2. 可视化跟踪结果
3. 评估跟踪性能（如果有 ground truth）


