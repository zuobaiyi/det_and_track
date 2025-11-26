# nuScenes-mini 数据转换和使用说明

## 概述

本脚本用于将CenterPoint在nuScenes-mini数据集上的检测结果转换为DMSTrack需要的格式。

## 数据路径

- **CenterPoint检测结果**: `/home/zhihua/下载/codes/mmdetection3d-dev-1.x/detections_for_dmstrack`
  - 文件格式: `n008-2018-08-01-15-16-36-0400__LIDAR_TOP__1533151603547590.pcd.txt`
  - 内容格式: `frame_id category x y z w h l yaw score` (空格分隔)
  
- **nuScenes-mini数据根目录**: 包含 `v1.0-mini` 文件夹的路径
  - 标签路径: `nusences_mini/v1.0-mini`
  - 点云路径: `nusences_mini/samples/LIDAR_TOP`

## 使用步骤

### 1. 安装依赖

```bash
pip install nuscenes-devkit
```

### 2. 运行转换脚本

```bash
cd DMSTrack
python3 scripts/convert_centerpoint_nuscenes_mini.py \
  --src-det /home/zhihua/下载/codes/mmdetection3d-dev-1.x/detections_for_dmstrack \
  --nuscenes-dataroot /path/to/nusences_mini \
  --dst-det-root ../AB3DMOT/data/v2v4real/detection \
  --dst-feat-root ../V2V4Real/official_models/centerpoint_pillar_pos/npy \
  --det-name centerpoint_pillar_pos \
  --split val
```

**参数说明**:
- `--src-det`: CenterPoint检测结果目录
- `--nuscenes-dataroot`: nuScenes-mini数据集根目录（包含v1.0-mini文件夹）
- `--dst-det-root`: 输出检测文件根目录
- `--dst-feat-root`: 输出特征文件根目录
- `--det-name`: 检测器名称（用于创建输出文件夹）
- `--split`: 数据集分割（train/val）

### 3. 运行DMSTrack评测

转换完成后，运行DMSTrack评测：

```bash
cd DMSTrack
python3 main_dkf.py \
  --dataset v2v4real \
  --det_name centerpoint_pillar_pos \
  --feature pos \
  --evaluation_split val \
  --seq_eval_mode all \
  --load_model_path ./official_models/model_ego_epoch_3.pth
```

## 输出文件

转换脚本会生成以下文件：

1. **检测文件**: `AB3DMOT/data/v2v4real/detection/centerpoint_pillar_pos_Car_val/ego/0000.txt`
   - 格式: AB3DMOT标准格式（逗号分隔）
   - 内容: `frame, type, xmin, ymin, xmax, ymax, score, h, w, l, x, y, z, yaw, alpha`

2. **特征文件**: `V2V4Real/official_models/centerpoint_pillar_pos/npy/ego/`
   - `XXXX_feature.npy`: 占位符特征（全零）
   - `XXXX_early_feature.npy`: 占位符早期特征（全零）
   - `XXXX_transformation_matrix.npy`: 单位变换矩阵

3. **场景映射文件**: `AB3DMOT/data/scene_map_nuscenes_mini.json`
   - 将nuScenes场景名称映射到DMSTrack序列ID

## 注意事项

1. **帧数统计**: 转换脚本会自动统计每个场景的帧数，并生成序列配置。如果场景数量或帧数与预期不符，请检查：
   - nuScenes-mini数据是否完整
   - 检测结果文件是否与数据匹配

2. **自动检测**: `main_dkf.py` 会自动检测数据集类型：
   - 如果检测到40帧/序列且存在 `scene_map_nuscenes_mini.json`，会使用nuScenes-mini配置
   - 如果检测到147帧/序列，会使用V2V4Real配置

3. **特征占位符**: 当前版本使用全零占位符特征。如果需要使用真实特征，需要：
   - 从CenterPoint模型提取BEV特征
   - 替换占位符特征文件

## 故障排除

### 问题1: 找不到nuscenes-devkit
```
ImportError: nuscenes-devkit is required
```
**解决**: 安装nuscenes-devkit
```bash
pip install nuscenes-devkit
```

### 问题2: 检测文件无法匹配
```
[WARN] No mapping found for xxx.pcd.txt
```
**解决**: 检查：
- nuScenes-mini数据路径是否正确
- 检测结果文件名格式是否正确
- nuScenes版本是否为v1.0-mini

### 问题3: 序列配置不正确
**解决**: 转换脚本会在控制台输出序列配置，可以手动更新 `main_dkf.py` 中的配置。

