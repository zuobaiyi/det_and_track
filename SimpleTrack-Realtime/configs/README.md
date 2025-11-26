# SimpleTrack-Realtime 配置文件说明

## 配置文件列表

所有配置文件已合并到 `configs/` 目录，使用文件名区分数据集和用途：

### nuScenes 数据集配置
- **`nuscenes_giou.yaml`** - nuScenes 数据集，使用 GIoU 关联
  - 特点：低分数阈值(0.01)，启用速度跟踪，立即输出(min_hits_to_birth=0)
  - 适用于：实时检测和跟踪，需要快速响应

- **`nuscenes_iou.yaml`** - nuScenes 数据集，使用 IoU 关联
  - 特点：低分数阈值(0.01)，不启用速度跟踪，需要1帧确认

### Waymo 数据集配置
- **`waymo_pd_kf_giou.yaml`** - Waymo 数据集，行人检测，使用 GIoU 关联
  - 特点：中等分数阈值(0.5)，不启用速度跟踪，需要3帧确认
  - 适用于：Waymo 数据集的行人跟踪

- **`waymo_vc_kf_giou.yaml`** - Waymo 数据集，车辆检测，使用 GIoU 关联
  - 特点：高分数阈值(0.7)，不启用速度跟踪，需要3帧确认
  - 适用于：Waymo 数据集的车辆跟踪

## 配置文件参数说明

### running 部分
- `score_threshold`: 检测分数阈值，低于此值的检测会被过滤
- `max_age_since_update`: 轨迹最大未更新帧数，超过此值轨迹会被删除
- `min_hits_to_birth`: 新轨迹需要连续匹配的帧数才能输出
- `asso`: 关联方法（giou/iou/m_dis）
- `has_velo`: 是否启用速度跟踪
- `motion_model`: 运动模型（kf=卡尔曼滤波）

### redundancy 部分
- `mode`: 冗余模式（default/mm）
- `det_score_threshold`: 冗余检测的分数阈值
- `det_dist_threshold`: 冗余检测的距离阈值

### data_loader 部分
- `pc`: 是否加载点云
- `nms`: 是否进行 NMS
- `nms_thres`: NMS 阈值

## 使用建议

对于实时检测和跟踪（如 `test_infer_with_tracking.py`），推荐使用：
- **`nuscenes_giou.yaml`** - 默认配置，适合实时处理






