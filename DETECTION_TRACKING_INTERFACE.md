# 检测与跟踪接口说明

本文档说明 `test_infer_with_tracking.py` 中检测和跟踪的接口代码位置。

## 1. 检测接口

### 1.1 检测模型初始化
**位置**: `test_infer_with_tracking.py` 第 330-332 行
```python
model = init_model(args.config, args.checkpoint, device=args.device)
```
- **功能**: 加载 CenterPoint 检测模型
- **输入**: 配置文件路径、权重文件路径、设备
- **输出**: 初始化好的检测模型

### 1.2 执行检测
**位置**: `test_infer_with_tracking.py` 第 420 行
```python
result, data = inference_detector(model, file_path)
```
- **功能**: 对单帧点云进行检测
- **输入**: 模型对象、点云文件路径
- **输出**: 
  - `result`: `Det3DDataSample` 对象，包含检测结果
  - `data`: 字典，包含点云数据

### 1.3 检测结果格式转换
**位置**: `test_infer_with_tracking.py` 第 421 行
```python
result, data = convert_result_format(result, data)
```
- **功能**: 将新格式转换为旧格式（兼容性处理）
- **位置**: `test_infer_with_tracking.py` 第 51-124 行

### 1.4 检测结果提取
**位置**: `test_infer_with_tracking.py` 第 126-170 行
```python
def convert_detections_to_simpletrack(result, score_thr=0.3):
    """将 CenterPoint 检测结果转换为 SimpleTrack 格式"""
```
- **功能**: 从检测结果中提取边界框、分数、类别，转换为 SimpleTrack 格式
- **输入**: 
  - `result`: 转换后的检测结果（列表格式）
  - `score_thr`: 分数阈值
- **输出**: 
  - `dets`: 检测框列表，每个元素为 `[x, y, z, heading, l, w, h, score]`
  - `det_types`: 类别列表

**关键代码**:
```python
# 提取检测框
boxes = boxes_3d.tensor.cpu().numpy()  # [N, 7] 或 [N, 8]
scores = scores_3d.cpu().numpy()       # [N]
labels = labels_3d.cpu().numpy()       # [N]

# 转换为 SimpleTrack 格式: [x, y, z, heading, l, w, h, score]
det_array = np.array([x, y, z, yaw, l, w, h, score])
```

## 2. 跟踪接口

### 2.1 SimpleTrack 初始化
**位置**: `test_infer_with_tracking.py` 第 337-340 行
```python
with open(args.track_config, 'r') as f:
    track_configs = yaml.load(f, Loader=yaml.Loader)
tracker = MOTModel(track_configs)
```
- **功能**: 加载配置文件并初始化跟踪器
- **配置文件**: `SimpleTrack/configs/nu_configs/giou.yaml`
- **核心类**: `SimpleTrack/mot_3d/mot.py` 中的 `MOTModel`

### 2.2 准备跟踪输入数据
**位置**: `test_infer_with_tracking.py` 第 430-442 行
```python
# 准备 ego 位姿（4x4 矩阵）
ego_matrix = np.eye(4)

# 准备 aux_info
aux_info = {'is_key_frame': True}
if track_configs.get('running', {}).get('has_velo', False):
    aux_info['velos'] = [[0.0, 0.0] for _ in dets]

# 构造 FrameData
frame_data = FrameData(
    dets=dets,              # 检测框列表
    ego=ego_matrix,         # 4x4 ego 位姿矩阵
    time_stamp=frame_timestamp,  # 时间戳（秒）
    pc=points[:, :3],       # 点云（可选）
    det_types=det_types,   # 类别列表
    aux_info=aux_info      # 辅助信息
)
```
- **FrameData 类**: `SimpleTrack/mot_3d/frame_data.py`
- **必需字段**:
  - `dets`: 检测框数组列表，格式 `[x, y, z, heading, l, w, h, score]`
  - `ego`: 4x4 齐次变换矩阵
  - `time_stamp`: 时间戳（秒）
  - `det_types`: 类别列表
  - `aux_info`: 必须包含 `'is_key_frame'`，如果 `has_velo=True` 需要 `'velos'`

### 2.3 执行跟踪
**位置**: `test_infer_with_tracking.py` 第 444 行
```python
track_results = tracker.frame_mot(frame_data)
```
- **核心方法**: `SimpleTrack/mot_3d/mot.py` 第 48-130 行
- **功能**: 执行多目标跟踪
- **输出格式**: 列表，每个元素为 `(bbox, track_id, state, obj_type)`
  - `bbox`: `BBox` 对象（`SimpleTrack/mot_3d/data_protos/bbox.py`）
  - `track_id`: 整数，轨迹ID
  - `state`: 字符串，轨迹状态（'alive', 'birth' 等）
  - `obj_type`: 整数，目标类型

### 2.4 BBox 对象属性
**位置**: `SimpleTrack/mot_3d/data_protos/bbox.py` 第 7-16 行
```python
class BBox:
    def __init__(self, x=None, y=None, z=None, h=None, w=None, l=None, o=None):
        self.x = x      # center x
        self.y = y      # center y
        self.z = z      # center z
        self.h = h      # height
        self.w = w      # width
        self.l = l      # length
        self.o = o      # orientation (heading/yaw)
        self.s = None   # detection score
```

## 3. 可视化接口

### 3.1 可视化函数
**位置**: `test_infer_with_tracking.py` 第 172-280 行
```python
def visualize_frame_with_tracking(points, detections, tracks, output_path, score_thr=0.3):
    """可视化单帧：点云 + 检测框 + 跟踪ID"""
```

**输入参数**:
- `points`: 点云数据，numpy 数组 `[N, 3]` 或 `[N, 4]`
- `detections`: 检测框列表（用于调试，如果没有跟踪结果）
- `tracks`: 跟踪结果列表，格式 `[(bbox, track_id, state, obj_type), ...]`
- `output_path`: 输出图像路径
- `score_thr`: 分数阈值

**绘制内容**:
1. 点云（俯视图，使用高度着色）
2. 跟踪框（红色=车辆，绿色=行人）
3. 朝向箭头（显示目标朝向）
4. 跟踪ID标签

### 3.2 边界框绘制函数
**位置**: `test_infer_with_tracking.py` 第 155-180 行
```python
def draw_bbox_top_view(ax, x, y, l, w, yaw, color, label_text=None, linewidth=2):
    """在俯视图中绘制3D边界框的投影"""
```
- **功能**: 绘制边界框的俯视图投影，包括朝向箭头和标签

## 4. 关键接口代码位置总结

| 功能 | 文件位置 | 行号 | 说明 |
|------|---------|------|------|
| 检测模型初始化 | `test_infer_with_tracking.py` | 330-332 | `init_model()` |
| 执行检测 | `test_infer_with_tracking.py` | 420 | `inference_detector()` |
| 检测结果转换 | `test_infer_with_tracking.py` | 126-170 | `convert_detections_to_simpletrack()` |
| 跟踪器初始化 | `test_infer_with_tracking.py` | 337-340 | `MOTModel(configs)` |
| 跟踪执行 | `test_infer_with_tracking.py` | 444 | `tracker.frame_mot()` |
| FrameData 类 | `SimpleTrack/mot_3d/frame_data.py` | 7-20 | 跟踪输入数据封装 |
| MOTModel 类 | `SimpleTrack/mot_3d/mot.py` | 14-235 | 跟踪核心算法 |
| BBox 类 | `SimpleTrack/mot_3d/data_protos/bbox.py` | 7-150 | 边界框数据结构 |
| 可视化函数 | `test_infer_with_tracking.py` | 172-280 | `visualize_frame_with_tracking()` |

## 5. 数据流

```
点云文件 (.bin)
    ↓
CenterPoint 检测 (inference_detector)
    ↓
检测结果 (Det3DDataSample)
    ↓
格式转换 (convert_result_format)
    ↓
提取检测框 (convert_detections_to_simpletrack)
    ↓
构造 FrameData
    ↓
SimpleTrack 跟踪 (tracker.frame_mot)
    ↓
跟踪结果 [(bbox, track_id, state, obj_type), ...]
    ↓
可视化 (visualize_frame_with_tracking)
    ↓
输出图像/视频
```

## 6. 调试建议

如果视频中没有目标框，检查：

1. **检测结果是否为空**:
   ```python
   print(f"Detections: {len(dets)} objects")
   ```

2. **跟踪结果是否为空**:
   ```python
   active_tracks = [r for r in track_results if r[2] == 'alive']
   print(f"Active tracks: {len(active_tracks)}")
   ```

3. **BBox 对象属性**:
   ```python
   bbox = track_results[0][0]
   print(f"BBox type: {type(bbox)}")
   if isinstance(bbox, BBox):
       print(f"x={bbox.x}, y={bbox.y}, yaw={bbox.o}")
   ```

4. **可视化函数是否正确调用**:
   检查 `visualize_frame_with_tracking()` 是否接收到非空的 `tracks` 参数






