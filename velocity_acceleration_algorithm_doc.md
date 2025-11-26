# 速度和加速度计算算法说明

## 函数：`enhance_tracks_with_velocity_acceleration()`

### 📥 输入参数

#### 1. `track_results` (必需)
- **类型**: `List[Tuple]`
- **格式**: `[(bbox, track_id, state_string, obj_type), ...]`
- **说明**: SimpleTrack 返回的原始跟踪结果
  - `bbox`: BBox 对象或 numpy 数组，包含位置、尺寸、朝向等信息
  - `track_id`: 整数，跟踪目标的唯一ID
  - `state_string`: 字符串，如 `'alive_1_0'` 表示跟踪状态
  - `obj_type`: 整数，0=vehicle, 1=pedestrian

#### 2. `tracker` (必需)
- **类型**: `MOTModel` 对象
- **说明**: SimpleTrack 跟踪器对象
  - 包含所有活跃的 trackers（每个 tracker 对应一个跟踪目标）
  - 每个 tracker 有 `motion_model`，可以调用 `get_velocity()` 获取速度
  - 速度来自卡尔曼滤波器的状态向量 `[vx, vy, vz]`

#### 3. `velocity_history` (必需，会被函数修改)
- **类型**: `Dict[int, List[Tuple]]`
- **格式**: `{track_id: [(timestamp, vx, vy, vz), ...]}`
- **说明**: 
  - 存储每个跟踪目标的历史速度信息
  - 用于计算加速度
  - **注意**: 这个字典会被函数内部修改（添加新的速度记录）

#### 4. `current_timestamp` (可选，但推荐提供)
- **类型**: `float` 或 `None`
- **单位**: 秒
- **说明**: 
  - **如果提供**: 使用精确的时间差计算加速度
    ```python
    actual_dt = current_timestamp - prev_timestamp
    acceleration = (v_current - v_previous) / actual_dt
    ```
  - **如果不提供（None）**: 使用默认的 `dt` 参数
    ```python
    acceleration = (v_current - v_previous) / dt
    ```
  - **推荐**: 提供时间戳以获得更精确的加速度计算

#### 5. `dt` (可选，默认 0.1 秒)
- **类型**: `float`
- **单位**: 秒
- **默认值**: `0.1`
- **说明**: 
  - 当 `current_timestamp` 为 `None` 或无效时使用
  - 适用于帧率固定的场景（如固定 10Hz）

---

### 📤 输出结果

#### `enhanced_tracks`
- **类型**: `List[Tuple]`
- **格式**: `[(bbox, track_id, state_string, obj_type, velocity, acceleration), ...]`

**详细说明**:
- `bbox`: 同输入的 bbox
- `track_id`: 同输入的 track_id
- `state_string`: 同输入的 state_string
- `obj_type`: 同输入的 obj_type
- **`velocity`**: `numpy.ndarray`, shape=(3,), `[vx, vy, vz]`，单位：**m/s**
- **`acceleration`**: `numpy.ndarray`, shape=(3,), `[ax, ay, az]`，单位：**m/s²**

---

### 🔄 算法流程

#### 步骤 1: 提取当前速度
```python
for trk in tracker.trackers:
    velocity = trk.motion_model.get_velocity()  # 从卡尔曼滤波器获取
    # velocity = [vx, vy, vz] (m/s)
```

#### 步骤 2: 计算加速度
```python
if track_id in velocity_history and len(velocity_history[track_id]) > 0:
    # 获取上一帧的速度和时间戳
    prev_timestamp, prev_vx, prev_vy, prev_vz = velocity_history[track_id][-1]
    prev_velocity = np.array([prev_vx, prev_vy, prev_vz])
    
    # 计算实际时间差
    if current_timestamp is not None and prev_timestamp is not None:
        actual_dt = current_timestamp - prev_timestamp
    else:
        actual_dt = dt  # 使用默认时间间隔
    
    # 计算加速度
    acceleration = (velocity - prev_velocity) / actual_dt
else:
    # 第一帧，无历史数据
    acceleration = np.array([0.0, 0.0, 0.0])
```

#### 步骤 3: 更新速度历史
```python
velocity_history[track_id].append((current_timestamp, vx, vy, vz))
# 只保留最近 10 帧的历史
if len(velocity_history[track_id]) > 10:
    velocity_history[track_id].pop(0)
```

---

### ⏱️ 时间戳使用说明

#### 是否需要输入时间戳？

**答案：可选，但推荐提供**

1. **不提供时间戳**（使用固定时间间隔）
   - 适用于：帧率固定且已知的场景
   - 示例：固定 10Hz，每帧间隔 0.1 秒
   ```python
   enhanced = enhance_tracks_with_velocity_acceleration(
       track_results, tracker, velocity_history,
       current_timestamp=None,  # 不提供时间戳
       dt=0.1  # 固定 0.1 秒间隔
   )
   ```

2. **提供时间戳**（推荐，更精确）
   - 适用于：帧率变化、需要高精度、或时间戳可用的场景
   - 示例：使用实际的时间戳
   ```python
   enhanced = enhance_tracks_with_velocity_acceleration(
       track_results, tracker, velocity_history,
       current_timestamp=0.5,  # 当前帧时间戳（秒）
       dt=0.1  # 备用时间间隔
   )
   ```

#### 时间戳的作用

- **精确计算**: 如果帧率不稳定，使用实际时间差比固定 dt 更准确
- **自适应**: 自动适应帧率变化
- **高精度**: 对于需要精确加速度的场景（如控制算法），时间戳是必需的

---

### 📊 使用示例

#### 示例 1: 在主函数中使用（当前实现）
```python
# 初始化速度历史
velocity_history = {}  # {track_id: [(timestamp, vx, vy, vz), ...]}

# 处理每一帧
for i, file in enumerate(files):
    frame_timestamp = i * dt  # 或从数据中读取真实时间戳
    
    # 执行跟踪
    track_results = tracker.frame_mot(frame_data)
    
    # 增强跟踪结果，添加速度和加速度
    enhanced_track_results = enhance_tracks_with_velocity_acceleration(
        track_results, 
        tracker, 
        velocity_history, 
        current_timestamp=frame_timestamp,  # 提供时间戳
        dt=dt  # 备用时间间隔
    )
    
    # enhanced_track_results 现在包含速度和加速度信息
    for result in enhanced_track_results:
        bbox, track_id, state, obj_type, velocity, acceleration = result
        print(f"Track {track_id}: v={velocity}, a={acceleration}")
```

#### 示例 2: 不使用时间戳
```python
enhanced = enhance_tracks_with_velocity_acceleration(
    track_results, 
    tracker, 
    velocity_history,
    current_timestamp=None,  # 不提供时间戳
    dt=0.1  # 固定 0.1 秒间隔
)
```

---

### 🔍 算法特点

1. **速度来源**: 直接从 SimpleTrack 的卡尔曼滤波器状态向量中提取
2. **加速度计算**: 基于速度变化率，使用数值微分方法
3. **历史管理**: 自动维护速度历史，只保留最近 10 帧
4. **容错处理**: 如果时间差无效，自动使用默认 dt
5. **第一帧处理**: 第一帧无历史数据时，加速度为 [0, 0, 0]

---

### ⚠️ 注意事项

1. **速度历史会被修改**: `velocity_history` 字典会在函数内部被修改
2. **时间戳一致性**: 如果提供时间戳，确保所有帧的时间戳单位一致（推荐使用秒）
3. **第一帧**: 第一帧无法计算加速度（无历史数据），返回 [0, 0, 0]
4. **时间差验证**: 如果计算出的时间差 <= 0，会自动使用默认 dt

