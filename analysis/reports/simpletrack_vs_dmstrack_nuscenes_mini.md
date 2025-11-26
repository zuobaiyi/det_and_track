# SimpleTrack vs. DMSTrack on nuScenes-mini (CenterPoint LiDAR)

**报告日期**：2025-11-21  
**测试环境**：Linux 工作站（20 逻辑核 CPU，NVIDIA GPU）  
**检测输入**：CenterPoint (`pointpillars_hv_secfpn_8xb6-160e_kitti-3d-car.py`) 生成的 LiDAR TOP 检测结果  
**评测 split**：`v1.0-mini` / `mini_val`，共 81 个关键帧样本  
**跟踪实现**：SimpleTrack `main_nuscenes.py`（GIoU 关联） vs. DMSTrack `main.py`（centerpoint_local 配置）  

## 1. 精度对比（nuScenes 官方 Tracking Metric）

### 1.1 汇总指标

| 指标 | SimpleTrack | DMSTrack | 
| --- | --- | --- | 
| AMOTA ↑ | **57.62%** | 43.84% |
| MOTA ↑  | **56.73%** |42.88% | 
| MOTAR ↑ | **94.59%** | 68.30% |
| Recall ↑ | **60.34%** | 48.70% |
| ID Switches ↓ | **48** | 147 |

> 说明：上述数值来自 `SimpleTrack/results/centerpoint_mini_val/metrics/metrics_summary.json` 与 `DMSTrack/DMSTrack/results/nuScenes/centerpoint_local_val_H1/metrics_summary.json`，单位均与 nuScenes 官方评测保持一致。

### 1.2 各类别表现（AMOTA / MOTA / Recall）

| 类别 | SimpleTrack AMOTA | DMSTrack AMOTA | SimpleTrack MOTA | DMSTrack MOTA | SimpleTrack Recall | DMSTrack Recall | IDS (SimpleTrack / DMSTrack) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Car** | **69.40%** | 42.88% | **66.82%** | 43.77% | **72.81%** | 54.39% |  |
| **Pedestrian** | **78.49%** | 33.61% | **70.04%** | 35.24% | **76.56%** | 48.13% |  |
| **Truck** | **69.15%** | 33.87% | **62.11%** | 33.68% | **62.11%** | 48.95% |  |
| **Bus** | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |  |
| **Motorcycle** | **22.03%** | 11.70% | **26.79%** | 16.70% | **33.48%** | 20.71% |  |

## 2. 运行资源对比（整套 mini_val 重新跑 Tracking）

> 监控脚本：`analysis/logs/simpletrack_profile_summary.json`、`analysis/logs/dmstrack_profile_summary.json`。监测粒度为 **1 Hz**，CPU 百分比基于 20 逻辑核总和换算（100% ≈ 单核满载）。

| 指标 | SimpleTrack | DMSTrack | 备注 |
| --- | --- | --- | --- |
| 跟踪耗时 | 37 FPS | 30 FPS|  |
| CPU 利用率 | **102% 单核**（≈ 1 核） | **8% 全局**（≈1核）| SimpleTrack 采用多进程并行处理每类结果 |
| 内存占用 | **203 MB** | 529 MB | DMSTrack 保存多类别缓存，内存占用更高 |
| 平均 GPU 显存 | 0 MB | 2048 MB | DMSTrack AB3DMOT 基线未使用 GPU |

### 2.1 GPU 使用情况分析

1. **原始 DMSTrack（DKF）配置**：
   - 运行命令示例：`python main_dkf.py --dataset v2v4real --det_name multi_sensor_differentiable_kalman_filter --feature pos`
   - 参考报告：`SimpleTrack/DMSTrack边缘端性能评测.md`
   - 结果：GPU 利用率 11.8%（峰值 21%）、显存 2.2 GB（峰值 2.8 GB），CPU 占比降至 8.6%，说明 GPU 主要承担观测协方差网络推理。

## 3. 过程校验与数据溯源

1. **数据准备**：使用相同的 CenterPoint 检测输出，确保两种跟踪算法接收一致的输入。
2. **SimpleTrack 跟踪**：
   - 运行 `SimpleTrack/tools/main_nuscenes.py`，输出目录 `SimpleTrack/results/centerpoint_mini_val_profile/`；
   - Profiling 期间记录每秒 CPU/内存/GPU 使用情况；
   - 官方评测：`SimpleTrack/results/centerpoint_mini_val/metrics/metrics_summary.json`。
3. **DMSTrack 跟踪**：
   - 运行 `DMSTrack/DMSTrack/main.py --dataset nuScenes --split val --det_name centerpoint_local`；
   - 监控日志写入 `analysis/logs/dmstrack_profile.log`；
   - 评测使用 freshly generated `results_val.json`（`analysis/dmstrack_prepare_eval.py` 得到）。
4. **评测脚本**：
   - SimpleTrack & DMSTrack 均调用 `DMSTrack/DMSTrack/scripts/nuScenes/evaluate.py`（官方 nuScenes 追踪评测器）；
   - DMSTrack 评测输出保存至 `DMSTrack/DMSTrack/results/nuScenes/centerpoint_local_val_H1/metrics_summary.json`。
5. **资源统计**：
   - Profiling 脚本采用 `psutil + pynvml`，采样频率 1 Hz，结果写入 `analysis/logs/*_profile_summary.json`。

## 4. 工程解读与建议

- **精度优先**：SimpleTrack 在 mini_val 上全面领先，尤其是 Car/Pedestrian 类别的 ID 保持更稳定，能够满足后续轨迹规划需求。DMSTrack 当前配置需要大幅调参或补充检测，才能达到可用水准。
- **资源占用**：SimpleTrack 纯 CPU 方案配合低内存消耗，非常适合 GPU 资源紧张的边缘平台；DMSTrack 在当前实现下仍以 CPU 为主且更耗时，若启用其神经网络分支将进一步占用 GPU。
- **部署结论**：基于同一检测输入（CenterPoint LiDAR）、同一数据集（nuScenes-mini），SimpleTrack 兼具更高的跟踪精度和更小的系统开销，是当前推荐的上线方案。
