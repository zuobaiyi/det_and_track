# Inference

You can use my DMSTrack model checkpoint to run cooperative tracking inference and evaluation for reproducing the tracking accuracy in the DMSTrack paper.

## **1. Inference and Evaluation:**
```shell
cd DMSTrack
python3 main_dkf.py \
--dataset v2v4real \
--det_name multi_sensor_differentiable_kalman_filter \
--num_frames_backprop 10 \
--num_frames_per_sub_seq -1 \
--num_epochs 0 \
--use_multiple_nets \
--seq_eval_mode all \
--run_evaluation_every_epoch \
--training_split train \
--evaluation_split val \
--regression_loss_weight 1 \
--association_loss_weight 0 \
--det_neg_log_likelihood_loss_weight 0 \
--feature fusion \
--clip_grad_norm 1 \
--load_model_path ./official_models/model_ego_epoch_3.pth \
--save_dir_prefix reproducing_official_result
```

The tracking and evaluation result will be saved in the folder:

```
DMSTrack
├── DMSTrack/
│   ├── results/
│   │   ├── v2v4real/
│   │   │   ├── reproducing_official_result/
│   │   │   │   ├── evaluation_multi_sensor_differentiable_kalman_filter_Car_val_all_H1_epoch_0/
│   │   │   │   │   ├── summary_car_average_eval3D.txt
│   │   │   │   │   ├── data_0/
```

We will see the tracking accuracy AMOTA 43.52.

### **参数说明 (Parameter Description):**

以下是推理命令中各参数的含义：

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--dataset` | str | `v2v4real` | 使用的数据集名称，当前支持 `v2v4real` |
| `--det_name` | str | `''` | 检测器名称，`multi_sensor_differentiable_kalman_filter` 表示使用多传感器可微分卡尔曼滤波器 |
| `--num_frames_backprop` | int | `-1` | 损失反向传播的过去帧数。如果为 `-1`，则对整个（子）序列计算损失 |
| `--num_frames_per_sub_seq` | int | `-1` | 训练时每个子序列的帧数，用于数据分块和随机打乱。如果为 `-1`，则每个序列就是一个子序列 |
| `--num_epochs` | int | `1` | 训练轮数。推理时设置为 `0` 表示不进行训练，只进行推理和评估 |
| `--use_multiple_nets` | flag | - | 为多辆车使用多个观测协方差网络（每个车辆一个网络） |
| `--seq_eval_mode` | str | `all` | 要评估的序列模式：`all` 表示所有序列，或指定单个序列如 `0000`, `0001` 等 |
| `--run_evaluation_every_epoch` | flag | - | 每个 epoch 后自动运行评估 |
| `--training_split` | str | `train` | 训练时使用的数据划分（`train` 或 `val`） |
| `--evaluation_split` | str | `val` | 评估时使用的数据划分（`train` 或 `val`） |
| `--regression_loss_weight` | float | `0` | 回归损失权重。推理时通常设置为 `1` |
| `--association_loss_weight` | float | `0` | 关联损失权重。推理时通常设置为 `0` |
| `--det_neg_log_likelihood_loss_weight` | float | `0` | 检测负对数似然损失权重。推理时通常设置为 `0` |
| `--feature` | str | `fusion` | 模型特征类型：`fusion`（融合特征）、`bev`（鸟瞰图特征）或 `pos`（位置特征） |
| `--clip_grad_norm` | float | `-1` | 梯度裁剪的最大范数。`-1` 表示不进行梯度裁剪 |
| `--load_model_path` | str | `''` | 加载的模型检查点路径（ego 车辆模型） |
| `--save_dir_prefix` | str | `''` | 保存目录的前缀，用于组织输出结果 |

**注意：** 在推理模式下（`num_epochs=0`），损失权重参数主要用于兼容性，实际不会进行反向传播和模型更新。

## **2. Visualization:**

You can append --show_vis to the above command to use Open3D to show the visualization of the tracking result frame by frame interactively.  
Or you can append --save_vis to the above command to use Open3D to show and save the visualization of the tracking result frame by frame automatically.
The tracking result images will be saved in the visualization folder in the above path.

## **3. (Optional) V2V4Real Baseline Inference and Evaluation:**
If you want to run the tracking inference and evaluation using my implementation of the V2V4Real's cooperative tracking baseline method CoBEVT + AB3DMOT, you can follow the commands: 

Tracking inference command:
```shell
cd ../AB3DMOT
python3 main.py --dataset v2v4real --det_name cobevt 
```

Evaluation command:
```shell
python3 scripts/KITTI/evaluate.py cobevt_Car_val_H1 1 3D 0.25 
```

We will see the tracking accuracy AMOTA 37.16.

