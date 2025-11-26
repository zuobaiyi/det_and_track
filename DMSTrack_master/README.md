<div align="center">
  
# 基于可微多传感器卡尔曼滤波器的自动驾驶概率3D多目标协同跟踪

Hsu-kuang Chiu<sup>1</sup>, Chien-Yi Wang<sup>2</sup>, Min-Hung Chen<sup>2</sup>, Stephen F. Smith<sup>1</sup>

<sup>1</sup>卡内基梅隆大学机器人研究所, <sup>2</sup>英伟达研究院

IEEE国际机器人与自动化会议 ([ICRA](https://2024.ieee-icra.org/)), 2024

[项目主页](https://eddyhkchiu.github.io/dmstrack.github.io/)  [arxiv](https://arxiv.org/abs/2309.14655)

<img src="images/project_page_fig1.jpg" height=400px>

</div>

## 概述

我们提出了一种新颖的算法：用于3D多目标协同跟踪的可微多传感器卡尔曼滤波器（DMSTrack）。我们的算法旨在能够估计来自不同网联自动驾驶车辆（CAVs）的每个检测的观测噪声协方差，从而更好地利用卡尔曼滤波器的理论最优性：最小化状态估计的期望误差。

为了训练我们的可微多传感器卡尔曼滤波器神经网络模型，我们使用每个检测的局部点云BEV特征和位置特征作为输入。我们通过测量跟踪结果与真值之间的差异来计算回归损失。更多详情，请参阅我们在[arxiv](https://arxiv.org/abs/2309.14655)上的论文。

实验结果表明，与V2V4Real\[1\]中的最先进方法相比，我们的算法在仅需0.037倍通信成本的情况下将跟踪准确率提高了17%。

  
## 实验结果
我们在V2V4Real \[1\]数据集上进行了实验，该数据集是全球首个公开可用的车对车感知真实世界数据集，包含3D跟踪基准。下表展示了与最先进的CoBEVT+AB3DMOT方法相比，在V2V4Real \[1\]数据集测试集上的协同跟踪性能和通信成本。基线结果包含来自V2V4Real \[1\]论文的结果以及我们自己的实现结果。

| 方法                                | AMOTA(↑) | AMOTP(↑) | sAMOTA(↑) | MOTA(↑)  | MT(↑)    | ML(↓)    | 成本 (MB) (↓)
|------------------------------------|----------|----------|-----------|----------|----------|----------|---------------------------|
| CoBEVT+AB3DMOT \[1\]               | 32.12    | 55.61    | 77.65     | 63.75    | 47.29    | 30.32    | 0.20
| CoBEVT+AB3DMOT (我们的实现)         | 37.16    | 57.20    | 84.54     | 84.14    | 57.07    | 15.83    | 0.20
| DMSTrack (我们的)                   | **43.52**    | **57.94**    | **91.50**     | **88.32**    | **68.35**    | **13.19**    | **0.0073**


以下视频展示了我们跟踪结果的可视化。不同的颜色代表不同的跟踪ID。



https://github.com/eddyhkchiu/DMSTrack/assets/30642642/d25a7cdf-25da-42ab-b009-47eac4c918c3


## 使用我们的代码

您可以按照分步说明来设置环境、下载数据集和模型检查点、运行模型推理、可视化跟踪结果以及从头开始训练模型。

- [环境设置](docs/SETUP.md)
- [数据](docs/DATA.md)
- [检查点](docs/CHECKPOINT.md)
- [推理](docs/INFERENCE.md)
- [训练](docs/TRAIN.md)
  

## 参考文献

我们主要使用以下两篇论文的开源代码作为参考来实现我们的算法。

- \[1\] *"V2V4Real: A Real-world Large-scale Dataset for Vehicle-to-Vehicle Cooperative Perception"*（V2V4Real：车对车协同感知的真实世界大规模数据集）, Runsheng Xu, Xin Xia, Jinlong Li, Hanzhao Li, Shuo Zhang, Zhengzhong Tu, Zonglin Meng, Hao Xiang, Xiaoyu Dong, Rui Song, Hongkai Yu, Bolei Zhou, Jiaqi Ma, CVPR 2023.
- \[2\] *"A Baseline for 3D Multi-Object Tracking"*（3D多目标跟踪基线）, Xinshuo Weng and Kris Kitani, IROS 2020.


## 引用我们的论文
```
@ARTICLE{chiu2024probabilistic,
  title={Probabilistic 3D Multi-Object Cooperative Tracking for Autonomous Driving via Differentiable Multi-Sensor Kalman Filter},
  author={Chiu, Hsu-kuang and Wang, Chien-Yi and Chen, Min-Hung and Smith, Stephen F.},
  journal={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2024}
}
```

## Overview

We propose a novel algorithm: Differentiable Multi-Sensor Kalman Filter for 3D Multi-Object Cooperative Tracking (DMSTrack). Our algorithm is designed to be capable of estimating observation noise covariance of each detection from different Connected Autonomous Vehicles (CAVs) to better take advantage of the Kalman Filter’s theoretical optimality property: minimizing the expected error of state estimation. 

To train our Differentiable Multi-Sensor Kalman Filter neural network model, we use each detection's local point cloud BEV feature and the positional feature as input. We calculate the regression loss by measureing the difference between the tracking result and the ground-truth. For more details, please refer to our paper at [arxiv](https://arxiv.org/abs/2309.14655).

The experiment results show that our algorithm improves the tracking accuracy by 17% with only 0.037x communication costs compared with the state-of-the-art method in V2V4Real\[1\].

  
## Experiment Result
We exeriment on the V2V4Real \[1\] dataset, which is the first worldwide available public real-world dataset for vehicle-to-vehicle perception with 3D tracking benchmarks. The following table shows the cooperative tracking performance and communication cost in the testing split of V2V4Real \[1\] dataset in comparison with the state-of-the-art CoBEVT+AB3DMOT method. The baseline results contain the one from the V2V4Real \[1\] paper and another one of our implementation.

| Method                             | AMOTA(↑) | AMOTP(↑) | sAMOTA(↑) | MOTA(↑)  | MT(↑)    | ML(↓)    | Cost (MB) (↓)
|------------------------------------|----------|----------|-----------|----------|----------|----------|---------------------------|
| CoBEVT+AB3DMOT \[1\]               | 32.12    | 55.61    | 77.65     | 63.75    | 47.29    | 30.32    | 0.20
| CoBEVT+AB3DMOT (our implementation)| 37.16    | 57.20    | 84.54     | 84.14    | 57.07    | 15.83    | 0.20
| DMSTrack (ours)                    | **43.52**    | **57.94**    | **91.50**     | **88.32**    | **68.35**    | **13.19**    | **0.0073**


The following video shows the visualization of our tracking result. Different colors represent different tracking IDs.



https://github.com/eddyhkchiu/DMSTrack/assets/30642642/d25a7cdf-25da-42ab-b009-47eac4c918c3


## Using our code

You can follow the step-by-step instructions to setup the environment, download the dataset and model checkpoints, run model inference, visualize the tracking results, and train the model from scratch.

- [Setup](docs/SETUP.md)
- [Data](docs/DATA.md)
- [Checkpoint](docs/CHECKPOINT.md)
- [Inference](docs/INFERENCE.md)
- [Train](docs/TRAIN.md)
  

## References

We mainly use the open source code of the following two papers as the reference to implement our algorithm.

- \[1\] *"V2V4Real: A Real-world Large-scale Dataset for Vehicle-to-Vehicle Cooperative Perception"*, Runsheng Xu, Xin Xia, Jinlong Li, Hanzhao Li, Shuo Zhang, Zhengzhong Tu, Zonglin Meng, Hao Xiang, Xiaoyu Dong, Rui Song, Hongkai Yu, Bolei Zhou, Jiaqi Ma, CVPR 2023.
- \[2\] *"A Baseline for 3D Multi-Object Tracking"*, Xinshuo Weng and Kris Kitani, IROS 2020.


## To Cite Our Paper
```
@ARTICLE{chiu2024probabilistic,
  title={Probabilistic 3D Multi-Object Cooperative Tracking for Autonomous Driving via Differentiable Multi-Sensor Kalman Filter},
  author={Chiu, Hsu-kuang and Wang, Chien-Yi and Chen, Min-Hung and Smith, Stephen F.},
  journal={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2024}
}
```
