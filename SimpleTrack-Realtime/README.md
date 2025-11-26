# SimpleTrack-Realtime

这是 SimpleTrack 的精简版本，专门用于实时检测和跟踪。

## 目录结构

```
SimpleTrack-Realtime/
├── mot_3d/          # 核心跟踪算法代码
├── configs/         # 配置文件
├── setup.py         # 安装脚本
├── requirements.txt # 依赖包
└── LICENSE          # 许可证
```

## 用途

此版本移除了以下非实时处理相关的文件：
- `benchmark/` - 性能测试工具
- `tools/` - 批量处理工具
- `preprocessing/` - 数据预处理脚本
- `data_loader/` - 数据加载器（实时处理不需要）
- `demo_data/` - 演示数据
- `preprocessed/` - 预处理数据
- `results/` - 结果文件
- `docs/` - 文档文件
- `waymo-open-dataset/` - Waymo数据集相关

## 使用方法

在 `test_infer_with_tracking.py` 中，路径已更新为 `SimpleTrack-Realtime`。

## 依赖

请参考 `requirements.txt` 安装必要的依赖包。






