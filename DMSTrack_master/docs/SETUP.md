# 环境安装指南 (Setup)

## **1. 创建 Conda 环境：**
```shell
conda create -n dmstrack python=3.7
conda activate dmstrack
```

## **2. 安装 V2V4Real 依赖：**

说明：以下步骤与官方 V2V4Real 文档不同，因为官方提供的安装流程在作者机器上无法正常工作。请严格按照下面顺序执行，尤其是第一次安装 `spconv-cu113` 的步骤（即使看起来多余，也必须执行）。在完成本节后你会看到一些依赖冲突的报错，这是预期现象，无需担心，后续步骤会继续缓解这些冲突，且不影响最终运行检测推理。

```shell
conda install pytorch==1.12.0 torchvision==0.13.0 cudatoolkit=11.3 -c pytorch -c conda-forge
pip install spconv-cu113
cd V2V4Real
pip install -r requirements.txt
pip install open3d==0.16.0
python setup.py develop
python opencood/utils/setup.py build_ext --inplace
pip install spconv-cu113==2.1.25
cd ../
```

预期报错信息：  
"  
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.  
cumm 0.4.11 requires pccm>=0.4.2, but you have pccm 0.3.4 which is incompatible.  
"  
这是正常的，不影响继续。

## **3. 安装 AB3DMOT：**

说明：由于 AB3DMOT 与 V2V4Real 的依赖版本存在差异，也会出现冲突提示，属于正常现象。继续安装即可，这不会影响后续的检测推理、跟踪与评估。

```shell
cd AB3DMOT
pip install -r requirements.txt
cd Xinshuo_PyToolbox
pip install -r requirements.txt
cd ../../
```

预期第一次 `pip install` 后的报错信息：  
"  
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.  
open3d 0.16.0 requires matplotlib>=3, but you have matplotlib 2.2.3 which is incompatible.  
open3d 0.16.0 requires pyyaml>=5.4.1, but you have pyyaml 5.4 which is incompatible.  
open3d 0.16.0 requires scikit-learn>=0.21, but you have scikit-learn 0.19.2 which is incompatible.  
v2v4real 0.1.0 requires matplotlib~=3.3.3, but you have matplotlib 2.2.3 which is incompatible.  
v2v4real 0.1.0 requires numba==0.49.0, but you have numba 0.56.2 which is incompatible.  
v2v4real 0.1.0 requires opencv-python~=4.5.1.48, but you have opencv-python 4.2.0.32 which is incompatible.  
"  
这些冲突提示可以忽略。

## **4. 安装 DMSTrack 自身依赖：**

说明：此步骤会尽可能缓解前面遗留的依赖冲突，但仍可能残留一个冲突提示，是预期现象，不影响功能。安装完成后该环境可以运行以下全部内容：V2V4Real 协同检测推理、AB3DMOT 跟踪与评估、DMSTrack 协同跟踪的训练、评估与可视化。

```shell
pip install -r requirements.txt
```

预期报错信息：  
"  
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.  
v2v4real 0.1.0 requires numba==0.49.0, but you have numba 0.56.2 which is incompatible.  
"  
可忽略。

## **5. 设置 PYTHONPATH：** 

请根据你本地代码路径 `PATH_TO_THE_CODE` 设置环境变量。每次运行 `conda activate dmstrack` 后都需要重新执行，除非你把它写进激活脚本。

```shell
export PYTHONPATH=${PYTHONPATH}:${PATH_TO_THE_CODE}/DMSTrack/AB3DMOT
export PYTHONPATH=${PYTHONPATH}:${PATH_TO_THE_CODE}/DMSTrack/AB3DMOT/Xinshuo_PyToolbox
export PYTHONPATH=${PYTHONPATH}:${PATH_TO_THE_CODE}/DMSTrack/V2V4Real
export PYTHONPATH=${PYTHONPATH}:${PATH_TO_THE_CODE}/DMSTrack
```

可选：将上述内容写入 Conda 自动激活：
```shell
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
echo "export PYTHONPATH=\${PYTHONPATH}:$PATH_TO_THE_CODE/DMSTrack/AB3DMOT:$PATH_TO_THE_CODE/DMSTrack/AB3DMOT/Xinshuo_PyToolbox:$PATH_TO_THE_CODE/DMSTrack/V2V4Real:$PATH_TO_THE_CODE/DMSTrack" > $CONDA_PREFIX/etc/conda/activate.d/dmstrack_path.sh
```

## **6. 快速验证环境：**
```shell
python -c "import torch; print(torch.cuda.is_available())"
python -c "import spconv; print(spconv.__version__)"
python -c "import open3d; print(open3d.__version__)"
```

若均正常输出版本或 True，即安装基本完成。

## **7. 常见问题提示：**

| 现象 | 说明 | 处理建议 |
|------|------|----------|
| pip dependency conflicts | 预期行为 | 忽略或后续手动精简版本 |
| numba 版本不匹配 | v2v4real 要求旧版 | 若不影响运行可忽略，需要可视化性能时再降级 |
| open3d 报 matplotlib 版本冲突 | 由于旧环境 | 保留现状即可，除非需要 open3d 交互绘图高级功能 |

---

完成以上步骤即可进入数据准备与模型推理/训练阶段。

如需更详细的整体流程，请参考 `DMSTrack算法详解.md`。
