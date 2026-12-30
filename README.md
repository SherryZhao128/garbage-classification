# 面向垃圾分类的图像识别研究——多模型对比与易混淆类别识别改进

本项目在 TrashNet 和 RealWaste 上独立训练分类头。每个数据集比较五个冻结的 ImageNet 编码器，根据验证集宏平均 F1 选择骨干，再用该基线验证集上的前两对混淆类别训练三组消融。测试集不参与这些选择。

## 直接查看结果

| 数据集 | 测试集样本数 | 五种基线中测试宏平均 F1 最高的模型 | 宏平均 F1 | 结果表 |
| --- | ---: | --- | ---: | --- |
| TrashNet | 379 | MobileNetV3-Large | 89.14% | [模型对比](results/trashnet_scores.csv) |
| RealWaste | 713 | ResNet-50 | 86.88% | [模型对比](results/realwaste_scores.csv) |

消融实验按验证集选模。TrashNet 使用 ResNet-50，RealWaste 使用 EfficientNet-B0。测试集上的最高分仅用于描述结果。参见 [TrashNet 混淆矩阵](results/trashnet_matrix.png) 和 [RealWaste 混淆矩阵](results/realwaste_matrix.png)。

- results/*_scores.csv 汇总分类结果，分数用 0 到 1 表示。
- results/*_selection.json 是测试前固定的选择，results/trashnet.json 和 results/realwaste.json 含逐图预测、真实标签、文件路径和混淆矩阵。类别编号从 0 开始，顺序见 classes。
- results/*_paired.json 记录纠正、新增错误、每对双向错误数和配对区间。区间按差值原始尺度表示，乘 100 得百分点。结果表中的延迟仅为本机特征提取耗时。
- records 保存实际划分、校验值和重复样本审计。data、cache 与虚拟环境不进 Git。原始图片和权重按下列命令获取。

## 用 Python 3.11 重现实验

在项目根目录用 PowerShell 执行。建议在全新副本中复现，避免覆盖归档结果。下列 GPU 安装方式与实验机一致，CPU 环境可以把 cu124 换为 cpu。可编辑安装使脚本能定位本项目目录。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $py -m pip install -e '.[plots,test]'
& $py -m pytest -q
& $py scripts/weights.py
& $py -m garbage_cv.download trashnet realwaste
& $py -m garbage_cv.data trashnet realwaste
& $py -m garbage_cv.compare trashnet realwaste
& $py -m garbage_cv.analysis trashnet realwaste
& $py -m garbage_cv.latency
& $py scripts/figures.py
```

原始压缩包也可放在 data/archives/trashnet.zip 和 data/archives/realwaste.zip，运行 download 模块解压。若已生成划分，跳过 data 模块。其拒绝覆盖已有清单。复现前比较 records 与 data/manifests 下的样本路径和像素摘要。如权重或预处理改变，请使用新的项目副本避免重用特征。

绘制中文混淆矩阵时，建议安装微软雅黑或黑体。

## 单图预测

请先运行上面的训练步骤生成分类头。激活虚拟环境后运行 `python -m garbage_cv.predict trashnet 图片路径 --variant both`。也可选择 realwaste。支持 both、flip、weight 及五个基线的代码名，输出三个概率最高的标签。只加载自行训练或可信的 joblib 文件。

## 方法和数据

- 统一输入为 224 × 224。冻结骨干，在单位长度的特征上训练 L2 正则的多项逻辑回归。所有变体的样本权重总和保持为原训练集大小。
- 仅在训练分区额外生成水平镜像。验证集按双向误判率之和排序，入选前两对的类别每出现一次增加 0.5 权重。重采样以固定测试集逐图配对，种子 42，重复 2,000 次。冻结特征的实验结果不能代替全网络微调。
- [TrashNet 原作者仓库](https://github.com/garythung/trashnet) 与 [下载页](https://huggingface.co/datasets/garythung/trashnet)，Mindy Yang 和 Gary Thung。遵循作者 MIT 许可。
- [RealWaste 数据说明与出处](https://archive.ics.uci.edu/dataset/908/realwaste)，Sam Single、Saeid Iranmanesh、Raad Raad，2023。下载使用 [Kaggle 镜像](https://www.kaggle.com/datasets/joebeachcapital/realwaste)。原数据集 DOI 为 10.24432/C5SS4G。原图不随本项目分发。
- 编程辅助使用 Codex 和 scikit-learn 技能，方法与实验报告以实际代码及运行记录为准。工具参考文献为 Kassis T, Agarwal V, He Y, Patel D, Brueckner A M. Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. 2026. https://doi.org/10.48550/arXiv.2609.00065 。
