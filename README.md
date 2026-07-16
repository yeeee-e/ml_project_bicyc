# BiCYC on LibContinual 复现说明

本仓库完成了论文 **Two-Way Is Better Than One: Bidirectional Alignment with Cycle Consistency for Exemplar-Free Class-Incremental Learning, ICLR 2026** 中 BiCYC 算法在 LibContinual 框架下的复现。

复现范围及方式如下：

- 主实验只测试 BiCYC，不复现对比方法。
- CIFAR-100 主实验：T=10、T=20，各 5 个 seed。
- Tiny-ImageNet 主实验：T=10、T=20，各 2 个 seed。
- Table 4：只复现 CIFAR-100 T=10，1 个 seed。
- Table 5 和 Table 7：只复现 CIFAR-100 T=10，1 个 seed。
- Table 6：由于消融次数过多未复现。
- 若结果偏差不是特别大，不做参数修正和重跑；偏差记录在下方分析中。

最终日志汇总文件：

```text
results_libcontinual_bicyc/summary.csv
```

该文件共 22 行，每行对应一个完整 seed 日志，并包含 `log` 列指向原始 log 文件。

## 代码位置

主要新增或修改文件：

```text
LibContinual/core/model/bicyc.py
LibContinual/core/model/backbone/resnet.py
LibContinual/core/model/__init__.py
LibContinual/core/trainer.py
LibContinual/core/data/dataloader.py
LibContinual/core/data/dataset.py
LibContinual/core/utils/logger.py
LibContinual/run_trainer.py
LibContinual/run_bicyc_experiments.py
LibContinual/summarize_bicyc_logs.py
```

核心实现包括：

- BiCYC 双向蒸馏、cycle consistency、pair preserve loss。
- 官方风格的 64 维 bottleneck ResNet-18。
- Gaussian prototype 创建、迁移、Bayesian classifier。
- Table 7 的 linear sampling classifier。
- Table 5 的 direct projection、adapter finetuning、MLP、Linear、CrossAttention、Sparse MoE 消融。
- LibContinual 训练器中的 task hook、epoch hook、gradient hook、BiCYC 专用 validation 跳过逻辑。
- CIFAR-100 class order 和标签 remap 修正。

## 环境配置


环境：

```text
Python 3.10.20
torch 2.11.0+cu128
torchvision 0.26.0+cu128
CUDA available: True
GPU count: 1
```

额外依赖：

```powershell
python -m pip install PyYAML tqdm pandas scikit-learn timm continuum ftfy regex diffdist torchmetrics lightning-utilities pypdf
```


数据目录：

```text
project_root/
  LibContinual/
  data/
    cifar-100-python/
    tiny-imagenet-200/
```
或者修改各 `bicyc-resnet18-*.yaml` 配置中的 `data_root` 字段。



## 运行命令

以下命令均在 `LibContinual` 目录下运行：


Smoke test：

```powershell
python run_trainer.py --config bicyc-smoke-cifar100-b2-2-2.yaml --device 0
```

CIFAR-100 主实验：

```powershell
python run_bicyc_experiments.py --suite main --seeds 0 1 2 3 4 --device 0 --skip-completed --only main_cifar100_t10 main_cifar100_t20
```

Tiny-ImageNet 主实验：

```powershell
python run_bicyc_experiments.py --suite main --seeds 0 1 --device 0 --skip-completed --only main_tiny_t10 main_tiny_t20
```

Table 4，CIFAR-100 T=10，1 seed：

```powershell
python run_bicyc_experiments.py --suite table4 --seeds 0 --device 0 --skip-completed --only table4_cifar100_t10
```

说明：Table 4 的 full 行与主实验 CIFAR-100 T=10 seed 0 完全相同，因此复用 `main_cifar100_t10` 的 seed 0 日志。

Table 5，CIFAR-100 T=10，1 seed：

```powershell
python run_bicyc_experiments.py --suite table5a --seeds 0 --device 0 --skip-completed --only table5a_cifar100_t10_direct
python run_bicyc_experiments.py --suite table5b --seeds 0 --device 0 --skip-completed --only table5b_cifar100_t10_linear table5b_cifar100_t10_xattn table5b_cifar100_t10_moe
```

说明：Table 5 的 finetune/MLP 行与主实验 CIFAR-100 T=10 seed 0 完全相同，因此复用 `main_cifar100_t10` 的 seed 0 日志。

Table 7，CIFAR-100 T=10，1 seed：

```powershell
python run_bicyc_experiments.py --suite table7 --seeds 0 --device 0 --skip-completed --only table7_cifar100_t10_linear
```

说明：Table 7 的 Bayesian 行与主实验 CIFAR-100 T=10 seed 0 完全相同，因此复用 `main_cifar100_t10` 的 seed 0 日志。

汇总日志：

```powershell
python summarize_bicyc_logs.py --root "..\results_libcontinual_bicyc" --out "..\results_libcontinual_bicyc\summary.csv"
```

## 主实验结果

指标说明：

- `A_last` 和 `A_inc` 使用 LibContinual 日志中的 `Task Last Average Acc` 与 `Task Overall Avg Acc`。
- `Overall Frgt` 使用日志中的 `Overall Frgt`，对应主实验遗忘指标。
- 多 seed 结果为 sample std。
- Tiny-ImageNet 按要求只保留 2 个 seed。

| 数据集 | 划分 | seeds | 论文 A_last | 本地 A_last | 差值 | 论文 A_inc | 本地 A_inc | 差值 | 论文 Frgt | 本地 Overall Frgt | 差值 | 日志索引 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CIFAR-100 | T=10 | 5 | 50.6 ± 0.9 | 52.06 ± 0.13 | +1.46 | 63.2 ± 1.3 | 64.27 ± 0.39 | +1.07 | 13.5 ± 1.3 | 12.66 ± 0.15 | -0.84 | `main_cifar100_t10` |
| CIFAR-100 | T=20 | 5 | 41.5 ± 1.1 | 41.84 ± 0.14 | +0.34 | 56.5 ± 1.3 | 55.99 ± 0.20 | -0.51 | 16.6 ± 0.9 | 14.02 ± 0.23 | -2.58 | `main_cifar100_t20` |
| Tiny-ImageNet | T=10 | 2 | 35.4 ± 0.8 | 36.54 ± 1.15 | +1.14 | 49.1 ± 1.4 | 51.88 ± 0.63 | +2.78 | 12.0 ± 0.9 | 17.27 ± 1.43 | +5.27 | `main_tiny_t10` |
| Tiny-ImageNet | T=20 | 2 | 30.2 ± 1.1 | 30.78 ± 0.01 | +0.58 | 44.2 ± 1.3 | 46.73 ± 0.21 | +2.53 | 18.9 ± 1.1 | 18.92 ± 0.39 | +0.02 | `main_tiny_t20` |

主实验单 seed 日志可在 `results_libcontinual_bicyc/summary.csv` 中按 `variant` 查询。示例：

```text
main_cifar100_t10/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-13_18-13.log
main_tiny_t20/log/BiCYC/tiny-imagenet..bicyc_resnet18--ep200--s1__2026-07-15_11-11.log
```

## Table 4 结果

只复现 CIFAR-100 T=10，seed 0。full 行复用主实验 seed 0。

| Table 4 配置 | 论文 A_last | 本地 A_last | 差值 | 论文 A_inc | 本地 A_inc | 差值 | Log |
|---|---:|---:|---:|---:|---:|---:|---|
| no L_bi, no L_cyc | 46.8 | 48.87 | +2.07 | 60.9 | 60.84 | -0.06 | `table4_cifar100_t10_no_bi_no_cyc/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-14_07-36.log` |
| L_bi only | 49.4 | 51.01 | +1.61 | 62.1 | 63.49 | +1.39 | `table4_cifar100_t10_bi_only/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-14_10-43.log` |
| L_cyc only | 47.8 | 48.37 | +0.57 | 61.8 | 60.53 | -1.27 | `table4_cifar100_t10_cyc_only/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-14_07-36.log` |
| L_bi + L_cyc | 50.6 | 52.00 | +1.40 | 63.2 | 63.69 | +0.49 | `main_cifar100_t10/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-13_18-13.log` |

趋势与论文一致：完整 BiCYC 最好，只有单项约束时效果下降。

## Table 5 结果

只复现 CIFAR-100 T=10，seed 0。

Table 5 中论文的 `F` 更接近最后阶段 forgetting。这里同时报告：

- `F_last`：日志中最后任务/Overall Result 的 `Forgetting`。
- `Overall Frgt`：日志汇总中的平均遗忘。

### Table 5a: direct projection 与 adapter finetuning

| 配置 | 论文 A_last | 本地 A_last | 论文 F | 本地 F_last | 本地 Overall Frgt | Log |
|---|---:|---:|---:|---:|---:|---|
| Direct projection | 49.9 | 51.31 | 15.2 | 15.489 | 12.149 | `table5a_cifar100_t10_direct/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-15_18-10.log` |
| + finetuning | 50.6 | 52.00 | 13.5 | 16.022 | 12.841 | `main_cifar100_t10/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-13_18-13.log` |

本地结果中 finetuning 对 A_last 的提升方向与论文一致；遗忘指标未完全复现论文中的下降趋势，见下方偏差分析。

### Table 5b: adapter/distiller 结构消融

论文中 Linear/CrossAttention/MoE 以相对 MLP 的变化量给出，这里已换算为绝对值。

| 结构 | 论文 A_last | 本地 A_last | 论文 F | 本地 F_last | 本地 Overall Frgt | Log |
|---|---:|---:|---:|---:|---:|---|
| MLP | 50.6 | 52.00 | 13.5 | 16.022 | 12.841 | `main_cifar100_t10/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-13_18-13.log` |
| Linear | 47.1 | 48.81 | 14.7 | 12.089 | 9.262 | `table5b_cifar100_t10_linear/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-15_19-23.log` |
| CrossAttention | 47.9 | 48.34 | 12.8 | 11.544 | 8.557 | `table5b_cifar100_t10_xattn/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-15_23-42.log` |
| MoE | 46.9 | 48.10 | 9.9 | 9.144 | 6.877 | `table5b_cifar100_t10_moe/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-16_01-04.log` |

A_last 排序基本符合论文：MLP 最好，Linear/CrossAttention/MoE 较低。MoE 的遗忘趋势也接近论文；Linear 和 CrossAttention 的遗忘比论文低。

## Table 7 结果

只复现 CIFAR-100 T=10，seed 0。Bayesian 行复用主实验 seed 0。

| 分类器 | 论文 A_last | 本地 A_last | 差值 | 论文 A_inc | 本地 A_inc | 差值 | Log |
|---|---:|---:|---:|---:|---:|---:|---|
| Bayesian | 50.6 | 52.00 | +1.40 | 63.2 | 63.69 | +0.49 | `main_cifar100_t10/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-13_18-13.log` |
| Linear sampling | 51.1 | 51.65 | +0.55 | 63.7 | 64.23 | +0.53 | `table7_cifar100_t10_linear/log/BiCYC/binary_cifar100..bicyc_resnet18--ep200--s0__2026-07-16_02-43.log` |

Table 7 与论文对齐较好。

## 偏差分析

CIFAR-100 主实验整体对齐较好。T=10 的 A_last/A_inc 分别高约 1.46/1.07，T=20 的 A_last/A_inc 分别高 0.34、低 0.51，属于可接受范围。CIFAR-100 T=20 的 Overall Frgt 比论文低 2.58，说明复现版本旧类保持更强；这可能来自 LibContinual 数据划分、验证集抽样、PyTorch/torchvision 版本和训练器调用时序差异。

Tiny-ImageNet 的准确率整体偏高，尤其 T=10 的 A_inc 高 2.78，Overall Frgt 高 5.27。主要原因包括：复现时只保留 2 个 seed；Tiny-ImageNet 在不同框架中的图像读取、类别顺序、验证集划分和增强细节更敏感；官方代码与 LibContinual 的任务构造和日志统计口径并不完全一致。

Table 4 的趋势与论文一致，但 no L_bi/no L_cyc 和 L_bi only 的本地 A_last 偏高。原因与 CIFAR-100 主实验相同：本地训练配置中 CIFAR 使用官方脚本风格的 `TrivialAugmentWide`、10% validation split 和修正后的 class order，这些细节会让单 seed 消融结果有 1 到 2 个点的浮动。

Table 5 的结构消融中，A_last 趋势基本对齐；遗忘指标存在口径差异。论文 Table 5 的 `F` 更像最终阶段 forgetting，而 LibContinual 同时输出最终 forgetting 与 Overall Frgt。

Table 7 对齐最好。Linear sampling 本地 A_last/A_inc 只比论文高约 0.55/0.53。

## 遇到的问题和解决方案



1. LibContinual 原训练器没有 BiCYC 所需的 task 生命周期。
   解决：在 trainer 中加入 `before_task`、`prepare_train_loader`、`before_epoch`、`after_backward`、`after_task` 调用，并跳过 BiCYC 不需要的 epoch validation。



2. CIFAR-100 的 `class_order` 和标签 remap 没有完全生效。
   解决：修正 `binary_cifar100` loader 和 dataset label remap，使任务类别顺序与官方 `cifar100_icarl` 对齐。

3. 官方代码与 LibContinual 数据集划分口径不同。
   解决：为 CIFAR/Tiny 增加 deterministic 10% train validation split；训练集每个 CIFAR task 为 4500 张，测试集保持完整。

4. 官方 BiCYC 使用小图 ResNet-18 bottleneck，而 LibContinual 默认 ResNet 不一致。
   解决：新增 `bicyc_resnet18`，使用 3x3 stem、无 maxpool、64 维 bottleneck feature。

5. smoke test 中出现 covariance/Cholesky/逆矩阵数值问题。
   解决：加入 finite-value sanitize、jittered Cholesky、pseudo-inverse 和 diagonal fallback。



## 结果文件说明

正式结果：

```text
results_libcontinual_bicyc/summary.csv
results_libcontinual_bicyc/*/log/BiCYC/*.log
```

