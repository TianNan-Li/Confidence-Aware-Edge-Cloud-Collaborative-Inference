# Edge-Cloud Complete Experiment

这是一个围绕 `edge_cloud_collaborative.py` 建立的完整论文实验工程。原始实验代码已复制到本文件夹的 `src/` 下，后续实验只需要管理这一个文件夹。

设计原则：

1. `src/` 内包含从原项目复制来的 `edge_cloud_collaborative.py` 及其必要代码依赖。
2. 通过配置文件统一管理数据集、模型路径和实验矩阵。
3. 每个实验独立保存命令、日志、JSON 结果和元信息。
4. 支持主实验、阈值扫描、消融实验、网络敏感性、云端调用率预算和流水线实验。
5. 最终自动汇总为 CSV 和 Markdown 表格，便于直接写论文。

## 目录结构

```text
edge_cloud_complete_experiment/
  configs/
    datasets.json              # 数据集和模型路径
    experiment_matrix.json     # 完整实验矩阵
  src/
    edge_cloud_collaborative.py # 协同推理主代码副本
    project.py                  # 模型创建与训练相关依赖
    model/ helper/ distiller_zoo/
  outputs/                     # 实验输出目录
  scripts/
    run_experiment.py          # 统一实验运行器
    collect_results.py         # 汇总 JSON 为 CSV
    make_paper_tables.py       # 生成 Markdown 论文表格
  tables/
    paper_table_template.md    # 论文表格模板
  notes/
    experiment_log.md          # 实验记录
```

## 快速开始

从实验总文件夹所在的工作区根目录运行即可：

```powershell
cd D:\轻量化
```

快速检查 Link11 是否能跑通：

```powershell
python .\edge_cloud_complete_experiment\scripts\run_experiment.py --suite smoke
```

跑主实验：

```powershell
python .\edge_cloud_complete_experiment\scripts\run_experiment.py --suite main
```

跑消融实验：

```powershell
python .\edge_cloud_complete_experiment\scripts\run_experiment.py --suite ablation
```

汇总结果：

```powershell
python .\edge_cloud_complete_experiment\scripts\collect_results.py
python .\edge_cloud_complete_experiment\scripts\make_paper_tables.py
```

## 常用参数

只打印命令，不真正运行：

```powershell
python ..\edge_cloud_complete_experiment\scripts\run_experiment.py --suite main --dry-run
```

只跑某个数据集：

```powershell
python ..\edge_cloud_complete_experiment\scripts\run_experiment.py --suite ablation --dataset link11
```

覆盖已有实验重新运行：

```powershell
python ..\edge_cloud_complete_experiment\scripts\run_experiment.py --suite main --rerun
```

限制最多运行几个实验：

```powershell
python ..\edge_cloud_complete_experiment\scripts\run_experiment.py --suite all --max-experiments 3
```

## 需要你确认的地方

`configs/datasets.json` 中 RML2016 和 Link11 已使用当前工作区中找到的数据与模型路径。模型权重和数据文件体积较大，没有复制进本文件夹，而是通过绝对路径引用。Radar 数据文件当前没有在工作区中找到，因此默认 `enabled=false`。如果你有 Radar 数据，把路径填进去并改成 `enabled=true` 即可。
