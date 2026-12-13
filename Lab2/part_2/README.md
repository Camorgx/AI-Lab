# 莎士比亚文本生成

这个实验用字符级 Transformer 续写[莎士比亚剧本](data/input.txt)。在 [2023 年课程版本](https://github.com/Camorgx/AI-Lab/tree/5200b23858adabd1b6ed31994462bd33006a6635/Lab2/part_2)的基础上，重做了因果注意力和多头拼接，生成时只使用最近 256 个真实字符。训练支持保存检查点和断点续训。

## 实验结果

在相同的 3,200 个验证窗口上，宽度 128 的模型训练 20,000 步后，字符级交叉熵为 **1.6646**，困惑度为 **5.28**。同样训练步数下，宽度 64 的模型分别为 1.8104 和 6.11。

| 模型宽度 | 10,000 步 | 15,000 步 | 20,000 步 |
| --- | ---: | ---: | ---: |
| 64 | 1.9404 | 1.8646 | 1.8104 |
| 128 | 1.7786 | 1.7082 | 1.6646 |

表中数值为每字符交叉熵，单位为 nat。图中曲线来自训练过程中每 200 步的抽样验证，圆点对应表中的固定窗口评估。训练种子为 2023，验证窗口种子为 20261209。

![两种模型宽度的验证损失与固定窗口评估结果](output/improvement/validation_comparison.png)

[三段续写](output/improvement/report_samples_width128_20000.txt)展示了模型学到的分行和角色标签，但对话仍常常缺乏连贯性。盲评给每个检查点各选了 6 段续写，按 0 到 2 分评分。宽度 128、20,000 步的模型在上下句承接上平均为 0.67 分，4 段可以判定角色切换的样本在话题承接上都得了 0 分。样本量较小，评分仅供描述。

- [自动评估汇总](output/improvement/metrics.csv)和[逐次生成记录](output/improvement/evaluations/)覆盖 6 个开头和 4 个采样种子。词汇覆盖率和重复四元组比例都使用每段续写的前 200 个字符。表中的 `previous_cpu` 是重做后在 CPU 上训练的 10,000 步基线。
- [盲评样本](output/improvement/blind_samples.txt)使用 3 个验证集开头、2 个种子和 6 个检查点，温度为 0.8，每段续写 400 个字符。可对照[评分](output/improvement/blind_ratings.csv)、[编号对应表](output/improvement/blind_key.csv)和[分组汇总](output/improvement/blind_summary.csv)检查结果。

## 环境与测试

从仓库根目录执行以下命令。锁文件使用 Python 3.12、PyTorch 2.11.0 的 CUDA 13.0 构建和中科大 PyPI 镜像。测试可以在 CPU 上运行，无需训练好的模型。

```bash
cd Lab2/part_2
uv sync --locked
uv run --locked python -m unittest discover -s src -v
```

测试覆盖因果性、注意力掩码、滑动上下文、采样和断点续训，也会在临时目录下用已保存的评估记录与评分重建表格和样本。

## 训练与生成

以下命令均在 `Lab2/part_2` 下执行。权重和优化器状态只保存在本地。重新训练和评估会写入 `output/`，同名文件会被覆盖。

```bash
# CPU 基线与原实验报告中的三个开头
uv run python src/train.py --device cpu --steps 10000
uv run python src/plot_loss.py
uv run python src/predict.py --device cpu --report --temperature 1

# 两种宽度共享相同的训练批次序列
for width in 64 128; do
    uv run python src/train.py --device cuda --width "$width" --steps 20000 \
        --checkpoint-at 10000 15000 20000 --output-dir "output/improvement/width$width"
done

# 读取指定检查点续写
printf 'To be, or not to be\n' | uv run python src/predict.py --device cpu \
    --checkpoint output/improvement/width128/step_20000.pt --temperature 0.8
```

没有可用 GPU 时可以将 `--device cuda` 改为 `--device cpu`。从检查点续训时，保持宽度和种子等配置一致，在训练命令中加入对应的 `--resume` 路径。不同硬件上的训练结果可能有差异。

## 比较检查点

```bash
uv run python src/compare_generation.py evaluate output/model_10000.pth --temperature 0.65 0.8 1
uv run python src/compare_generation.py evaluate output/improvement/width64/step_*.pt
uv run python src/compare_generation.py evaluate \
    output/improvement/width128/step_10000.pt output/improvement/width128/step_15000.pt
uv run python src/compare_generation.py evaluate \
    output/improvement/width128/step_20000.pt --temperature 0.65 0.8 1
uv run python src/compare_generation.py blind
uv run python src/compare_generation.py examples --width 128 --step 20000
```

`blind` 会汇总指标，并沿用已有的 `blind_key.csv` 编排样本。原评分只对应仓库中保存的续写。若重新生成的文本发生变化，请先对新样本重新评分并更新 `blind_ratings.csv`，再运行 `uv run python src/compare_generation.py summarize` 汇总评分和绘图。
