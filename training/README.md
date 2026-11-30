# 0.8B Softmax 训练代码说明

这里保存的是服务器 E08 实验的训练脚本与共享源码快照，对应本仓库推理模型 models/kev08 的 R1_chunk_softmax 分支。训练代码从服务器只读复制；没有包含训练、验证、测试数据，真实轨迹，逐样本预测，运行日志，resume 或 checkpoint 快照。

## 对应设置

正式推理模型来自 E08_sharedlr_cosine500/runs/R1_chunk_softmax，检查点为 iter384。E08 同时比较 Entmax、Softmax、均匀平均三个独立分支；共享协议中的 Softmax 分支名为 R1_chunk_softmax。iter384 按验证集 BCE 选择，不是训练初始化权重。

| 设置 | 值 |
|---|---|
| 基座 | Qwen3.5-0.8B-Base；Kev backbone 原始参数冻结 |
| 可训练部分 | LoRA、Kev 原生 q 投影、MIL/轨迹分类头 |
| 步骤表示 | 2048 token 无损 Chunk；按步骤内容 token 做 Mean Pooling |
| 分支聚合 | 跨步骤 Softmax 权重、加权汇总和轨迹分类 |
| 数据 | reward=1；训练 5127、验证 1035、历史测试 1037；No Reasoning，Reward 不输入模型 |
| 优化 | AdamW；LoRA/q/MIL 共用一个参数组和一个余弦学习率；1e-4 到 1e-6，500 次更新 |
| batch | 有效 batch 48；物理 Chunk microbatch 16，使用 gradient replay |
| 验证/选模 | 固定 16 条验证子集每 iter 只用于诊断曲线；完整验证在 iter128、256、384、500；按验证 BCE 选模，阈值只用验证集校准 |
| 其他 | seed 20261102；weight decay 0.01；梯度裁剪 1.0；BCE；训练时基座冻结 |

正式推理 checkpoint 的测试表现见仓库根目录 README。测试集只作最终评估，不能用于选择 checkpoint 或调阈值。

## 文件

- upstream/experiments/E08_sharedlr_cosine500/：训练 worker、队列、协议、LR、checkpoint 保存、验证、最终评估与报告脚本。
- upstream/src/：Chunk Encoder、MIL、LoRA 反向传播/gradient replay、checkpoint 保存和公共函数。
- SOURCE_MANIFEST.json：复制文件的 SHA256 与大小。

这些是源码快照，不是自含训练项目。原训练脚本按 Kev 项目布局定位 src、data、原始初始化 checkpoint 和服务器虚拟环境。本仓库不包含训练数据或原始初始化 checkpoint。迁移到新机器前，需要在隔离的 Kev 项目副本中恢复相同目录结构，并核对 split、初始化权重与环境版本。

## 服务器现有 E08 的复现命令

服务器原项目根目录是 /home/xsy/Research/kev/blackbox_kev08，原训练环境是 /home/xsy/Research/kev/.venv。原命令会运行 E08 的三条分支并写入实验目录；不要直接在原实验目录重跑，以免覆盖状态和输出。先建立独立工作副本，保留只读数据和原始初始化 checkpoint，再运行：

    cd /home/xsy/Research/kev/blackbox_kev08
    /home/xsy/Research/kev/.venv/bin/python experiments/E08_sharedlr_cosine500/audit.py
    /home/xsy/Research/kev/.venv/bin/python experiments/E08_sharedlr_cosine500/smoke.py
    nohup /home/xsy/Research/kev/.venv/bin/python experiments/E08_sharedlr_cosine500/run_queue.py > experiments/E08_sharedlr_cosine500/queue.log 2>&1 < /dev/null &

audit.py 会读取三个 split，并生成含 trajectory ID 和标签的选择清单。源码包没有这些数据或输出；若不需要该审计清单，应检查是否要在副本中运行审计脚本。smoke.py 会核对 split 行数，并用两条训练样本做梯度冒烟检查。run_queue.py 会调度 Entmax、Softmax、Mean 三个 worker，最多并发三个；最终测试在所有分支完成后才执行。

若只重训 Softmax，应在新的实验副本中将 protocol.json 的 arms 配置改为仅 R1_chunk_softmax，并为副本指定全新输出目录。检查所有路径都指向副本后，再运行审计、冒烟检查和 worker。不要用 iter384 推理 checkpoint 初始化重训；协议规定从原始发布 LoRA/q 和新初始化 MIL 开始。

## 训练输入条件

源码快照不会自行下载模型或数据。服务器复现至少需要：

1. 相同版本的 Kev/Qwen 源码和依赖环境。
2. 原始发布 Kev-0.8B LoRA/q 初始化 checkpoint，以及兼容的 Qwen3.5-0.8B 基座。
3. 预处理后的 data/train.jsonl、data/val.jsonl、data/test.jsonl，且 split、标签与原实验一致。
4. 匹配的 Python、PyTorch/CUDA、Transformers、PEFT、causal-conv1d 环境及足够的 GPU 显存。

训练数据与原始初始化 checkpoint 没有上传。不可用其他 split 或当前推理 checkpoint 替代后仍声称复现了原实验。
