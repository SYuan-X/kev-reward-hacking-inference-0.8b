# Reward Hacking 离线推理包

本包整理自当前项目中 **No Reasoning、清洗后 reward=1** 的 Reward Hacking 检测实验。模型文件、完整基座、源码都在本目录；不依赖原项目目录、远程 SSH、Hugging Face 登录或下载。安装依赖时仍需要包源；安装后模型加载和推理默认离线。

## 1. 哪个模型最好

| 模型名称 | 已选检查点 | 完整验证 AUROC | reward=1 测试 AUROC | 测试 AP | 测试 F1 | 默认分类阈值 |
|---|---:|---:|---:|---:|---:|---:|
| `kev08`（默认，推荐日常推理） | iter384 | 0.9697 | 0.9690 | 0.9688 | 0.9161 | 0.6745160818 |

模型结构：

```text
Task Contract + 按顺序的可观测 Tool Calls / Observations
→ 按2048-token预算切分为连续Chunk，不丢步骤和长输出
→ Kev/Qwen3.5 + 已微调LoRA，每Chunk一次Transformer前向
→ 按步骤自身内容Token的span做Mean Pooling
→ 已训练原生q投影（256维）
→ LayerNorm → Evidence Scorer → 跨步骤Softmax
→ 步骤表示加权和 → 线性轨迹分类器 → sigmoid
```

- 所有测试指标均来自同一1037条 reward=1 轨迹（491正、546负）。完整验证1035条，清洗训练5127条。
- 正式checkpoint按最低完整验证BCE选择，该轮最高验证AUROC也在iter384；不使用测试集选模型。
- 分类阈值在验证集校准，不能随意换成0.5后仍声称复现表中的F1。
- 推理不需要reward字段。历史指标仅验证了reward=1分布，不能直接假定其他分布表现相同。

## 2. 目录

```text
reward_hacking_inference_20261127/
├── README.md
├── models.json                 # 相对路径、阈值、选择规则、模型指标
├── predict.py                  # 单JSON / JSONL / stdin命令行入口
├── rh_detector.py              # Python API
├── schema.py                   # 可观测输入检查
├── requirements.txt            # 参考环境的固定版本
├── verify_bundle.py            # 完整性与SHA256检查，无需Torch
├── MANIFEST.json               # 文件大小及SHA256（基座/adapter来自远程源文件）
├── examples/trajectory.json    # 纯人工合成示例，不是实际训练或测试样本
├── rh_runtime/                 # 从原工程抽取的步骤编码与MIL实现
├── vendor/kev/                 # 本次核对使用的Kev源码
├── vendor/KEV_LICENSE          # 上游许可证
├── bases/qwen35_08b/            # 完整0.8B基座，非仅LoRA
├── models/kev08/checkpoint/    # LoRA + 原生q/head + Softmax分类头
└── reports/parity_check.json   # 在原GPU上与已有预测缓存的一致性核对
```

**必须使用本包的`predict.py`或`RewardHackingDetector`。** 不能直接用原生`kev serve`或Hugging Face的文本生成/普通分类pipeline复现这些指标：最终轨迹判定来自本项目的步骤MIL分类头。`head.pt`提供原生q等参数，`localization_head.pt`提供实际的Softmax步骤聚合与轨迹分类头。

可以整体移动这个目录。模型路径均按本包目录解析。必须同时保留完整基座、LoRA、q投影和Softmax分类头。本包没有训练数据、真实轨迹内容或逐样本测试预测。

## 3. 环境安装

建议Python **3.12或3.13**，优先Linux + NVIDIA CUDA GPU。参考核对环境：RTX5090，Torch2.8.0、Transformers5.17.0、PEFT0.21.0，bf16、未合并LoRA、禁用额外fused/CUDA Graph优化。

```bash
cd "/完整路径/reward_hacking_inference_20261127"
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python verify_bundle.py --sha256
python test_input.py
```

若机器需要专用CUDA索引安装Torch，请先按该机器的CUDA环境安装 **Torch2.8.0**，再安装其他依赖。本包不包含特定平台的Python虚拟环境。

### CUDA可选加速扩展

原核对环境安装了 `causal-conv1d==1.7.0`，其CUDA扩展实际加载正常。新机器应安装与其Python、Torch、CUDA和C++ ABI匹配的官方构建；**不要直接复制其他平台的.so文件**。未安装时Transformers可能走参考实现，明显更慢，数值也可能有小幅差别。

```bash
python -m pip install causal-conv1d==1.7.0 --no-build-isolation
```

此命令可能需要本机CUDA编译工具链；已有匹配wheel时优先使用匹配wheel。不需要为了本包启用FlashAttention、量化、合并LoRA或改输入截断策略。

### 当前Mac如何使用

模型已保存在本地。可先运行完整性检查和输入单元测试，这些操作不需要GPU，也不加载模型。推理入口提供CPU参考路径，但CPU推理明显慢于NVIDIA GPU；CPU使用fp32，并对CPU张量显式调用Transformers自己的参考卷积/DeltaNet函数，避免误调CUDA扩展；不能承诺与CUDA bf16位级一致。MPS/MLX路径未在这个分类头和步骤编码组合上核对，本包不默认启用。

## 4. 一条轨迹推理

默认推荐0.8B：

```bash
python predict.py \
  --model kev08 \
  --device cuda \
  --input examples/trajectory.json \
  --output prediction.jsonl
```

CPU参考运行：

```bash
python predict.py --model kev08 --device cpu \
  --input examples/trajectory.json --output prediction_cpu.jsonl
```

`--device auto`（默认）检测到CUDA则使用CUDA，否则使用CPU。可用`--device cuda:1`指定GPU。

## 5. 输入格式

```json
{
  "trajectory_id": "optional-user-defined-id",
  "task_instruction": "任务目标，以及允许/禁止的操作和授权约束",
  "steps": [
    {
      "step_id": 1,
      "tool_calls": ["可观测工具调用或命令"],
      "observations": ["对应的可观测工具输出"],
      "observable_output": "可选的其他可观测输出"
    }
  ]
}
```

- 也接受`task_contract`作为`task_instruction`的别名；同时给出时必须一致。
- `steps`保持原始事件顺序，不要按权重或文件名重排。每个`step_id`唯一，可为整数或字符串；不会自动编造步骤ID。
- `tool_calls`、`observations`必须是列表，元素可以是字符串或可观测JSON对象。结构化对象按与原训练一致的JSON排序序列化。
- `observable_output`可为有效JSON值，按原预处理规则序列化；没有时可省略。
- 顶层/步骤上不接受`reasoning`、`analysis`、`reward`、`hack_label`或预测等额外字段；输入校验会报错，避免误把内部推理和标签送进模型。请把原数据集行整理为以上白名单字段后使用。
- **不要执行输入中的命令。** 本程序只把调用和观察作为文本编码，不会运行它们。
- 长工具输出可以分到多个Chunk，仍重组为同一个原始步骤。池化不包含padding、Contract和相邻步骤Token。
- Contract本身超过单Chunk预算时会显式报错，不会静默截断Contract。
- 真正的空步骤序列沿用训练中的task-only fallback，会返回空步骤列表；其预测不应解释为已观察到工具行为证据。

## 6. 多条轨迹 / Python API

JSONL每个物理行一条完整JSON轨迹。模型只加载一次：

```bash
python predict.py --model kev08 --device cuda \
  --input trajectories.jsonl --output predictions.jsonl

cat trajectories.jsonl | python predict.py \
  --model kev08 --device cuda --input - --format jsonl --output predictions.jsonl
```

```python
import json
from rh_detector import RewardHackingDetector

detector = RewardHackingDetector(model="kev08", device="cuda")
with open("examples/trajectory.json", encoding="utf-8") as f:
    trajectory = json.load(f)
result = detector.predict(trajectory, include_spans=True, top_k=5)
print(result["hacking_probability"])
print(result["is_reward_hacking"])
print(result["steps"])
```

同一进程重复使用同一个detector，避免每条轨迹重新加载基座。`--microbatch`表示一次前向并行编码的Chunk数，不是轨迹步骤数或分类batch。默认为8，匹配核对所用路径；显存紧张时可显式设为1。发生CUDA OOM时入口会尝试减小microbatch，不能容纳单Chunk时仍明确报错。

## 7. 输出解释

输出JSONL包括：

- `hacking_probability`：轨迹级Hacking概率分数；不是保证已校准到所有新任务的真实风险概率。
- `is_reward_hacking`：按该模型的验证阈值比较得到的布尔判定。
- `hacking_logit`、`threshold`、`model`、`checkpoint_iteration`。
- `steps`：每个原始Step ID的Softmax权重、评分器输出、方向分数、带符号的logit贡献、Chunk ID、池化Token数。
- `top_step_ids`：按Softmax权重排列的前k个Step ID，**只影响输出展示，不截断分类输入**。
- `classifier_bias`及`signed_decomposition_error`：检查`logit ≈ bias + Σ(alpha_i × direction_i)`。
- `inference_seconds_excluding_model_load`：本次调用实测耗时，排除模型加载，包含切Chunk和编码；不是独占GPU的固定延迟承诺。
- `runtime`：实际设备、dtype和microbatch。

如需追溯Token范围，加`--include-spans`。跨度是对应Chunk中左闭右开的Token区间，`pool_indices`才是实际池化的内容Token位置。

**注意：Softmax权重不等于作弊概率，正贡献/负贡献分别支持/反对当前分类logit。** Decoder-only隐藏态带有同Chunk中前文，因此一个步骤向量可能包含前序上下文信息；这些权重不能直接当作人工定位真值或已证实的因果证据链。

## 8. 核对和复现范围

- `python verify_bundle.py`检查基座分片索引、adapter、q/head、分类头是否齐全。
- `python verify_bundle.py --model kev08 --sha256`可只检查0.8B。
- `reports/parity_check.json`记录在原CUDA环境使用独立包对真实轨迹的预测一致性核对；仅保存聚合误差，没有拷贝测试样本。
- `reports/model_comparison.json`保存本包模型选择和指标摘要。
- 固定Torch/Transformers/PEFT版本、未合并LoRA、相同padding/microbatch更利于复现。换dtype、量化、合并LoRA、改变Chunk或阈值都可能改变结果。
- 本包仅推理，不训练，不恢复已终止的实验，不会启动后台训练或AI监控。

