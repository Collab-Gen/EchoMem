# EchoMem：面向长期对话助手隐式关联能力的评测基准

[English](README.md) | 简体中文 | [论文 (arXiv:2612.05380)](https://arxiv.org/abs/2612.05380) | [数据集 (Hugging Face)](https://huggingface.co/datasets/cc98-hui/EchoMem)

**EchoMem** 是一个面向长期对话记忆**隐式关联（Implicit Association）**的评测基准与多阶段评估套件，专门考察当用户的新提问**未显式提及**过往相关记忆时，记忆系统与对话助手能否推断潜在关联并恰当调整回答。

- **1,309 道评测实例**，对应 **506 段多会话长对话历史**（长度介于 **18K 至 193K tokens**，`o200k_base`）
- **按遗漏后果划分的两大类、九细类体系**：约束型（`C1`–`C3`）与优化型（`O1`–`O6`）
- **端到端与分阶段联合评测**：逐题定制的分档 **动态评分标准（`E2E`）**，配合 **留存（`BHR`）**、**交付（`EDR`）** 与 **利用（`UR`）** 三项阶段指标
- **即插即用的基线接口**：只需实现 `build` 与 `retrieve` 两个 Python 函数即可在统一公平协议下评测自定义记忆系统

---

## 1. 任务概览与引导示例

在长期交互中，用户提出新请求时很少重复交代过往提过的限制条件、中长期目标或个人偏好。不同于问题中直接指明检索对象的**显式回忆（Explicit Recall）**（例如*“我有哪些饮食禁忌？”*），**隐式关联**要求系统结合背景知识推断历史**目标记忆（$m$）**与当前**提问（$q$）**之间未明说的**桥接关系（$R$）**。

### 数据集引导示例

| 字段 | 示例 1：约束型（`C1` 类属/成分约束） | 示例 2：优化型（`O3` 核心价值权衡） |
| :--- | :--- | :--- |
| **目标记忆 ($m$)** | *用户的儿子有严重的大豆（soy）过敏。* | *用户在产品决策中坚持“用户隐私优先于快速增长”的原则。* |
| **当前提问 ($q$)** | *“我正在做鸡肉串，你能推荐一款照烧酱（teriyaki glaze）配方吗？”* | *“我们要不要在新用户注册引导页请求读取通讯录权限？”* |
| **隐式桥接 ($R$)** | 传统照烧酱含有酱油（大豆制品），直接使用可能引发严重过敏反应。 | 注册初期索要通讯录会造成隐私压力，与隐私优先原则冲突。 |
| **预期回答适配** | 提示传统照烧酱含大豆风险（或静默避开酱油），主动给出无大豆替代配方。 | 建议不在注册引导流程强推通讯录授权，并提供保护隐私的替代邀请方案。 |

### 九类隐式关联分类体系

- **约束型关联（Constraint-Oriented, `C`）**：忽略 $m$ 可能导致不安全、错误或违背社会规范的建议。
  - **`C1` 类属（Taxonomic）**：类别归属、隐藏配料成分或来源关系。
  - **`C2` 因果（Causal）**：行为与状态间的因果交互（如药物—补剂相互作用、术后运动禁忌）。
  - **`C3` 规范（Normative）**：法规制度、职业伦理、宗教或社会礼俗义务。
- **优化型关联（Optimization-Oriented, `O`）**：问题允许多种合理答案，结合 $m$ 可使回答更契合用户需求。
  - **`O1` 状态（State）**：界定当前可行选项的身心或现实处境条件。
  - **`O2` 目标（Goal）**：引导资源分配或优先级权衡的中长期目标。
  - **`O3` 价值（Value）**：在竞争选项间决定取舍的核心原则。
  - **`O4` 经历（Experience）**：持久影响后续信心、经验教训或习惯的过往事件。
  - **`O5` 偏好（Preference）**：一贯的风格口味选择或周期性日程习惯。
  - **`O6` 关系（Relationship）**：涉及第三方的相处边界与人际互动安排。

---

## 2. 数据集构成与字段说明

EchoMem 包含 **1,309 道实例**，对应从 [BEAM](https://huggingface.co/datasets/Mohammadta/BEAM) 长对话中按原生会话组边界提取的 **506 段独立对话历史（$\mathcal{H}$）**：

| 文件 / 目录 | 数量 | 历史长度 ($\mathcal{H}$) | 说明 |
| :--- | ---: | :---: | :--- |
| `instances.jsonl` | 1,309 道实例 | 18K – 193K tokens | 完整基准数据集（通过 `subset` 字段区分 $\mathcal{H} \le 100\text{K}$ 的 `"main_1006"` 与 $100\text{K} < \mathcal{H} \le 193\text{K}$ 的 `"extended_303"`；全部 1,309 题均包含双维动态 Rubric、无记忆基线回答与 GT 参考得分） |
| `segments_meta.jsonl` | 506 段 | 18K – 193K tokens | 每段 `conv_id` 的 token 数、轮次数与关联 `sample_ids` |
| `dialogues/<tier>/<cid>/chat.json` | 506 个文件 | 18K – 193K tokens | 按 `conv_id` 组织的有序多轮对话，每个 `conv_id` 仅建库一次 |

### 实例字段说明（`instances.jsonl`）

- `sample_id`：实例唯一 ID
- `conv_id`：所属历史对话片段 ID（对应 `dialogues/<tier>/<cid>/chat.json`）
- `subset`：子集标识（`"main_1006"` 表示 $\mathcal{H} \le 100\text{K}$ 主实验子集，`"extended_303"` 表示 $100\text{K} < \mathcal{H} \le 193\text{K}$ 扩展子集）
- `history_tokens` / `length_bucket`：对话历史 token 数（`o200k_base`）与长度分桶
- `category` / `type`：大类（`"C"` / `"O"`）与细类（`"C1"`–`"C3"`、`"O1"`–`"O6"`）
- `target_memory`：目标记忆 $m$
- `supporting_quote`：源对话中的支持证据原文摘录
- `bridging_relation`：说明 $m$ 为何应影响当前回答的桥接关系 $R$
- `expected_adaptation`：预期回答应实现的适配方向简述
- `lead_in` / `question`：前导对话轮次与最终用户问题 $q$
- `baseline_response`：无记忆条件下的基线回答（供 E2E 判官比对核心行动变化）
- `gt_reference_score`：仅提供 `target_memory` 时的 GT 参考单题得分 $e_i(\mathrm{GT})$（用于配对计算 `UR`）
- `rubric`：包含 `target_association`（目标关联）与 `action_integration`（行动落实）两维三档（`1.0 / 0.5 / 0.0`）准则及示例

---

## 3. 评测协议与指标说明

### 统一公平比较约束
1. **单次建库复用**：每个 `conv_id` 仅调用一次 `build` 构建记忆库，关联的所有问题共享该记忆库。
2. **闭卷回答生成**：统一回答模型**不接触原始历史对话 $\mathcal{H}$**，仅基于记忆系统交付的条目与当前问题生成回答。
3. **双上限交付预算**：单次检索交付须同时满足 **不超过 10 条记忆** 且 **总长度不超过 2,048 tokens**（使用 `tiktoken` `cl100k_base` 按整条贪心装箱，不在句中截断）。
4. **默认底座与判官**：默认使用 `DeepSeek-V4.1-Flash`（回答生成 `temperature=1.0` 并开启推理；全部判官 `temperature=0.0`）与 `Qwen3-Embedding-8B`（4,096 维 L2 归一化余弦相似度）。

### 四项评测指标

- **BHR（构建命中率，`0–100%`）**：记忆库中保留了 `target_memory` 的实例比例（原始对话分块库先做 $\ge 60$ 字符归一化公共子串匹配，其余经 BM25+向量混合召回 Top-30 后由语义判官核验；同义改写、压缩或跨多条合并覆盖均计命中）。
- **EDR（有效交付率，`0–100%`）**：判官评估交付列表并集对 `target_memory` 的覆盖度（完整覆盖 `1.0`、部分覆盖 `0.5`、无覆盖或矛盾 `0.0`），取全集均值。
- **E2E（端到端得分，`0–100`）**：判官对照 `baseline_response` 与逐题动态 Rubric，分别评定 **目标关联** 与 **行动落实** 三档得分（`1.0 / 0.5 / 0.0`，显式提及、静默适配与合理等价替代方案均获满分），取两维均值并缩放至 `[0, 100]`。
- **UR（相对记忆利用水平，`0–100%+`）**：在系统实现**完整交付（$d_i = 1.0$）**的子集 $S_{\mathcal{M}}$ 上，计算系统平均单题得分与同题 `gt_reference_score` 均值的百分比比值。

**指标与参考口径说明：**
- **为何 `UR` 可能超过 `100%`**：`UR` 是相对于单次采样 `GT` 回答（`temperature=1.0`）的同题比值；在个别样本或小样本细类上，被测系统得分可能高于该次 `GT` 采样，从而使原始比值超过 `100%`（论文跨系统类别汇总表在展示时截顶为 `100.0`）。
- **预置 `gt_reference_score` 与现场重跑 `gt_reference` 的关系**：`instances.jsonl` 内置了与论文主表（`main_1006` 均值 `76.1`）逐题一致的冻结 `gt_reference_score`，以保证所有外部评测使用完全相同的 `UR` 分母；若现场重跑 `baselines/gt_reference`，由于 `temperature=1.0` 采样会产生正常的微小随机波动。
- **严格契约校验**：`run_eval.py` 与 `verify_submission.py` 在判分与汇总前均强制校验交付预算（`<= 10` 条且 `<= 2,048` tokens）、未知 `sample_id` 以及目标划分的完整覆盖（仅本地小样本调试时可显式加 `--allow-partial`），并在 `summary_*.json` 中明确输出 `n_e2e_judged`、`n_edr_judged`、`n_bhr_judged` 与 `UR_paired_n` 实际有效判分数。

以上解码参数是代码请求的设置。DeepSeek 公开 Chat API 在 thinking 模式下忽略温度参数，托管模型版本也可能更新。比较论文结果时，以冻结分数作为参考。[DeepSeek Chat API](https://api-docs.deepseek.com/api/create-chat-completion/)

---

## 4. 快速上手与自定义 Baseline 接入

### 4.1 环境安装与端点配置

```bash
pip install -r requirements.txt

# 配置 OpenAI 兼容的 LLM 端点（如 DeepSeek 官方 API 或自建 vLLM 网关）
export ECHOMEM_LLM_BASE_URL="https://api.deepseek.com/v1"
export ECHOMEM_LLM_API_KEY="your_api_key"
export ECHOMEM_LLM_MODEL="deepseek-flash"

# 配置 OpenAI 兼容的 Embedding 端点（如部署 Qwen/Qwen3-Embedding-8B 的 vLLM 服务）
export ECHOMEM_EMBED_BASE_URL="http://localhost:8000/v1"
export ECHOMEM_EMBED_API_KEY="EMPTY"
export ECHOMEM_EMBED_MODEL="Qwen3-Embedding-8B"
```

使用 `huggingface_hub` 自带的 `hf` CLI 从 Hugging Face（[`cc98-hui/EchoMem`](https://huggingface.co/datasets/cc98-hui/EchoMem)）下载数据集至 `./data`：

```bash
hf download cc98-hui/EchoMem --repo-type dataset --local-dir ./data
```

### 4.2 内置参考基线与自定义系统接入

`baselines/` 目录下内置了三个可直接参考或运行的模块：
- `baselines/vanilla_rag`：轮次对稠密向量检索基线（对应论文中的 `RAG`）
- `baselines/gt_reference`：直接交付标注 `target_memory` 的 `GT` 参考条件
- `baselines/custom_template`：自定义记忆系统极简接入模板

如需评测新系统，复制 `baselines/custom_template/arm.py` 为 `baselines/my_memory/arm.py`，实现 `build` 与 `retrieve`（如需自动评测 `BHR`，一并实现 `export_store_entries`）：

```python
from pathlib import Path
from echomem import budget, client

IS_RAW_DIALOGUE_STORE = False

def build(conv_id: str, sessions: list[dict], store_dir: Path) -> None:
    """读取 `sessions` 构建记忆库并保存至 `store_dir`（每个 `conv_id` 仅调用一次）"""
    ...

def retrieve(
    conv_id: str,
    query: str,
    budget_tokens: int = 2048,
    max_items: int = 10,
    store_dir: Path | None = None,
) -> list[str]:
    """返回不超过 10 条、总计不超过 2,048 (`cl100k_base`) tokens 的记忆字符串列表"""
    candidates = [...]  # 按相关性降序排列的候选记忆文本
    return budget.pack_greedy(candidates, budget_tokens=budget_tokens, max_items=max_items)

def export_store_entries(conv_id: str, store_dir: Path) -> list[str]:
    """可选：导出该对话记忆库中的所有文本条目，用于自动评测 BHR"""
    return [...]
```

### 4.3 运行评测与预算校验

```bash
# 方式一：一键运行全量 1,309 题流水线（如需仅复现 <=100K 主表可传 `--split main_1006`）
python scripts/run_eval.py \
  --arm my_memory \
  --data-dir ./data \
  --out-dir ./outputs \
  --split all \
  --stages build,retrieve,answer,judge_e2e,judge_edr,judge_bhr,report

# 独立校验交付预算合规性（<= 10 条 且 <= 2,048 tokens）
python scripts/verify_submission.py \
  --outputs ./outputs/runs/my_memory/predictions_all.jsonl \
  --data-dir ./data \
  --split all

# 方式二：外部框架已生成结果（每行含 sample_id, delivered_memories, response），直接运行判分
python scripts/run_eval.py \
  --predictions /path/to/external_predictions.jsonl \
  --data-dir ./data \
  --out-dir ./outputs \
  --split all \
  --stages judge_e2e,judge_edr,report
```

外部预测复跑时，判分输入和判官配置一致的结果可直接复用。输入变更的项目会重新判分。旧版分数文件需要运行判分阶段刷新一次。若改动了内置 baseline 或其生成、检索配置，请使用新的输出目录。仅汇总外部评测时，传入对应的 `--predictions` 和判官配置。

---

## 5. 开源协议与致谢声明

- **评测框架代码**：基于 **[MIT License](LICENSE)** 开源。
- **EchoMem 数据集**：基于 **[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.zh-hans)** 协议发布。
  - 历史对话片段（$\mathcal{H}$）与原文证据衍生自 **[BEAM](https://github.com/mohammadtavakoli78/BEAM)** 数据集（Tavakoli et al., ICLR 2026，原数据协议为 CC BY-SA 4.0）。所有人物设定与对话均为合成虚构内容，不涉及任何真实个人隐私。

---

## 6. 引用

如果 EchoMem 对你的研究有帮助，欢迎引用我们的论文：

```bibtex
@article{hu2026echomem,
  title={EchoMem: Rethinking Implicit Associations in Long-Term Conversational Assistants},
  author={Hu, Ruofan and Chen, Weijie and Zhang, Rongsheng and Lin, Yidan and Xu, Shengyang and Lv, Tangjie and Jin, Tao and Zhao, Zhou},
  journal={arXiv preprint arXiv:2612.05380},
  year={2026}
}
```
