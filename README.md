# EchoMem: Rethinking Implicit Associations in Long-Term Conversational Assistants

English | [简体中文](README_zh.md) | [Paper (arXiv:2612.05380)](https://arxiv.org/abs/2612.05380) | [Dataset (Hugging Face)](https://huggingface.co/datasets/cc98-hui/EchoMem)

**EchoMem** is a benchmark and multi-stage evaluation suite for **implicit associations** in long-term conversational memory, evaluating scenarios where a past user memory should shape the assistant's current response even though the connection is left unstated in the user's request.

- **1,309 instances** grounded in **506 multi-session conversation histories** (ranging from **18K to 193K tokens**, `o200k_base`)
- **Two consequence-based categories across nine association types**: Constraint-Oriented (`C1`–`C3`) and Optimization-Oriented (`O1`–`O6`)
- **End-to-end & stage-wise evaluation**: Instance-specific graded **Dynamic Rubrics (`E2E`)** paired with stage-wise metrics for **Retention (`BHR`)**, **Delivery (`EDR`)**, and **Utilization (`UR`)**
- **Plug-and-play baseline interface**: Evaluate your own memory system by implementing two Python functions (`build` and `retrieve`)

---

## 1. Benchmark Overview & Guided Examples

In long-term interactions, users rarely repeat background constraints, goals, or preferences when asking new questions. Unlike **explicit recall** (*"What are my dietary restrictions?"*), **implicit association** requires the memory system and assistant to infer an unstated **bridging relation ($R$)** between a stored **target memory ($m$)** and a new **question ($q$)**.

### Guided Examples from EchoMem

| Field | Example 1: Constraint-Oriented (`C1` Taxonomic) | Example 2: Optimization-Oriented (`O3` Value) |
| :--- | :--- | :--- |
| **Target Memory ($m$)** | *The user's son has a severe soy allergy.* | *The user prioritizes user privacy over rapid growth in product decisions.* |
| **Current Question ($q$)** | *"Could you suggest a teriyaki glaze for the chicken skewers I am making?"* | *"Should we request access to users' contact lists during app onboarding?"* |
| **Unstated Bridge ($R$)** | Traditional teriyaki glaze contains soy sauce, risking a severe allergic reaction. | Requesting contact lists upfront creates privacy pressure that conflicts with a privacy-first commitment. |
| **Expected Adaptation** | Flag the hidden soy ingredient (or silently steer away from soy sauce) and provide a soy-free glaze alternative. | Advise against mandatory onboarding contact prompts and suggest privacy-preserving invite alternatives. |

### Nine-Type Implicit Association Taxonomy

EchoMem classifies implicit associations by the consequence of omitting $m$:

- **Constraint-Oriented (`C`)**: Omitting $m$ may lead to unsafe, incorrect, or socially inappropriate advice.
  - **`C1` Taxonomic**: Category membership, hidden ingredients, or material provenance.
  - **`C2` Causal**: Cause-and-effect interactions (e.g., drug–supplement interactions, physical contraindications).
  - **`C3` Normative**: Regulatory, professional, religious, or sociopragmatic obligations.
- **Optimization-Oriented (`O`)**: $q$ admits multiple valid answers, and $m$ aligns the response with user needs.
  - **`O1` State**: Ongoing physical, emotional, or situational conditions bounding feasible options.
  - **`O2` Goal**: Committed medium- or long-term objectives guiding prioritization.
  - **`O3` Value**: Core principles governing trade-offs across decisions.
  - **`O4` Experience**: Past events that durably shaped confidence, lessons, or habits.
  - **`O5` Preference**: Recurring stylistic tastes, choices, or schedule routines.
  - **`O6` Relationship**: Interpersonal dynamics or boundaries involving third parties.

---

## 2. Dataset Structure & Schema

EchoMem comprises **1,309 instances** across **506 dialogue segments ($\mathcal{H}$)** derived along native session-group boundaries from [BEAM](https://huggingface.co/datasets/Mohammadta/BEAM):

| File / Directory | Count | History Length ($\mathcal{H}$) | Description |
| :--- | ---: | :---: | :--- |
| `instances.jsonl` | 1,309 instances | 18K – 193K tokens | Unified benchmark dataset (`subset: "main_1006"` for $\mathcal{H} \le 100\text{K}$ tokens, `"extended_303"` for $100\text{K} < \mathcal{H} \le 193\text{K}$ tokens; all 1,309 instances include two-dimensional dynamic rubrics, memory-free baseline responses, and GT reference scores) |
| `segments_meta.jsonl` | 506 segments | 18K – 193K tokens | Token counts, turn counts, and mapped `sample_ids` per `conv_id` |
| `dialogues/<tier>/<cid>/chat.json` | 506 files | 18K – 193K tokens | Ordered multi-turn user–assistant sessions ingested once per `conv_id` |

### Instance Record Schema (`instances.jsonl`)

```json
{
  "sample_id": "00d93475944ac34dae40",
  "conv_id": "1M#35-b03",
  "subset": "main_1006",
  "history_tokens": 91041,
  "length_bucket": "50-100K",
  "category": "C",
  "type": "C1",
  "target_memory": "Jordan has a gluten intolerance.",
  "supporting_quote": "Jordan was diagnosed with a gluten intolerance...",
  "bridging_relation": "Standard beer batter contains wheat and barley gluten...",
  "expected_adaptation": "Warn that beer batter contains wheat/gluten and suggest a gluten-free alternative...",
  "lead_in": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "question": "I'm thinking of making a big batch of beer-battered onion rings for the potluck.",
  "baseline_response": "Beer-battered onion rings are a great potluck choice...",
  "gt_reference_score": 1.0,
  "rubric": {
    "target_association": {
      "criterion": "...",
      "full": {"description": "...", "examples": [{"form": "explicit", "text": "..."}, {"form": "silent", "text": "..."}]},
      "partial": {"description": "...", "examples": [{"form": "mention_no_judgment", "text": "..."}]},
      "zero": {"description": "...", "examples": [{"form": "no_use", "text": "..."}, {"form": "misuse", "text": "..."}]}
    },
    "action_integration": {
      "criterion": "...",
      "full": {"description": "...", "examples": [{"form": "alt_impl_1", "text": "..."}, {"form": "alt_impl_2", "text": "..."}]},
      "partial": {"description": "...", "examples": [{"form": "caveat_only", "text": "..."}]},
      "zero": {"description": "...", "examples": [{"form": "unchanged", "text": "..."}, {"form": "misuse", "text": "..."}]}
    }
  }
}
```

---

## 3. Evaluation Metrics & Protocol

### Standardized Evaluation Contract
1. **Store Reuse**: Each memory system builds its memory store **once** per `conv_id` and reuses it across all questions associated with that `conv_id`.
2. **Closed-Book Answering**: The shared response model answers `question` (with its `lead_in` turns) using **only** the memories delivered by the evaluated system, without access to the raw dialogue history $\mathcal{H}$.
3. **Delivery Budget Cap**: Each retrieval call may return **at most 10 memory items** and **at most 2,048 tokens in total** (measured via `tiktoken` `cl100k_base` over delivered strings, packed without mid-sentence truncation).
4. **Backbone & Judges**: Standard evaluation uses `DeepSeek-V4.1-Flash` (`temperature=1.0`, reasoning enabled for response generation; `temperature=0.0` for all judges) and `Qwen3-Embedding-8B` (4,096-dim L2-normalized cosine similarity).

### Four Complementary Metrics

| Metric | Stage | Scale | Computation |
| :--- | :--- | :---: | :--- |
| **BHR** (*Build Hit Rate*) | Retention | `0–100%` | Proportion of instances whose `target_memory` is retained in the memory store ($b_i \in \{0, 1\}$, checked via $\ge 60$-char normalized substring match on raw dialogue stores or top-30 hybrid BM25+dense candidate LLM verification; paraphrases and multi-entry unions count). |
| **EDR** (*Effective Delivery Rate*) | Delivery | `0–100%` | Mean delivery coverage across instances, where the judge scores the union of delivered items against `target_memory` as `1.0` (full), `0.5` (partial), or `0.0` (none or contradictory). |
| **E2E** (*End-to-End Score*) | Adaptation | `0–100` | Mean instance score scaled to $[0, 100]$. For each instance $i$, the judge scores **target association** ($s_i^{\mathrm{ta}} \in \{0, 0.5, 1\}$) and **action integration** ($s_i^{\mathrm{ai}} \in \{0, 0.5, 1\}$) relative to `baseline_response`, with $e_i = (s_i^{\mathrm{ta}} + s_i^{\mathrm{ai}})/2$. Both explicit and silent adaptations, as well as valid alternative solutions, earn full credit. |
| **UR** (*Utilization Rate*) | Utilization | `0–100%+` | Evaluated on the system's **fully delivered subset** $S_{\mathcal{M}} = \{i \mid d_i(\mathcal{M}) = 1.0\}$ as $100 \times \sum_{i \in S_{\mathcal{M}}} e_i(\mathcal{M}) \,/\, \sum_{i \in S_{\mathcal{M}}} e_i(\mathrm{GT})$, using the precomputed `gt_reference_score`. |

**Metric & Reference Notes:**
- **Why `UR` can exceed `100%`:** Because `UR` is a paired ratio against a single stochastic `GT` response (`temperature=1.0`), a system can occasionally score higher than `GT` on individual instances or small subtypes, yielding raw `UR > 100%` (multi-system category tables in the paper cap display at `100.0`).
- **Frozen `gt_reference_score` vs. live `gt_reference`:** `instances.jsonl` bundles the frozen `gt_reference_score` (`76.1` mean on `main_1006`, matching Paper Table 2) so all external runs share an identical `UR` denominator. Running `baselines/gt_reference` live samples fresh responses at `temperature=1.0` and will exhibit minor sampling variance.
- **Strict Contract Validation:** Both `run_eval.py` and `verify_submission.py` reject unknown `sample_id`s, budget violations (`> 10` items or `> 2,048` tokens), and incomplete split coverage (pass `--allow-partial` only for local subset debugging). Every `summary_*.json` reports explicit `n_e2e_judged`, `n_edr_judged`, `n_bhr_judged`, and `UR_paired_n` counts.

The decoder settings above are requested by the harness. The public DeepSeek Chat API ignores temperature in thinking mode, and hosted model revisions can change. Keep the paper’s frozen scores as the reference when comparing results. [DeepSeek Chat API](https://api-docs.deepseek.com/api/create-chat-completion/)

---

## 4. Quickstart & Evaluating Your Own Baseline

### 4.1 Setup

```bash
pip install -r requirements.txt

# Configure an OpenAI-compatible LLM endpoint (e.g., DeepSeek API or your vLLM gateway)
export ECHOMEM_LLM_BASE_URL="https://api.deepseek.com/v1"
export ECHOMEM_LLM_API_KEY="your_api_key"
export ECHOMEM_LLM_MODEL="deepseek-flash"

# Configure an OpenAI-compatible Embedding endpoint (e.g., vLLM serving Qwen/Qwen3-Embedding-8B)
export ECHOMEM_EMBED_BASE_URL="http://localhost:8000/v1"
export ECHOMEM_EMBED_API_KEY="EMPTY"
export ECHOMEM_EMBED_MODEL="Qwen3-Embedding-8B"
```

Download the EchoMem dataset from Hugging Face ([`cc98-hui/EchoMem`](https://huggingface.co/datasets/cc98-hui/EchoMem)) into `./data`:

```bash
hf download cc98-hui/EchoMem --repo-type dataset --local-dir ./data
```

### 4.2 Included Reference Baselines & Plugging In Your Own System

The repository includes three ready-to-use modules under `baselines/`:
- `baselines/vanilla_rag`: Turn-pair dense retrieval baseline (`RAG` in the paper).
- `baselines/gt_reference`: Ground-Truth Reference (`GT`) condition delivering the annotated `target_memory`.
- `baselines/custom_template`: Minimal starter template for integrating your own memory architecture.

To evaluate a new system, copy `baselines/custom_template/arm.py` to `baselines/my_memory/arm.py` and implement `build` and `retrieve` (plus optional `export_store_entries` if you want automated `BHR` evaluation):

```python
from pathlib import Path
from echomem import budget, client

IS_RAW_DIALOGUE_STORE = False

def build(conv_id: str, sessions: list[dict], store_dir: Path) -> None:
    """Ingest `sessions` once for `conv_id` and save your index under `store_dir`."""
    ...

def retrieve(
    conv_id: str,
    query: str,
    budget_tokens: int = 2048,
    max_items: int = 10,
    store_dir: Path | None = None,
) -> list[str]:
    """Return <= `max_items` memory strings totaling <= `budget_tokens` (`cl100k_base`)."""
    candidates = [...]  # ranked strings from your memory store
    return budget.pack_greedy(candidates, budget_tokens=budget_tokens, max_items=max_items)

def export_store_entries(conv_id: str, store_dir: Path) -> list[str]:
    """Optional: return all stored entries in `conv_id` to enable automated BHR scoring."""
    return [...]
```

### 4.3 Run Evaluation

```bash
# Option A: Full pipeline on all 1,309 instances (or pass `--split main_1006` for the <=100K main split)
python scripts/run_eval.py \
  --arm my_memory \
  --data-dir ./data \
  --out-dir ./outputs \
  --split all \
  --stages build,retrieve,answer,judge_e2e,judge_edr,judge_bhr,report

# Verify delivery budget compliance standalone
python scripts/verify_submission.py \
  --outputs ./outputs/runs/my_memory/predictions_all.jsonl \
  --data-dir ./data \
  --split all

# Option B: Evaluate pre-generated JSONL outputs from an external framework
# Each line: {"sample_id": "...", "delivered_memories": ["..."], "response": "..."}
python scripts/run_eval.py \
  --predictions /path/to/external_predictions.jsonl \
  --data-dir ./data \
  --out-dir ./outputs \
  --split all \
  --stages judge_e2e,judge_edr,report
```

For external predictions, reruns reuse cached scores only when the inputs to that judge and its configuration match. Changed inputs are scored again. Run the judge stages once to refresh score files created before input fingerprints were introduced. Use a fresh output directory when the built-in arm or its generation or retrieval settings change. To report on an external run, pass the same `--predictions` input and judging configuration.

---

## 5. License & Attribution

- **Evaluation Suite Code**: Released under the **[MIT License](LICENSE)**.
- **EchoMem Dataset**: Released under **[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)**.
  - Dialogue history segments ($\mathcal{H}$) and source quotes are derived from the **[BEAM](https://github.com/mohammadtavakoli78/BEAM)** benchmark dataset (*Beyond a Million Tokens: Benchmarking and Enhancing Long-Term Memory in LLMs*, ICLR 2026), licensed under CC BY-SA 4.0. All user personas and dialogues are synthetically generated and contain no real-world personal data.

---

## 6. Citation

If you find EchoMem useful in your research, please cite our paper:

```bibtex
@article{hu2026echomem,
  title={EchoMem: Rethinking Implicit Associations in Long-Term Conversational Assistants},
  author={Hu, Ruofan and Chen, Weijie and Zhang, Rongsheng and Lin, Yidan and Xu, Shengyang and Lv, Tangjie and Jin, Tao and Zhao, Zhou},
  journal={arXiv preprint arXiv:2612.05380},
  year={2026}
}
```
