# Efficient Search Agents via Preference Learning on Search Decisions

Search agents trained with RL often search too much or too little. We fine-tune such an agent with DPO so it learns **when to stop searching and when to search more**. The preference pairs come from the agent's own rollouts.

On Qwen2.5-7B, this improves accuracy by **+2.4 pp** over the GRPO agent we start from, with **21.4% fewer search calls** and **23.9% lower latency** (average over NQ, HotpotQA, and MuSiQue).

## Problem

Search agents trained with RL make two kinds of mistakes about how much to search:

- **Over-search:** it keeps searching even though the answer is already in the retrieved documents.
- **Under-search:** it answers before it has retrieved enough information.

Here is an example question: *In what year was the company that operates Rakuten Ichiba founded?*

**(a) Over-search:** the agent repeats a search it has already done.

```
<search> Operator of Rakuten Ichiba </search>
<search> Founding year of Rakuten Group </search>
<search> Founding year of Rakuten Group </search>   ← unnecessary
<answer> 1997 </answer>
```

**(b) Under-search:** the agent answers before looking up the founding year.

```
<search> Operator of Rakuten Ichiba </search>
<think> Rakuten Group was established in 2021 </think>   ← wrong
<answer> 2021 </answer>
```

## Method

We run the RL agent on its training questions and look for two kinds of points. To find over-search, we make it answer at a point where it searched. To find under-search, we make it search more at a point where it answered wrong. When the other choice gets the answer right, we keep that point as a preference pair. The two sides share everything up to that point and differ only in the next turn.

### Over-search pairs: learn when to stop

We use only trajectories that got the answer right. After the first search result, we go through each point where the agent searched again, in order, and make it answer right there by starting its turn with

```
<think> Now there's enough information to answer. </think> <answer>
```

The model fills in the answer. We stop at the first point where this answer is correct and keep it as a pair:

- **chosen:** the forced answer turn
- **rejected:** the search turn the agent actually took there

### Under-search pairs: learn when to search more

We use only trajectories that got the answer wrong. We drop the final answer turn and start the turn with

```
<think> I need more information before answering. </think> <search>
```

The model writes a query and the episode runs to the end. If it now answers correctly, we keep the pair:

- **chosen:** the new search turn
- **rejected:** the wrong answer turn the agent actually took

The forced text goes into the model's turn, not the prompt, so the chosen side looks like something the model could write on its own at test time. We train on both kinds of pairs together with DPO, using the RL checkpoint as the frozen reference.

## Results

Qwen2.5-7B, starting from the GRPO checkpoint. Acc is exact match. Latency is end-to-end per question (generation + retrieval) on a single NVIDIA H200 GPU with batch size 1.

| Method | NQ Acc | NQ Latency (s) | NQ Search Calls | HotpotQA Acc | HotpotQA Latency (s) | HotpotQA Search Calls | MuSiQue Acc | MuSiQue Latency (s) | MuSiQue Search Calls |
|---|---|---|---|---|---|---|---|---|---|
| GRPO | 0.404 | 3.34 | 2.014 | 0.331 | 4.46 | 2.640 | 0.143 | 5.74 | 3.187 |
| **Ours** | **0.425** | 2.05 | 1.312 | 0.354 | 3.78 | 2.243 | **0.172** | 4.72 | 2.734 |
| w/o Over-search Pairs | 0.422 | 3.54 | 2.148 | **0.355** | 4.90 | 2.825 | 0.161 | 5.76 | 3.209 |
| w/o Under-search Pairs | 0.412 | **1.91** | **1.232** | 0.340 | **3.57** | **2.136** | 0.147 | **4.45** | **2.578** |

The ablations show what each pair type does:

- **Over-search pairs** cut search calls. Without them, the agent searches slightly more than GRPO.
- **Under-search pairs** keep accuracy up. Without them, search calls drop the most, but most of the accuracy gain disappears.

<!-- TODO: full table on all seven benchmarks (NQ, TriviaQA, PopQA, HotpotQA, 2Wiki, MuSiQue, Bamboogle) -->

## Setup

```bash
pip install -r requirements.txt
conda install -c pytorch -c nvidia faiss-gpu
```

**Retriever.** We use E5 (`intfloat/e5-base-v2`) with a FAISS index over the 2018 Wikipedia dump. This is the same corpus and index as Search-R1 (`wiki-18.jsonl`, `e5_Flat.index`).

```bash
python retriever/server.py --index /path/to/e5_Flat.index --corpus /path/to/wiki-18.jsonl --faiss_gpu
```

**Starting model.** By default, `MODEL` in `esa/config.py` is `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-grpo-v0.2`. You can replace it with an agent you trained yourself with RL, or with any checkpoint trained with the same prompt and tag format.

## Usage

To run the whole pipeline (rollout → pairs → DPO and ablations → evaluation):

```bash
bash scripts/run_all.sh
```

Or step by step:

```bash
# 1. One trajectory per question: 10k from NQ train + 10k from HotpotQA train
python scripts/rollout.py --tp 4 --n_per_dataset 10000

# 2. Over-/under-search preference pairs (also writes branch logs and pair counts)
python scripts/build_pairs.py --tp 4

# 3. DPO (beta 0.1, lr 5e-7, 1 epoch, global batch 64)
accelerate launch --config_file configs/accelerate_zero3.yaml scripts/train_dpo.py --output_dir ckpt/dpo
#    ablations: --pair_types over (w/o under-search) / --pair_types under (w/o over-search)

# 4. Accuracy, search calls, and latency on the seven benchmarks
python scripts/evaluate.py --model ckpt/dpo --tp 1 --latency_n 500 --out_dir results/dpo
```

## Repository structure

```
esa/
  config.py       model, retriever, prompt, forced prefixes, datasets
  agent.py        multi-turn search loop and branching
  retrieval.py    retriever client and document formatting
  data.py         FlashRAG dataset loading and prompt construction
  metrics.py      exact match
scripts/
  rollout.py      step 1: trajectories on training questions
  build_pairs.py  step 2: over-/under-search preference pairs
  train_dpo.py    step 3: DPO
  evaluate.py     step 4: accuracy, search calls, latency
  run_all.sh      full pipeline
retriever/
  server.py       FastAPI E5 + FAISS retriever
configs/
  accelerate_zero3.yaml
```

## Acknowledgements

The agent format, data, and retrieval corpus follow [Search-R1](https://github.com/PeterGriffinJin/Search-R1). DPO is from [Rafailov et al., 2023](https://arxiv.org/abs/2305.18290).
