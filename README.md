# Efficient Search Agents via Preference Learning on Search Decisions

RL-trained search agents often search the wrong amount. This repository teaches an RL-trained agent **when to stop searching and when to search more**, using DPO on preference pairs built from its own rollouts.

On Qwen2.5-7B, compared with the GRPO agent it starts from, it improves accuracy by **+2.4 pp** while using **21.4% fewer search calls** and **23.9% lower latency** (averaged over NQ, HotpotQA, and MuSiQue).

## Problem

An RL-trained search agent makes two kinds of mistakes about how much to search:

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
<think> Rakuten Group was established in 2021 </think>
<answer> 2021 </answer>                             ← wrong
```

## Method

We roll out the RL agent on its training questions. Then we branch each trajectory at a search decision and check whether the other choice would have led to a correct answer. Each pair compares two single turns that follow the same context.

### Over-search pairs: learn when to stop

We only use correct trajectories. Starting after the first search result, we go through every point where the agent was about to search again. At each point, we force the next turn to begin with

```
<think> Now there's enough information to answer. </think> <answer>
```

and let the model finish the answer. The first point where this answer is correct gives one pair:

- **chosen:** the forced answer turn
- **rejected:** the search turn the agent actually took at that point

### Under-search pairs: learn when to search more

We only use wrong trajectories. We replace the final answer turn with a turn that begins with

```
<think> I need more information before answering. </think> <search>
```

The model writes the query, and we continue the episode once to the end. If the continuation answers correctly, we get one pair:

- **chosen:** the new search turn
- **rejected:** the wrong answer turn the agent actually took

The continuation only checks whether searching more actually helps. It is not part of the training pair.

The forced text is written in the model's own output position, not in the prompt. So the chosen side is something the model can produce at test time. Both pair types are then trained together with DPO. The frozen reference model is the RL checkpoint.

## Results

Qwen2.5-7B, starting from the GRPO checkpoint. Acc is exact match. Latency is end-to-end per question (generation + retrieval) on a single NVIDIA H200 GPU with batch size 1.

| Method | NQ Acc | NQ Latency (s) | NQ Search Calls | HotpotQA Acc | HotpotQA Latency (s) | HotpotQA Search Calls | MuSiQue Acc | MuSiQue Latency (s) | MuSiQue Search Calls |
|---|---|---|---|---|---|---|---|---|---|
| GRPO | 0.404 | 3.34 | 2.014 | 0.331 | 4.46 | 2.640 | 0.143 | 5.74 | 3.187 |
| **Ours** | **0.425** | 2.05 | 1.312 | 0.354 | 3.78 | 2.243 | **0.172** | 4.72 | 2.734 |
| w/o Over-search Pairs | 0.422 | 3.54 | 2.148 | **0.355** | 4.90 | 2.825 | 0.161 | 5.76 | 3.209 |
| w/o Under-search Pairs | 0.412 | **1.91** | **1.232** | 0.340 | **3.57** | **2.136** | 0.147 | **4.45** | **2.578** |

The ablations show what each pair type does:

- **Over-search pairs** cut search calls. Without them, the agent searches as much as GRPO, or more.
- **Under-search pairs** keep accuracy up. Without them, the agent searches the least, but most of the accuracy gain is lost.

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
