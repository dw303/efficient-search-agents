"""Shared settings for rollout, pair construction, DPO training and evaluation."""

# Starting checkpoint for DPO: a search agent that has already been trained with RL.
# You can replace it: train your own agent with RL (e.g. GRPO on NQ + HotpotQA train,
# Search-R1 recipe), or use any other checkpoint trained with the same prompt and tag format (PROMPT below).
MODEL = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-grpo-v0.2"

# Retriever (E5 + FAISS over the Wikipedia dump), see retriever/server.py
RETRIEVER_URL = "http://127.0.0.1:8000/retrieve"
TOPK = 3

MAX_SEARCH = 4          # search calls allowed per question
MAX_TURN_TOKENS = 500   # tokens generated per assistant turn
MAX_MODEL_LEN = 8192

# Search-R1 prompt. The RL checkpoint must have been trained with this exact format.
PROMPT = (
    "Answer the given question. "
    "You must conduct reasoning inside <think> and </think> first every time you get new information. "
    "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> "
    "and it will return the top searched results between <information> and </information>. "
    "You can search as many times as your want. "
    "If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, "
    "without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"
)

# Forced starts of a turn, written in the model's own output position (not in the prompt),
# so the chosen side of each pair looks like something the model can produce at test time.
OVER_SEARCH_PREFILL = "<think> Now there's enough information to answer. </think> <answer>"
UNDER_SEARCH_PREFILL = "<think> I need more information before answering. </think> <search>"

# FlashRAG datasets (RUC-NLPIR/FlashRAG_datasets)
TRAIN_SETS = ["nq", "hotpotqa"]
EVAL_SETS = {
    "nq": "test",
    "triviaqa": "test",
    "popqa": "test",
    "hotpotqa": "dev",
    "2wikimultihopqa": "dev",
    "musique": "dev",
    "bamboogle": "test",
}
