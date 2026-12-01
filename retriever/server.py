"""FastAPI retriever: E5 query encoder + FAISS index over the Wikipedia (2018) corpus.

Uses the same corpus and index as Search-R1 (wiki-18.jsonl, e5_Flat.index), where each corpus
line has "contents" = "<title>\n<text>".

    python retriever/server.py --index /path/e5_Flat.index --corpus /path/wiki-18.jsonl --faiss_gpu

POST /retrieve  {"queries": [...], "topk": 3, "return_scores": false}
             -> {"result": [[doc, doc, doc], ...]}
"""
import argparse

import faiss
import torch
import uvicorn
from datasets import load_dataset
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModel, AutoTokenizer


class Request(BaseModel):
    queries: list[str]
    topk: int = 3
    return_scores: bool = False


class E5Encoder:
    def __init__(self, name, device="cuda"):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name, torch_dtype=torch.float16).to(device).eval()

    @torch.no_grad()
    def encode(self, queries, batch_size=256):
        out = []
        for i in range(0, len(queries), batch_size):
            b = self.tok(
                [f"query: {q}" for q in queries[i : i + batch_size]],
                padding=True, truncation=True, max_length=256, return_tensors="pt",
            ).to(self.model.device)
            h = self.model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            emb = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(emb, dim=-1).float().cpu())
        return torch.cat(out).numpy()


def build_app(encoder, index, corpus):
    app = FastAPI()

    @app.post("/retrieve")
    def retrieve(req: Request):
        scores, ids = index.search(encoder.encode(req.queries), req.topk)
        result = []
        for s_row, i_row in zip(scores, ids):
            docs = [corpus[int(i)] for i in i_row]
            if req.return_scores:
                result.append([{"document": d, "score": float(s)} for d, s in zip(docs, s_row)])
            else:
                result.append(docs)
        return {"result": result}

    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--encoder", default="intfloat/e5-base-v2")
    p.add_argument("--faiss_gpu", action="store_true")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()

    index = faiss.read_index(a.index)
    if a.faiss_gpu:
        co = faiss.GpuMultipleClonerOptions()
        co.useFloat16 = True
        co.shard = True
        index = faiss.index_cpu_to_all_gpus(index, co=co)
    corpus = load_dataset("json", data_files=a.corpus, split="train")  # memory-mapped
    app = build_app(E5Encoder(a.encoder), index, corpus)
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
