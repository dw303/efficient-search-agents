"""Client for the retriever server (retriever/server.py or the Search-R1 retrieval server)."""
import requests

from . import config


class Retriever:
    def __init__(self, url=config.RETRIEVER_URL, topk=config.TOPK, batch_size=512):
        self.url, self.topk, self.batch_size = url, topk, batch_size

    def search(self, queries):
        out = []
        for i in range(0, len(queries), self.batch_size):
            resp = requests.post(
                self.url,
                json={"queries": queries[i : i + self.batch_size], "topk": self.topk, "return_scores": False},
                timeout=600,
            )
            resp.raise_for_status()
            out.extend(resp.json()["result"])
        return out


def format_info(docs) -> str:
    """Same layout as Search-R1: 'Doc i(Title: ...) text' inside <information>."""
    lines = []
    for i, d in enumerate(docs):
        contents = d["document"]["contents"] if "document" in d else d["contents"]
        title, _, text = contents.partition("\n")
        lines.append(f"Doc {i + 1}(Title: {title}) {text}")
    return "\n\n<information>" + "\n".join(lines).strip() + "</information>\n\n"
