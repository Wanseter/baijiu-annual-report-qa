import argparse
import hashlib
import json
import re
import sqlite3

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from preprocess import DATA, SOURCES

HAN = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+", re.I)


def terms(text):
    for word in HAN.findall(text.lower()):
        if word[0].isascii() or len(word) == 1:
            yield word
        else:
            yield from (word[i:i+2] for i in range(len(word)-1))


class Encoder:
    def __init__(self):
        model = DATA / "model"
        self.tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=144)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 8
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model / "onnx/model_quantized.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])

    def encode(self, texts):
        batch = self.tokenizer.encode_batch(texts)
        inputs = {name: np.array([getattr(row, field) for row in batch], dtype=np.int64)
                  for name, field in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                      ("token_type_ids", "type_ids"))}
        vectors = self.session.run(["sentence_embedding"], inputs)[0]
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


def build():
    chunks = [json.loads(line) for line in (DATA / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]
    database = DATA / "index.sqlite"
    temp = database.with_suffix(".part")
    temp.unlink(missing_ok=True)
    with sqlite3.connect(temp) as db:
        db.execute("CREATE TABLE chunks (code TEXT NOT NULL, summary INTEGER NOT NULL, payload TEXT NOT NULL)")
        db.execute("CREATE VIRTUAL TABLE bm USING fts5(words)")
        db.executemany("INSERT INTO chunks(code, summary, payload) VALUES (?,?,?)",
                       [(c["code"], int(c.get("summary", False)), json.dumps(c, ensure_ascii=False)) for c in chunks])
        db.executemany("INSERT INTO bm(words) VALUES (?)",
                       [(" ".join(terms(f'{c["name"]} {c["section"]} {c["text"]}')),) for c in chunks])
    encoder = Encoder()
    texts = [f'{c["name"]}｜{c["section"]}｜{c["text"]}' for c in chunks]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = np.empty((len(texts), 512), dtype=np.float32)
    for start in range(0, len(order), 48):
        batch = order[start:start+48]
        vectors[batch] = encoder.encode([texts[i] for i in batch])
        if start % 960 == 0:
            print(f"向量 {min(start+48, len(order))}/{len(order)}", flush=True)
    db.close()
    # Publish both retrieval channels with an index generation ID.
    with temp.open("rb") as stream:
        generation = hashlib.file_digest(stream, "sha256").hexdigest()[:16]
    vector_path = DATA / f"vectors-{generation}.npy"
    with vector_path.with_suffix(".part").open("wb") as stream:
        np.save(stream, vectors)
    vector_path.with_suffix(".part").replace(vector_path)
    temp.replace(database.with_stem(f"index-{generation}"))
    marker = DATA / "index.current"
    marker.with_suffix(".part").write_text(generation, encoding="ascii")
    marker.with_suffix(".part").replace(marker)
    print(f"索引完成 {len(chunks)} 块", flush=True)


class Search:
    def __init__(self):
        generation = (DATA / "index.current").read_text(encoding="ascii").strip()
        self.path = DATA / f"index-{generation}.sqlite"
        with sqlite3.connect(self.path) as db:
            self.chunks = [json.loads(c) for c, in db.execute("SELECT payload FROM chunks ORDER BY rowid")]
        self.vectors = np.load(DATA / f"vectors-{generation}.npy")
        self.encoder = Encoder()
        self.scopes = {s["code"]: np.array([i for i, c in enumerate(self.chunks) if c["code"] == s["code"]])
                       for s in SOURCES}
        self.annual_scopes = {code: np.array([i for i in ids if self.chunks[i].get("summary")], dtype=int)
                              for code, ids in self.scopes.items()}

    def query_vector(self, question):
        return self.encoder.encode(["为这个句子生成表示以用于检索相关文章：" + question])[0]

    def retrieve(self, question, vector, codes, limit=6, per_channel=35, annual=False):
        available = self.annual_scopes if annual else self.scopes
        scope = np.concatenate([available[code] for code in codes])
        similarity = self.vectors[scope] @ vector
        vector_order = scope[np.argsort(-similarity, kind="stable")[:per_channel]].tolist()
        words = list(dict.fromkeys(terms(question)))[:65]
        keyword_order = []
        if words:
            match = " OR ".join(f'"{word}"' for word in words)
            placeholders = ",".join("?" for _ in codes)
            scope_clause = "AND chunks.summary=1" if annual else ""
            sql = f"""SELECT bm.rowid FROM bm JOIN chunks ON bm.rowid=chunks.rowid
                      WHERE bm MATCH ? AND chunks.code IN ({placeholders}) {scope_clause}
                      ORDER BY bm25(bm), bm.rowid LIMIT ?"""
            with sqlite3.connect(self.path) as db:
                keyword_order = [rowid - 1 for rowid, in db.execute(sql, (match, *codes, per_channel))]
        ranks_vector = {i: rank for rank, i in enumerate(vector_order, 1)}
        ranks_keyword = {i: rank for rank, i in enumerate(keyword_order, 1)}
        fused = {i: 1 / (30 + rank) for i, rank in ranks_vector.items()}
        for i, rank in ranks_keyword.items():
            fused[i] = fused.get(i, 0) + 1 / (30 + rank)
        top = sorted(fused, key=lambda i: (-fused[i], i))[:limit]
        return [{**self.chunks[i], "vector_rank": ranks_vector.get(i), "bm25_rank": ranks_keyword.get(i),
                 "score": round(fused[i], 5)} for i in top]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="建立 BGE 向量与 SQLite FTS5 BM25 索引")
    parser.parse_args()
    build()
