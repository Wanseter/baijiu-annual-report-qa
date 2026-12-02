import argparse
import json

from flask import Flask, jsonify, render_template, request

from preprocess import DATA, SOURCES
from qa import answer
from search import Search

EXAMPLES = (
    "十家酒企 2024 年的营业收入排名如何？",
    "哪几家酒企 2024 年营业收入同比下降？列出十家的增速。",
    "贵州茅台 2024 年归母净利润是多少？",
    "贵州茅台 2024 年营业收入变动的原因是什么？",
)


def make_app(search=None):
    app = Flask(__name__)
    search = search or Search()
    reports = json.loads((DATA / "reports.json").read_text(encoding="utf-8"))

    @app.get("/")
    def home():
        question = request.args.get("q", "").strip()[:220]
        result = answer(search, question) if question else None
        return render_template("index.html", question=question, result=result, examples=EXAMPLES,
                               sources=SOURCES, pages=sum(r["pages"] for r in reports),
                               blocks=len(search.chunks))

    @app.get("/api/answer")
    def api_answer():
        question = request.args.get("q", "").strip()
        if not question or len(question) > 220:
            return jsonify(error="请输入 1 到 220 字的财报问题。"), 400
        return jsonify(answer(search, question))

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    make_app().run(host="127.0.0.1", port=args.port, debug=False)
