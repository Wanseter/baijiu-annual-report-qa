import json
from decimal import Decimal
from pathlib import Path

from qa import answer
from search import Search

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "eval"


def grade(case, result):
    found = {row["code"]: Decimal(row["raw"]) for row in result["groups"]}
    citations = {row["code"]: row["citation"]["page"] for row in result["groups"]}
    key = {code: Decimal(value) for code, value in case.get("gold", {}).items()}
    hits = {code for code, page in case["pages"].items()
            if any(c["code"] == code and c["page"] == page for c in result["evidence"])}
    if "contains" in case:
        passed = (result["mode"] == "quotation" and
                  all(part in result["explanation"] for part in case["contains"]) and
                  result["quote"]["page"] == next(iter(case["pages"].values())))
        note = "从引用页提取了两个原因。" if passed else "回答未从规定页提取出两条原因。"
    elif found == key and list(found) == list(key) and citations == case["pages"]:
        passed = all(company in result["explanation"] for company in case.get("negative", []))
        note = "数值、排序、PDF 页和要求的点名均一致。" if passed else "数值正确，但未点名同比下降公司。"
    else:
        passed = False
        wrong = [code for code, expected in key.items() if code in found and found[code] != expected]
        absent = sorted(key.keys() - found.keys())
        misc = []
        if absent:
            misc.append("未输出数值的公司：" + "、".join(absent))
        if wrong:
            misc.append("数值有误：" + "、".join(wrong))
        if not absent and not wrong:
            misc.append("排序或引用页与预设答案不同")
        if result["mode"] == "evidence":
            misc.append("仅返回相关片段，未完成分地区表的取数")
        elif absent and any(code in hits for code in absent):
            misc.append("部分缺值公司的目标页已召回，需核对块内表头和指标行")
        if key.keys() - hits:
            misc.append("部分或全部目标页未召回")
        note = "。".join(misc) + "。"
    return passed, sorted(hits), note


def run():
    search = Search()
    cases = json.loads((EVAL / "questions.json").read_text(encoding="utf-8-sig"))
    records = []
    for case in cases:
        result = answer(search, case["question"])
        passed, hits, note = grade(case, result)
        records.append({"case": case, "passed": passed, "pages_retrieved": hits, "note": note, "result": result})
        print(case["id"], "正确" if passed else "错误/不完整",
              f"目标页 {len(hits)}/{len(case['pages'])}", note)
    (EVAL / "runs.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    success = sum(item["passed"] for item in records)
    lines = ["# 10 道题逐题复核", "", f"严格评分 **{success}/{len(records)}**。金额按原始精度比较，"
             "全景题同时核对公司覆盖、顺序、出处和题目要求的筛选结论。目标页覆盖只代表召回了原页上的至少一个块。",
             "", "| 题号 | 类型 | 答对 | 目标页覆盖 | 复核 |", "|---|---|---|---|---|"]
    for item in records:
        c = item["case"]
        lines.append(f"| {c['id']} | {c['category']} | {'是' if item['passed'] else '否'} | "
                     f"{len(item['pages_retrieved'])}/{len(c['pages'])} | {item['note']} |")
    for item in records:
        c, result = item["case"], item["result"]
        lines += ["", f"## {c['id']} · {c['question']}", "", "原页核对　" + c["reference"],
                  "", "预期　" + ("；".join(f"{code} = {val}" for code, val in c["gold"].items())
                                   if "gold" in c else "、".join(c["contains"])),
                  "", "回答　" + result["headline"] + "。 " + result["explanation"]]
        for row in result["groups"]:
            doc = row["citation"]
            lines.append(f"- {row['company']} {row['value']}（[PDF 第 {doc['page']} 页]({doc['url']}#page={doc['page']})，块 `{doc['id']}`）")
        if result.get("quote"):
            doc = result["quote"]
            lines.append(f"- [PDF 第 {doc['page']} 页]({doc['url']}#page={doc['page']})，块 `{doc['id']}`")
        if result["mode"] == "evidence":
            for doc in result["evidence"][:3]:
                lines.append(f"- `{doc['id']}`　{doc['text'].splitlines()[0][:110]}")
        lines += ["", f"召回 {len(result['evidence'])} 块。下表按搜索返回顺序列出块 ID、章节、页码和两路排名。", "",
                  "| 块 ID | 公司 | 章节 | PDF 页 | 向量排名 | BM25 排名 |",
                  "|---|---|---|---|---|---|"]
        for doc in result["evidence"]:
            lines.append(f"| `{doc['id']}` | {doc['name']} | {doc['section']} | "
                         f"[{doc['page']}]({doc['url']}#page={doc['page']}) | {doc['vector_rank'] or '—'} | {doc['bm25_rank'] or '—'} |")
    (EVAL / "逐题记录.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
