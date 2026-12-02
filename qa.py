import re
from decimal import Decimal

from preprocess import SOURCES, compact

METRICS = {
    "营业收入": ("营业收入", "营业总收入", "营收"),
    "归母净利润": ("归母净利润", "归母净利", "归属于上市公司股东的净利润", "归属于母公司股东的净利润"),
    "经营现金流净额": ("经营活动产生的现金流量净额", "经营活动现金流量净额", "经营现金流净额", "经营性现金流净额"),
    "基本每股收益": ("基本每股收益",),
    "加权平均净资产收益率": ("加权平均净资产收益率", "加权ROE"),
    "总资产": ("总资产", "资产总计"),
}

ROW_LABELS = {
    "营业收入": {"营业收入", "营业总收入"},
    "归母净利润": {"归属于上市公司股东的净利润", "归属于母公司股东的净利润"},
    "经营现金流净额": {"经营活动产生的现金流量净额", "经营活动现金流量净额"},
    "基本每股收益": {"基本每股收益"},
    "加权平均净资产收益率": {"加权平均净资产收益率"},
    "总资产": {"总资产"},
}
NUMBER = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?$")
ANNUAL_SECTION = "主要会计数据和财务指标"
PANORAMA = re.compile(r"十家|10\s*家|样本|库内|全部公司|所有公司|各公司|哪几家|哪家")


def source_list(question):
    named = [s for s in SOURCES if s["name"] in question or s["code"] in question]
    return named or SOURCES


def number(text):
    value = compact(text).replace("−", "-").replace("－", "-").replace("％", "%")
    return Decimal(value.replace(",", "").rstrip("%")) if NUMBER.fullmatch(value) else None


def header_for(chunk):
    for row in [chunk["header"], *chunk["rows"]]:
        cells = [compact(v) for v in row]
        current = next((i for i, v in enumerate(cells) if re.fullmatch(r"(?:2024年?(?:度|末)?)|本(?:期|年|报告期|期末|年末)", v)), None)
        older = [i for i, v in enumerate(cells) if "2023" in v or v in {"上期", "上年", "上年末", "上年同期"}]
        growth = next((i for i, v in enumerate(cells) if ("增减" in v or "变动比例" in v) and "上" in v), None)
        if current is not None and (older or growth is not None):
            return current, growth
    return None


def pull_number(chunk, metric, growth):
    if chunk["kind"] != "table" or not chunk.get("summary"):
        return None
    header = header_for(chunk)
    if not header:
        return None
    col = header[1 if growth else 0]
    if col is None:
        return None
    for row in chunk["rows"]:
        if not row or len(row) <= col:
            continue
        label = re.split(r"[（(]", compact(row[0]))[0]
        if label not in ROW_LABELS[metric]:
            continue
        value = number(row[col])
        if value is None:
            continue
        factor = Decimal(1)
        context = compact(chunk["context"])
        if not growth and metric not in {"基本每股收益", "加权平均净资产收益率"}:
            if "单位:人民币万元" in context or "单位：万元" in context or "单位:万元" in context or "单位：人民币万元" in context:
                factor = Decimal(10000)
            elif "单位：亿元" in context or "单位:亿元" in context:
                factor = Decimal(100000000)
        return value * factor
    return None


def display(value, metric, growth, panorama):
    if growth or metric == "加权平均净资产收益率":
        return f"{value:,.2f}%"
    if metric == "基本每股收益":
        return f"{value:,f} 元/股"
    if panorama:
        return f"{value / Decimal(100000000):,.2f} 亿元"
    return f"{value:,.2f} 元"


def answer(search, question):
    year_tokens = re.findall(r"(?<!\d)20\d{2}(?!\d)", question)
    if any(year != "2024" for year in year_tokens):
        return {"mode": "scope", "headline": "本库仅收录 2024 年度报告",
                "explanation": "请改问 2024 年数据，或在巨潮资讯打开对应年度的报告。",
                "groups": [], "evidence": []}
    companies = source_list(question)
    explicitly_named = any(s["name"] in question or s["code"] in question for s in SOURCES)
    panorama = len(companies) > 1 and (explicitly_named or bool(PANORAMA.search(question)))
    metric = next((key for key, aliases in METRICS.items() if any(a in question for a in aliases)), None)
    growth = bool(re.search("同比|增速|增长率|降幅|增长了|下降了", question))
    specialized = bool(re.search("第[一二三四1234]季度|单季|上半年|下半年|省内|省外|直销|批发|分产品|分渠道|酒类营业收入", question))
    narrative = bool(re.search("原因|为何|为什么|解释", question))
    if metric and not specialized and not narrative and (explicitly_named or panorama):
        query = f"2024年 {ANNUAL_SECTION} {METRICS[metric][0]} {next(iter(sorted(ROW_LABELS[metric])))}"
        if growth:
            query += " 本年比上年增减 同比"
        vector = search.query_vector(query)
        evidence = []
        results = []
        missing = []
        for s in companies:
            retrieved = search.retrieve(query, vector, [s["code"]], limit=8, annual=True)
            evidence.extend(retrieved)
            for item in retrieved:
                value = pull_number(item, metric, growth)
                if value is not None:
                    results.append({"company": s["name"], "code": s["code"],
                                    "value": display(value, metric, growth, panorama),
                                    "raw": str(value), "citation": item})
                    break
            else:
                missing.append(s["name"])
        if panorama:
            results.sort(key=lambda row: Decimal(row["raw"]), reverse=True)
        adjustment = "同比" if growth else ""
        headline = f"2024 年{metric}{adjustment}"
        if len(companies) == 1:
            headline = f"{companies[0]['name']} · {headline}"
        if panorama:
            headline += "对比"
        explanation = f"已核对 {len(results)}/{len(companies)} 家。"
        if results and panorama:
            if growth and re.search("下降|负增长|下滑", question):
                declines = [f"{row['company']}（{row['value']}）" for row in results if Decimal(row["raw"]) < 0]
                explanation += ("同比下降：" + "、".join(declines) + "。") if declines else "已核对样本中无同比下降。"
            else:
                explanation += f"已核对样本中，{results[0]['company']}最高（{results[0]['value']}）。"
        if missing:
            explanation += "未在召回的年度指标表中确认：" + "、".join(missing) + "。"
        return {"mode": "numeric", "headline": headline, "explanation": explanation,
                "groups": results, "evidence": evidence, "missing": missing}
    codes = [s["code"] for s in companies]
    lookup = question
    if narrative and metric:
        lookup = f"{METRICS[metric][0]}变动原因说明"
    vector = search.query_vector(lookup)
    if panorama:
        evidence = [hit for code in codes for hit in search.retrieve(lookup, vector, [code], limit=2)]
    else:
        evidence = search.retrieve(lookup, vector, codes, limit=8)
    if narrative and metric and len(codes) == 1:
        label = next(iter(METRICS[metric]))
        pattern = re.compile(rf"{re.escape(label)}变动原因说明[:：]([^。]+)[。]")
        for item in evidence:
            match = pattern.search(compact(item["text"]))
            if match:
                return {"mode": "quotation", "headline": f"{item['name']} · {metric}变动原因",
                        "explanation": match[1] + "。", "groups": [], "evidence": evidence, "quote": item}
    return {"mode": "evidence", "headline": "从年报中找到的相关披露",
            "explanation": "以下为按相关度排序的原文证据。请结合原页核对具体口径。",
            "groups": [], "evidence": evidence}
