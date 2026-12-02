import argparse
import hashlib
import json
import re
from bisect import bisect_right
import shutil
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SOURCES = json.loads((ROOT / "sources.json").read_text(encoding="utf-8-sig"))
MODEL = "https://huggingface.co/onnx-community/bge-small-zh-v1.5-ONNX/resolve/9507db33464b5da99a532ac26b2a251767cbc62b"
MODEL_FILES = ("tokenizer.json", "onnx/model_quantized.onnx", "onnx/model_quantized.onnx_data")
CHAPTER = re.compile(r"^第[一二三四五六七八九十]+[节章]\s*[^\d.．…]{2,40}$")
TOC_LINE = re.compile(r"^(第[一二三四五六七八九十]+[节章].+?)\s*[.．…]{2,}\s*(\d+)\s*$")


def fetch(url, dest, pdf=False):
    if dest.is_file() and dest.stat().st_size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/"})
    try:
        with urllib.request.urlopen(request, timeout=90) as response, temp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if pdf:
            with pymupdf.open(temp) as report:
                if report.page_count < 50 or "年度报告" not in compact(report[0].get_text()):
                    raise ValueError(f"未识别为年度报告全文 {url}")
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)


def downloads():
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(fetch, item["url"], file_for(item), True) for item in SOURCES]
        tasks.extend(pool.submit(fetch, f"{MODEL}/{path}", DATA / "model" / path) for path in MODEL_FILES)
        for task in tasks:
            task.result()


def file_for(source):
    return DATA / "reports" / f'{source["code"]}-{source["year"]}.pdf'


def compact(text):
    return re.sub(r"\s+", "", text)


def clean(text):
    return re.sub(r"(?<=[\u3400-\u9fff])[ \t]+(?=[\u3400-\u9fff])", "", text.strip())


def cell(value):
    text = clean(" ".join((value or "").split()))
    text = re.sub(r"(?<=[\d,.-]) (?=[\d,.%])", "", text)
    return text


def paragraphs(text, limit=315):
    current = ""
    for sentence in re.split(r"(?<=[。！？；])|\n", text):
        part = clean(sentence)
        if not part:
            continue
        if len(current) + len(part) > limit and current:
            yield current
            current = ""
        if len(part) > limit:
            for start in range(0, len(part), limit-25):
                yield part[start:start+limit]
        else:
            current += ("\n" if current else "") + part
    if current:
        yield current


def ruled_tables(page):
    paths = [path for path in page.get_drawings() if len(path["items"]) <= 120 and any(
        item[0] in {"l", "re"} for item in path["items"])]
    if not paths or len(paths) > 1000:
        return []
    tables = page.find_tables(paths=paths, strategy="lines_strict").tables
    if not any(table.col_count >= 4 for table in tables):
        tables = page.find_tables(paths=paths, vertical_strategy="text", horizontal_strategy="lines",
                                  min_words_vertical=2).tables
    text_page = page.get_textpage()
    result = []
    for table in tables:
        rows = [[cell(page.get_textbox(pymupdf.Rect(bounds), textpage=text_page)) if bounds else ""
                 for bounds in row.cells] for row in table.rows]
        rows = [row for row in rows if any(row)]
        if len(rows) < 2:
            continue
        header = rows[0]
        if table.header.external:
            external = [cell(page.get_textbox(pymupdf.Rect(bounds), textpage=text_page)) if bounds else ""
                        for bounds in table.header.cells]
            if any(external):
                header = external
        nearby = page.get_text(clip=pymupdf.Rect(0, max(0, table.bbox[1]-125), page.rect.width, table.bbox[1]),
                               sort=True)
        context = " / ".join(clean(line) for line in nearby.splitlines()[-6:] if clean(line))
        result.append((context, header, rows))
    return result


def layout_tables(text):
    """Recover recurring columns in native PDF layout lines, retaining empty cells."""
    lines = text.splitlines()
    group = []
    output = []
    group_start = 0

    def collect():
        if len(group) < 3:
            return
        body = [parts for parts in group if len(parts) >= 3]
        if len(body) < 2:
            return
        width = max(set(map(len, body)), key=lambda n: (sum(len(row) == n for row in body), n))
        reference = next(row for row in body if len(row) == width)
        centers = [(start + end) / 2 for start, end, _ in reference]
        marks = [(left + right) / 2 for left, right in zip(centers, centers[1:])]
        rows = []
        for parts in group:
            if len(parts) == width:
                rows.append([value for _, _, value in parts])
                continue
            row = [""] * width
            for start, end, value in parts:
                i = bisect_right(marks, (start + end) / 2)
                row[i] = (row[i] + " " + value).strip()
            rows.append(row)
        context = " / ".join(clean(line) for line in lines[max(0, group_start-4):group_start] if clean(line))
        output.append((context, rows[0], rows))

    for i, line in enumerate(lines):
        parts = [(match.start(), match.end(), cell(match[0]))
                 for match in re.finditer(r"\S(?:.*?\S)?(?= {3,}|\s*$)", line)]
        if len(parts) >= 2:
            if not group:
                group_start = i
            group.append(parts)
        elif line.strip():
            collect()
            group.clear()
    collect()
    return output


def extract(source):
    path = file_for(source)
    chunks = []
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    stats = {**source, "sha256": digest,
             "pages": 0, "tables": 0, "table_chunks": 0, "text_chunks": 0}
    chapter = "封面与前置内容"
    with pymupdf.open(path) as report:
        stats["pages"] = report.page_count
        chapters = {page: clean(title) for level, title, page in report.get_toc()
                    if level == 1 and CHAPTER.fullmatch(clean(title))}
        if not chapters:
            for front in list(report)[:5]:
                for line in front.get_text(sort=True).splitlines():
                    match = TOC_LINE.fullmatch(clean(line))
                    if match:
                        chapters[int(match[2])] = match[1]
        for page in report:
            page_num = page.number + 1
            whole = page.get_text(sort=True)
            chapter = chapters.get(page_num, chapter)
            if not chapters:
                for line in whole.splitlines():
                    if CHAPTER.fullmatch(clean(line)):
                        chapter = clean(line)
                        break
            early = 4 <= page_num <= 9 and "2023" in whole and any(
                label in whole for label in ("营业收入", "总资产", "主要财务指标"))
            tables = ruled_tables(page) if early else []
            if not tables:
                tables = layout_tables(whole)
            for num, (context, header, rows) in enumerate(tables, 1):
                if len(rows) < 2 or not any(sum(bool(v) for v in r) > 1 for r in rows):
                    continue
                stats["tables"] += 1
                is_summary = early and ("主要财务指标" in chapter or "主要会计数据" in whole
                                        or any("2024" in v for v in header))
                for start in range(0, len(rows), 5):
                    subset = rows[start:start+5]
                    body = "\n".join(" | ".join(r) for r in subset)
                    chunks.append(dict(id=f'{source["code"]}-p{page_num:03d}-t{num:02d}r{start+1:02d}',
                                       page=page_num, section=chapter, kind="table", header=header, rows=subset,
                                       context=context, summary=is_summary,
                                       text=f"{context}\n{' | '.join(header)}\n{body}".strip()))
                    stats["table_chunks"] += 1
            for n, text in enumerate(paragraphs(whole), 1):
                if len(text) < 15:
                    continue
                chunks.append(dict(id=f'{source["code"]}-p{page_num:03d}-b{n:02d}', page=page_num, section=chapter,
                                   kind="text", text=text))
                stats["text_chunks"] += 1
    chunks = [{**source, **chunk} for chunk in chunks]
    print(source['name'], stats['pages'], stats['tables'], len(chunks), flush=True)
    return stats, chunks


def extraction():
    with ProcessPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(extract, SOURCES))
    temp = DATA / "chunks.jsonl.part"
    with temp.open("w", encoding="utf-8") as out:
        for _, chunks in results:
            for chunk in chunks:
                out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    temp.replace(DATA / "chunks.jsonl")
    metadata = [stats for stats, _ in results]
    (DATA / "reports.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("download", "extract", "all"), default="all", nargs="?")
    args = parser.parse_args()
    if args.step in ("download", "all"):
        downloads()
    if args.step in ("extract", "all"):
        extraction()
