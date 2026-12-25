"""Rebuild the standalone, read-only browser evidence from real packet audits."""
import json
import math
from pathlib import Path

DIR = Path(__file__).resolve().parent
RESULTS = DIR / "ui_results"
LABELS = {
    "xr-press": "压板夹抱　·　模拟手柄",
    "press-keys": "压板夹抱　·　模拟键盘",
    "xr-long": "大件转运　·　模拟手柄 B",
    "xr-shelf": "货架换格　·　模拟手柄 C",
    "xr-plain": "普通薄板　·　模拟手柄",
    "xr-squeeze": "张爪侧抱　·　模拟手柄",
    "keyboard": "双凸缘工位　·　模拟键盘"
}


def compress(record):
    audit = record["audit"]
    rot = audit["R"]
    data = [record["t_s"], audit["height_m"] * 1000, audit["support_n"],
            *audit["vertical_n"], *audit["normal_n"],
            *[d * 1000 for d in audit["p"][:2]],
            math.degrees(math.atan2(rot[1][0], rot[0][0])),
            math.dist(*record["tcp"]) * 1000, *record["gap_mm"]]
    if not all(math.isfinite(v) for v in data):
        raise ValueError("nonfinite audit")
    return [*[round(x, 4) for x in data], record["packet"], record["segment"]]


def build():
    out = {}
    for tag, label in LABELS.items():
        records = RESULTS / (tag + ".jsonl")
        if not records.exists():
            continue
        rows = [compress(json.loads(line)) for line in records.read_text("utf8").splitlines()]
        if not rows or rows[-1][0] <= 0 or any(x[0] > y[0] for x, y in zip(rows, rows[1:])):
            raise ValueError("missing or nonmonotonic time in " + tag)
        out[tag] = dict(label=label, rows=rows)
    if not out:
        raise ValueError("Run a browser transfer first")
    data = json.dumps(out, separators=(",", ":"), ensure_ascii=False).replace("<", r"\u003c")
    layout = (DIR / "ui_trace.template.html").read_text("utf8")
    (RESULTS / "trace.html").write_text(layout.replace("/*AUDIT_DATA*/", data), encoding="utf8")


if __name__ == "__main__":
    build()
