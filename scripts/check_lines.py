import json
from pathlib import Path

root = Path("tests/eval/corpus")
n = bad = empty = no_section = 0
for line in open("tests/eval/chunker_v2/chunks_full.jsonl", encoding="utf-8"):
    c = json.loads(line)
    if c["content_type"] != "documentation":
        continue
    n += 1
    lines = (root / c["source"]).read_text(encoding="utf-8").split("\n")
    parts = c["content"].split("\n")
    s, e = c["start_line"], c["end_line"]
    a, b = lines[s - 1].rstrip(), parts[0].rstrip()
    z, y = lines[e - 1].rstrip(), parts[-1].rstrip()
    if a != b or z != y:
        bad += 1
        lado = ("inicio" if a != b else "") + (" fin" if z != y else "")
        solo_sangria = (a.lstrip() == b.lstrip()) and (z == y)
        print("DESFASE", lado, "| solo sangría:", solo_sangria, c["source"], s, e)
    if not c["content"].strip():
        empty += 1
    if not c["section"]:
        no_section += 1
print(f"docs: {n} | líneas mal: {bad} | vacíos: {empty} | sin section: {no_section}")