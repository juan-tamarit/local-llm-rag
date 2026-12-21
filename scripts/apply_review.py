import json

DECISIONS = {
    "q06": [("TECH_STACK.md", 429, 438, 3)],
    "q10": [("TECH_STACK.md", 165, 178, 1)],
    "q11": [("TECH_STACK.md", 346, 362, 3)],
    "q13": [],
    "q18": [("TECH_STACK.md", 696, 706, 3)],
    "q24": [("TECH_STACK.md", 270, 272, 1)],
    "q25": [("TECH_STACK.md", 440, 448, 3)],
}

new = [json.loads(l) for l in open("tests/eval/chunker_v2/chunks_full.jsonl", encoding="utf-8") if l.strip()]
data = json.load(open("tests/eval/dataset_v2_draft.json", encoding="utf-8"))

for q in data["queries"]:
    for fname, s, e, g in DECISIONS.get(q["id"], []):
        c = next(r for r in new if r["source"].endswith("/" + fname)
                 and r["start_line"] == s and r["end_line"] == e)
        q["relevant"].append([c["source"], s, e, c["chunk_id"][:8], g])
    if q["id"] in DECISIONS:
        q.pop("migration_review", None)

json.dump(data, open("tests/eval/dataset_v2_draft.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("pendientes:", [q["id"] for q in data["queries"] if q.get("migration_review")])