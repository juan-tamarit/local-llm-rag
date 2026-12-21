import json


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


old = load("tests/eval/chunker_v1/chunks_full.jsonl")
new = load("tests/eval/chunker_v2/chunks_full.jsonl")
data = json.load(open("tests/eval/dataset_v2_draft.json", encoding="utf-8"))

for q in data["queries"]:
    for rv in q.get("migration_review", []):
        src, s, e, prefix, grade = rv["anchor"]
        if not src.endswith(".md"):
            continue
        o = next((r for r in old if r["source"] == src and r["start_line"] == s
                  and r["end_line"] == e and r["chunk_id"].startswith(prefix)), None)
        print("=" * 90)
        print(f'{q["id"]} g{grade} ANTIGUO {src}:{s}-{e}\n{o["content"] if o else "(no resuelto)"}\n')
        for c in rv.get("candidatos", []):
            r = next(r for r in new if r["source"] == src and r["chunk_id"].startswith(c["chunk"]))
            print(f"--- NUEVO {c['start']}-{c['end']} (cobertura {c['cobertura']}) section={r['section']}\n{r['content']}\n")