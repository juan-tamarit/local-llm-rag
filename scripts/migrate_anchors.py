"""Migra las anclas del dataset del chunker v1 al v2."""
import argparse
import json
from pathlib import Path

N = 6
OK_COV, MIN_COV = 0.8, 0.3


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def shingles(text):
    w = text.split()
    if len(w) <= N:
        return {tuple(w)}
    return {tuple(w[i:i + N]) for i in range(len(w) - N + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="tests/eval/chunker_v1/chunks_full.jsonl")
    ap.add_argument("--new", default="tests/eval/chunker_v2/chunks_full.jsonl")
    ap.add_argument("--dataset", default="tests/eval/dataset_v1.json")
    ap.add_argument("--out", default="tests/eval/dataset_v2_draft.json")
    a = ap.parse_args()

    old, new = load(a.old), load(a.new)
    data = json.load(open(a.dataset, encoding="utf-8"))
    new_by_src = {}
    for r in new:
        r["_sh"] = shingles(r["content"])
        new_by_src.setdefault(r["source"], []).append(r)

    n_exact = n_text = n_rev = n_lost = 0
    for q in data["queries"]:
        migrated, review = {}, []
        for source, s, e, prefix, grade in q["relevant"]:
            anchor = [source, s, e, prefix, grade]
            olds = [r for r in old if r["source"] == source and r["start_line"] == s
                    and r["end_line"] == e and r["chunk_id"].startswith(prefix)]
            if len(olds) != 1:
                review.append({"anchor": anchor, "motivo": "ancla antigua no resuelta"})
                n_lost += 1
                continue
            o = olds[0]

            exact = [r for r in new_by_src.get(source, [])
                     if r["chunk_id"] == o["chunk_id"] and r["content"] == o["content"]]
            if exact:
                r = exact[0]
                key = (r["source"], r["start_line"], r["end_line"], r["chunk_id"][:8])
                migrated[key] = max(grade, migrated.get(key, 0))
                n_exact += 1
                continue

            if o["content_type"] == "code":
                review.append({"anchor": anchor, "motivo": "ANOMALIA codigo"})
                n_rev += 1
                continue

            sh = shingles(o["content"])
            cands = []
            for r in new_by_src.get(source, []):
                cov = len(sh & r["_sh"]) / len(sh) if sh else 0
                if cov >= MIN_COV:
                    cands.append((cov, r))
            cands.sort(key=lambda t: -t[0])

            if len(cands) == 1 and cands[0][0] >= OK_COV:
                r = cands[0][1]
                key = (r["source"], r["start_line"], r["end_line"], r["chunk_id"][:8])
                migrated[key] = max(grade, migrated.get(key, 0))
                n_text += 1
            else:
                n_rev += 1
                review.append({
                    "anchor": anchor,
                    "motivo": "sin candidato" if not cands else "reparto o cobertura baja",
                    "candidatos": [
                        {"start": r["start_line"], "end": r["end_line"], "chunk": r["chunk_id"][:8],
                         "cobertura": round(c, 2), "preview": r["content"][:100].replace("\n", " ")}
                        for c, r in cands
                    ],
                })
        q["relevant"] = [list(k) + [g] for k, g in migrated.items()]
        if review:
            q["migration_review"] = review

    data["version"] = str(data.get("version", "")) + "+chunker2"
    json.dump(data, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"exactas: {n_exact} | auto por texto: {n_text} | a revisar: {n_rev} | perdidas: {n_lost}")
    for q in data["queries"]:
        for rv in q.get("migration_review", []):
            print(q["id"], rv["motivo"], rv["anchor"][:3],
                  [(c["start"], c["end"], c["cobertura"]) for c in rv.get("candidatos", [])])


if __name__ == "__main__":
    main()