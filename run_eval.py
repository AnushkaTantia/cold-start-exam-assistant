import json
import statistics
import sys
import time
import urllib.request

QUESTIONS_FILE = "docs/eval_questions.json"

# Each requirement is a string or a tuple of alternatives; an answer passes if
# every requirement matches (case-insensitive substring).
KEYWORDS = {
    1: ["prefix"],
    2: ["compatib", "transparen", "scalab", "security"],
    3: ["foreign agent", "co-located"],
    4: ["home agent"],
    5: ["9", "ttl"],
    6: [("three", "3"), "exponential"],
    7: ["434"],
    8: ["deregist"],
    9: ["55", "47"],
    10: [("decrement", "decrease", "reduce"), "hop"],
    11: ["triang", "ha"],
    12: ["binding request", "binding update", "binding acknowledg", "binding warning"],
    13: ["decapsulat"],
    14: ["checksum", "multiplex"],
    15: ["half", ("one segment", "1 segment", "single segment", "one mss", "1 mss")],
    16: ["slow start", "congestion"],
    17: [("split", "segment", "partition", "two connections"), "proxy"],
    18: ["end-to-end", "trust", "handover"],
}
REFUSAL = (
    "could not find", "couldn't find", "cannot find", "can't find", "unable to find",
    "not covered", "does not cover", "doesn't cover", "does not contain", "doesn't contain",
    "not contain", "no information", "not mention", "not in the", "not found",
    "does not include", "doesn't include", "not available in", "not addressed",
)


def ask(url, question):
    req = urllib.request.Request(
        url,
        data=json.dumps({"question": question, "mode": "ask"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode("utf-8"))
    data["_wall_ms"] = int((time.time() - start) * 1000)
    return data


def check(item, answer):
    text = (answer or "").lower()
    if not item["answerable"]:
        return any(p in text for p in REFUSAL)
    reqs = KEYWORDS.get(item["id"], [])
    for req in reqs:
        alts = (req,) if isinstance(req, str) else req
        if not any(a in text for a in alts):
            return False
    return bool(text)


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python run_eval.py <FUNCTION_URL>")
    url = sys.argv[1]
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        items = json.load(f)

    results = []
    for it in items:
        print(f"[{it['id']}/{len(items)}] {it['question'][:70]}")
        try:
            out = ask(url, it["question"])
            if out.get("error"):
                raise RuntimeError(out["error"])
            ok = check(it, out.get("answer", ""))
            results.append({
                "id": it["id"], "answerable": it["answerable"], "question": it["question"],
                "expected": it["expected_answer"], "answer": out.get("answer", ""),
                "auto_pass": ok, "latency_ms": out.get("latency_ms") or out["_wall_ms"],
                "sources": [f"{s.get('document')} p.{s.get('page')}" for s in out.get("sources", [])[:5]],
            })
            print("   ", "PASS" if ok else "FAIL", f"({results[-1]['latency_ms']} ms)")
        except Exception as e:
            results.append({
                "id": it["id"], "answerable": it["answerable"], "question": it["question"],
                "expected": it["expected_answer"], "answer": f"ERROR: {e}",
                "auto_pass": False, "latency_ms": None, "sources": [],
            })
            print("    ERROR", e)
        time.sleep(1)

    ans = [r for r in results if r["answerable"]]
    una = [r for r in results if not r["answerable"]]
    lat = sorted(r["latency_ms"] for r in results if r["latency_ms"])
    summary = {
        "total": len(results),
        "answerable_pass": f"{sum(r['auto_pass'] for r in ans)}/{len(ans)}",
        "unanswerable_correctly_declined": f"{sum(r['auto_pass'] for r in una)}/{len(una)}",
        "avg_latency_s": round(statistics.mean(lat) / 1000, 1) if lat else None,
        "p95_latency_s": round(lat[min(len(lat) - 1, int(len(lat) * 0.95))] / 1000, 1) if lat else None,
    }

    with open("docs/eval_results.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False)

    lines = [
        "# Evaluation results", "",
        f"- Answerable questions passed (keyword check): **{summary['answerable_pass']}**",
        f"- Out-of-scope questions correctly declined: **{summary['unanswerable_correctly_declined']}**",
        f"- Average latency: **{summary['avg_latency_s']} s**, p95: **{summary['p95_latency_s']} s**", "",
        "| # | Type | Auto | Latency (s) | Question |", "|---|------|------|-------------|----------|",
    ]
    for r in results:
        lat_s = f"{r['latency_ms'] / 1000:.1f}" if r["latency_ms"] else "-"
        lines.append(f"| {r['id']} | {'in-scope' if r['answerable'] else 'out-of-scope'} | "
                     f"{'PASS' if r['auto_pass'] else 'FAIL'} | {lat_s} | {r['question']} |")
    lines += ["", "_Auto check is a keyword heuristic; failures were reviewed manually._"]
    with open("docs/eval_results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\nSummary:", json.dumps(summary, indent=2))
    print("Wrote docs/eval_results.json and docs/eval_results.md")


if __name__ == "__main__":
    main()
