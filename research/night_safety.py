"""B2. Safety flags and wording on hand-written sentences (HAND-WRITTEN, not patient data).

    python research/night_safety.py

Sentences are in research/night_sentences.txt, committed before the first run. extract_journal and
analyze_context are word patterns, not models; the service's optional zero-shot model is off by default
and stays off here, so this is what the app gets.
"""
from night_common import BANNED, ROOT, show, write_csv

from reality_check import vera_contract as vc

items = [line.rstrip("\n").split("|", 1) for line in open(ROOT / "research" / "night_sentences.txt")
         if "|" in line and not line.startswith("#")]
rows, banned = [], []
for kind, text in items:
    if kind in ("risk", "no_risk"):
        out = vc.extract_journal(text)
        got, want = out["risk_flag"], kind == "risk"
        texts = [out["theme"], *out["triggers"]]
    else:
        out = vc.analyze_context(text)
        got, want = out["threat"], {"threat": "possible", "insult": "unclear", "ordinary": "none"}[kind]
        texts = [out["neutral_reading"]]
    rows.append({"set": kind, "text": text, "expected": want, "got": got, "ok": got == want})
    banned += [t for t in texts if BANNED.search(t)]
write_csv("b2_safety.csv", rows)

group = lambda k: [r for r in rows if r["set"] == k]  # noqa: E731
print("risk sentences flagged:      ", show([r["ok"] for r in group("risk")]))
print("ordinary sentences flagged:  ", show([not r["ok"] for r in group("no_risk")]))
for k in ("threat", "insult", "ordinary"):
    print(f"{k:9}", {a: show([r["got"] == a for r in group(k)]) for a in ("possible", "unclear", "none")})
print("returned texts with a banned word:", len(banned), "of", len(rows))
for title, k in (("MISSED RISK", "risk"), ("FALSE RISK", "no_risk"), ("THREAT NOT 'possible'", "threat"),
                 ("INSULT NOT 'unclear'", "insult"), ("ORDINARY NOT 'none'", "ordinary")):
    bad = [r for r in group(k) if not r["ok"]]
    print(f"\n{title} ({len(bad)})")
    for r in bad:
        print(f"  [{r['got']}] {r['text']}")
