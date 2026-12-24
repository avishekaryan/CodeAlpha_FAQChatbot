"""Measure chatbot quality.   python evaluate.py            -> report on held-out test set
                              python evaluate.py --tune     -> grid-search weights/thresholds on the dev set first
Writes EVALUATION.md. The dev set is for tuning, the test set is never used for tuning."""
import argparse
import csv
import itertools
import os
import time
from dataclasses import replace

from matcher import DATA_DIR, Config, FAQMatcher, load_faqs


def load(name):
    with open(os.path.join(DATA_DIR, name), newline="", encoding="utf-8") as f:
        return [(r["query"], int(r["expected_id"])) for r in csv.DictReader(f)]


def evaluate(matcher, rows):
    inscope = [(q, e) for q, e in rows if e]
    oos = [(q, e) for q, e in rows if not e]
    top1 = top3 = confident = 0
    errors = []
    t0 = time.perf_counter()
    for q, e in inscope:
        r, _, conf = matcher.assess(q, 3)
        ids = [i for i, _ in r]
        top1 += ids[0] == e
        top3 += e in ids
        confident += matcher.level(conf) != "low"
        if ids[0] != e:
            errors.append((q, matcher.by_id[e]["question"], matcher.by_id[ids[0]]["question"], round(conf, 2)))
    rejected = sum(matcher.level(matcher.assess(q, 1)[2]) == "low" for q, _ in oos)
    ms = (time.perf_counter() - t0) / max(1, len(inscope)) * 1000
    n = len(inscope)
    return {"n": n, "top1": top1 / n, "top3": top3 / n, "answered": confident / n,
            "oos_n": len(oos), "oos_rejected": rejected / len(oos) if oos else 0.0, "ms": ms, "errors": errors}


def fmt(m):
    return f"{m['top1']:.1%} | {m['top3']:.1%} | {m['answered']:.0%} | {m['oos_rejected']:.0%} | {m['ms']:.1f}"


def tune(faqs, dev):
    best, best_key = Config(), None
    for w_word, w_ans, t_high, t_low in itertools.product((0.4, 0.55, 0.7), (0.0,), (0.55,), (0.20, 0.25, 0.30, 0.35, 0.40)):
        cfg = replace(Config(), w_word=w_word, w_char=1 - w_word, w_answer=w_ans, t_high=t_high, t_low=t_low)
        m = evaluate(FAQMatcher(faqs, cfg), dev)
        # maximise accuracy first, then reject out-of-scope, then answer rate
        key = (round(m["top1"], 3), round(m["oos_rejected"], 3), round(m["answered"], 3), round(m["top3"], 3))
        if best_key is None or key > best_key:
            best, best_key = cfg, key
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()
    faqs, dev, test = load_faqs(), load("eval_dev.csv"), load("eval_test.csv")
    cfg = tune(faqs, dev) if args.tune else Config()
    if args.tune:
        print("Tuned on dev set:", cfg)

    ablation = [
        ("1. Raw word TF-IDF (no NLP)", Config(preprocess=False, synonyms=False, spell=False, use_char=False, use_answer=False, coverage_power=0)),
        ("2. + stop words & lemmatisation", Config(preprocess=True, synonyms=False, spell=False, use_char=False, use_answer=False, coverage_power=0)),
        ("3. + synonyms & spell correction", Config(preprocess=True, synonyms=True, spell=True, use_char=False, use_answer=False, coverage_power=0)),
        ("4. + character n-grams (hybrid)", replace(cfg, coverage_power=0)),
        ("5. + vocabulary-coverage confidence (full system)", cfg),
    ]
    lines = ["# Chatbot evaluation", "",
             f"FAQs: {len(faqs)} | dev queries: {len(dev)} (tuning only) | held-out test queries: {len(test)}", "",
             "## Ablation on the held-out test set", "",
             "| System | Top-1 | Top-3 | In-scope answered | Out-of-scope rejected | ms/query |", "|---|---|---|---|---|---|"]
    full = None
    for name, c in ablation:
        m = evaluate(FAQMatcher(faqs, c), test)
        lines.append(f"| {name} | {fmt(m)} |")
        full = m
    lines += ["", f"Final configuration: `{cfg}`", "", "## Remaining errors of the full system", ""]
    lines += [f"- \"{q}\" -> expected \"{e}\", got \"{g}\" (score {s})" for q, e, g, s in full["errors"]] or ["- none"]
    report = "\n".join(lines)
    print(report)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "EVALUATION.md"), "w", encoding="utf-8") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
