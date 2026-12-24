"""Hybrid FAQ retrieval: word TF-IDF + character TF-IDF + answer-text TF-IDF, all with cosine similarity."""
import csv
import os
import re
from dataclasses import dataclass, field, replace

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp import Preprocessor, surface_vocab

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FAQ_FILE = os.path.join(DATA_DIR, "faqs.csv")


@dataclass
class Config:
    # pipeline switches (used by the ablation study in evaluate.py)
    preprocess: bool = True        # stop words + lemmatisation
    synonyms: bool = True
    spell: bool = True
    use_char: bool = True
    use_answer: bool = True
    # score weights
    w_word: float = 0.55
    w_char: float = 0.45
    w_answer: float = 0.0     # answer-text signal; tuning found it does not help on this data
    # decision thresholds
    t_high: float = 0.55      # >= : answer directly
    t_low: float = 0.35       # <  : fallback; in between: answer + 'did you mean'
    coverage_power: float = 1.0   # confidence = similarity * coverage**power (0 disables)


def load_faqs(path=FAQ_FILE):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["id"] = int(r["id"])
        r["variants"] = [v.strip() for v in r.get("variants", "").split("|") if v.strip()]
    return rows


def save_faqs(faqs, path=FAQ_FILE):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "question", "answer", "variants"])
        for r in faqs:
            w.writerow([r["id"], r["category"], r["question"], r["answer"], "|".join(r["variants"])])


class FAQMatcher:
    def __init__(self, faqs, config=None):
        self.cfg = config or Config()
        self.faqs = faqs
        self.by_id = {f["id"]: f for f in faqs}
        # every question form (main question + variants) is indexed separately; the best form wins
        self.forms, self.form_faq = [], []
        for f in faqs:
            for q in [f["question"]] + f["variants"]:
                self.forms.append(q)
                self.form_faq.append(f["id"])
        self.ids = [f["id"] for f in faqs]
        corpus_text = [f["question"] + " " + " ".join(f["variants"]) + " " + f["answer"] for f in faqs]
        c = self.cfg
        self.pre = Preprocessor(surface_vocab(corpus_text) if c.spell else None, lemmatize=c.preprocess,
                                synonyms=c.synonyms, spell=c.spell, stopwords=c.preprocess)
        form_proc = [self.pre(q) for q in self.forms]
        ans_proc = [self.pre(f["answer"]) for f in faqs]
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(form_proc + ans_proc)
        self.word_mat = self.word_vec.transform(form_proc)
        self.ans_mat = self.word_vec.transform(ans_proc)
        if c.use_char:
            self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(form_proc)
            self.char_mat = self.char_vec.transform(form_proc)
        self.form_index = {fid: [i for i, x in enumerate(self.form_faq) if x == fid] for fid in self.ids}

    def scores(self, query):
        """Return {faq_id: score in [0,1]}."""
        c = self.cfg
        q = self.pre(query)
        if not q.strip():
            return {fid: 0.0 for fid in self.ids}
        s_form = cosine_similarity(self.word_vec.transform([q]), self.word_mat)[0] * (c.w_word if c.use_char else 1.0)
        if c.use_char:
            s_form = s_form + cosine_similarity(self.char_vec.transform([q]), self.char_mat)[0] * c.w_char
        s_ans = cosine_similarity(self.word_vec.transform([q]), self.ans_mat)[0] if c.use_answer else np.zeros(len(self.ids))
        out = {}
        for k, fid in enumerate(self.ids):
            out[fid] = float(min(1.0, s_form[self.form_index[fid]].max() + c.w_answer * s_ans[k]))
        return out

    def rank(self, query, n=3):
        sc = self.scores(query)
        return sorted(sc.items(), key=lambda kv: -kv[1])[:n]

    def coverage(self, tokens):
        """Share of the query's content words that the FAQ knowledge base knows. Off-topic questions
        contain many unknown words, so a high similarity on the few shared words is not trusted."""
        if not tokens:
            return 0.0
        known = self.word_vec.vocabulary_
        return sum(t in known for t in tokens) / len(tokens)

    def assess(self, query, n=3):
        """Return (ranked [(id, score)], coverage, confidence)."""
        ranked = self.rank(query, n)
        cov = self.coverage(self.pre.tokens(query))
        conf = ranked[0][1] * (cov ** self.cfg.coverage_power if self.cfg.coverage_power else 1.0)
        return ranked, cov, conf

    def level(self, score):
        return "high" if score >= self.cfg.t_high else "medium" if score >= self.cfg.t_low else "low"

    def match(self, query, n=3):
        ranked, cov, conf = self.assess(query, n)
        top_id, top = ranked[0]
        return {"faq": self.by_id[top_id], "score": top, "confidence": conf, "coverage": cov, "level": self.level(conf),
                "alternatives": [{"id": i, "question": self.by_id[i]["question"], "score": s} for i, s in ranked[1:]],
                "tokens": self.pre.tokens(query)}

    def related(self, faq_id, n=3):
        """Other questions from the same category, most similar first."""
        cat = self.by_id[faq_id]["category"]
        others = [f for f in self.faqs if f["category"] == cat and f["id"] != faq_id]
        base = self.pre(self.by_id[faq_id]["question"])
        scored = sorted(others, key=lambda f: -cosine_similarity(self.word_vec.transform([base]),
                                                                  self.word_vec.transform([self.pre(f["question"])]))[0][0])
        return [{"id": f["id"], "question": f["question"]} for f in scored[:n]]
