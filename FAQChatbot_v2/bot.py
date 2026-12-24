"""FAQ chatbot engine: NLTK preprocessing + TF-IDF + cosine similarity.
Extras: synonym expansion, intent handling, top-N suggestions, fuzzy fallback,
unanswered-question log, runtime FAQ adding."""
import difflib
import json
import os
import random
import re
from datetime import datetime

from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = os.path.dirname(os.path.abspath(__file__))
FAQ_FILE = os.path.join(BASE, "faqs.json")
UNANSWERED_LOG = os.path.join(BASE, "unanswered.txt")

# Keep words that matter for meaning even though they are "stop words"
KEEP = {"not", "no", "difference", "between"}
STOP = set(ENGLISH_STOP_WORDS) - KEEP | {"python"}  # 'python' appears in every FAQ, so it carries no signal

SYNONYMS = {
    "made": "create", "invented": "create", "inventor": "create",
    "creator": "create", "founder": "create", "author": "create", "developer": "create",
    "setup": "install", "download": "install", "installation": "install", "installing": "install",
    "cost": "free", "price": "free", "paid": "free", "money": "free",
    "bug": "error", "mistake": "error", "problem": "error", "fail": "error",
    "exception": "error", "exceptions": "error",
    "editor": "ide", "software": "ide",
    "execute": "run", "launch": "run", "start": "run",
    "open": "read", "load": "read", "save": "write",
    "dict": "dictionary", "func": "function", "method": "function",
    "env": "virtual", "venv": "virtual", "package": "pip", "module": "library", "libraries": "library",
    "ml": "machine", "ai": "machine", "learn": "learning",
}

INTENTS = {
    "greeting": (r"\b(hi|hello|hey|namaste|good (morning|afternoon|evening))\b",
                 ["Hello! Ask me anything about Python.", "Hi there! What would you like to know about Python?"]),
    "thanks": (r"\b(thanks|thank you|thx|great|awesome)\b", ["You're welcome!", "Happy to help!"]),
    "bye": (r"\b(bye|goodbye|see you|exit|quit)\b", ["Goodbye! Happy coding."]),
    "help": (r"\b(help|what can you do|topics)\b", None),  # filled dynamically
}

_stem = PorterStemmer()


def preprocess(text):
    """lowercase -> tokenize -> drop punctuation/stop words -> synonyms -> stem"""
    tokens = [t for t in wordpunct_tokenize(text.lower()) if t.isalnum()]
    out = []
    for t in tokens:
        t = SYNONYMS.get(t, t)
        if t in STOP:
            continue
        out.append(_stem.stem(t))
    return out


class FAQBot:
    def __init__(self, faq_file=FAQ_FILE, threshold=0.30, log_file=UNANSWERED_LOG):
        self.faq_file, self.threshold, self.log_file = faq_file, threshold, log_file
        with open(faq_file, encoding="utf-8") as f:
            self.faqs = json.load(f)
        self._fit()

    def _fit(self):
        self.vectorizer = TfidfVectorizer(analyzer=lambda s: self._ngrams(preprocess(s)))
        self.matrix = self.vectorizer.fit_transform([f["question"] for f in self.faqs])

    @staticmethod
    def _ngrams(tokens):
        return tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]  # unigrams + bigrams

    def categories(self):
        return sorted({f["category"] for f in self.faqs})

    def intent(self, text):
        for name, (pattern, replies) in INTENTS.items():
            if re.search(pattern, text.lower()) and len(text.split()) <= 5:
                if name == "help":
                    return "I can answer questions about: " + ", ".join(self.categories()) + "."
                return random.choice(replies)
        return None

    def rank(self, question, n=3):
        """Return top-n [(score, faq)]"""
        scores = cosine_similarity(self.vectorizer.transform([question]), self.matrix)[0]
        best = scores.argsort()[::-1][:n]
        return [(float(scores[i]), self.faqs[i]) for i in best]

    def ask(self, question):
        """Return dict(answer, confidence, matched, suggestions, kind)."""
        question = (question or "").strip()
        if not question:
            return {"kind": "empty", "answer": "Please type a question.", "confidence": 0, "matched": None, "suggestions": []}
        reply = self.intent(question)
        if reply:
            return {"kind": "intent", "answer": reply, "confidence": 1.0, "matched": None, "suggestions": []}

        ranked = self.rank(question)
        score, faq = ranked[0]
        if score >= self.threshold:
            return {"kind": "answer", "answer": faq["answer"], "confidence": score,
                    "matched": faq["question"], "suggestions": []}

        # fuzzy fallback for typos ("whats a tupel")
        closest = difflib.get_close_matches(question.lower(), [f["question"].lower() for f in self.faqs], n=1, cutoff=0.8)
        if closest:
            f = next(x for x in self.faqs if x["question"].lower() == closest[0])
            return {"kind": "answer", "answer": f["answer"], "confidence": 0.5,
                    "matched": f["question"], "suggestions": []}

        self._log_unanswered(question)
        sug = [f["question"] for s, f in ranked if s > 0.05]
        return {"kind": "unknown", "answer": "Sorry, I couldn't find a good match.",
                "confidence": score, "matched": None, "suggestions": sug}

    def _log_unanswered(self, q):
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M} | {q}\n")

    def add_faq(self, question, answer, category="Custom"):
        self.faqs.append({"category": category, "question": question, "answer": answer})
        with open(self.faq_file, "w", encoding="utf-8") as f:
            json.dump(self.faqs, f, indent=1, ensure_ascii=False)
        self._fit()
