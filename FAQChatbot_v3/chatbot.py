"""Chat engine: FAQ matching + small talk + confidence handling + SQLite logging and analytics."""
import re
import sqlite3
import threading

from matcher import FAQ_FILE, FAQMatcher, load_faqs, save_faqs

SMALLTALK = [
    ("greeting", r"^(hi|hello|hey|namaste|good (morning|afternoon|evening)|yo)\b", "Hello! I'm the ShopEase assistant. Ask me about orders, shipping, returns, payments, your account or products."),
    ("thanks", r"\b(thanks|thank you|thx|cheers|great|awesome|perfect)\b", "You're welcome! Is there anything else I can help with?"),
    ("bye", r"\b(bye|goodbye|see you|that is all|that's all)\b", "Goodbye! Have a great day."),
    ("human", r"\b(human|agent|real person|representative|speak to someone|talk to someone)\b", "I'll point you to our team: live chat on the website, support@shopease.example, or 1-800-555-0199 (8 AM - 10 PM)."),
    ("identity", r"\b(who are you|what are you|your name|are you a (bot|robot))\b", "I'm ShopEase's FAQ assistant, a bot built with NLP. I match your question to our knowledge base."),
    ("help", r"^(help|menu|topics|what can you (do|answer))\b", None),
]
FALLBACK = ("Sorry, I couldn't find an answer to that. Try rephrasing, pick one of the suggestions, or contact "
            "support at support@shopease.example.")


class ChatBot:
    def __init__(self, faq_file=FAQ_FILE, db_path=":memory:", matcher=None):
        self.faq_file = faq_file
        self.matcher = matcher or FAQMatcher(load_faqs(faq_file))
        self._lock = threading.Lock()
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS queries (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT CURRENT_TIMESTAMP,
                session TEXT, query TEXT, matched_id INTEGER, confidence REAL, level TEXT, type TEXT);
            CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT CURRENT_TIMESTAMP,
                query_id INTEGER UNIQUE, helpful INTEGER);""")

    # ---------- helpers ----------
    def categories(self):
        seen = {}
        for f in self.matcher.faqs:
            seen.setdefault(f["category"], []).append({"id": f["id"], "question": f["question"]})
        return seen

    def _log(self, session, query, matched_id, conf, level, kind):
        with self._lock:
            cur = self.db.execute("INSERT INTO queries (session, query, matched_id, confidence, level, type) VALUES (?,?,?,?,?,?)",
                                  (session, query, matched_id, round(conf, 3), level, kind))
            self.db.commit()
            return cur.lastrowid

    def _smalltalk(self, text):
        t = text.lower().strip()
        if len(t.split()) > 8:
            return None
        for name, pattern, reply in SMALLTALK:
            if re.search(pattern, t):
                if name == "help":
                    reply = "I can help with: " + ", ".join(self.categories()) + ". Try asking e.g. \"How can I track my order?\""
                return name, reply
        return None

    # ---------- main entry ----------
    def reply(self, message, session="anon"):
        message = (message or "").strip()
        if not message:
            raise ValueError("Please type a question.")
        if len(message) > 500:
            raise ValueError("Please keep your question under 500 characters.")
        m = self.matcher.match(message)
        level, conf = m["level"], m["confidence"]

        if level != "high":
            small = self._smalltalk(message)
            if small:
                qid = self._log(session, message, None, 1.0, "high", "smalltalk")
                return {"id": qid, "type": "smalltalk", "answer": small[1], "confidence": 1.0, "level": "high",
                        "suggestions": [], "related": []}

        faq = m["faq"]
        if level == "low":
            qid = self._log(session, message, None, conf, level, "fallback")
            alts = [a["question"] for a in [{"question": faq["question"]}] + m["alternatives"]][:3]
            return {"id": qid, "type": "fallback", "answer": FALLBACK, "confidence": conf, "level": level,
                    "suggestions": alts, "related": [], "categories": list(self.categories())}

        kind = "faq" if level == "high" else "clarify"
        qid = self._log(session, message, faq["id"], conf, level, kind)
        return {"id": qid, "type": kind, "answer": faq["answer"], "matched_question": faq["question"],
                "category": faq["category"], "confidence": round(conf, 3), "level": level,
                "suggestions": [a["question"] for a in m["alternatives"][:2]] if level == "medium" else [],
                "related": [r["question"] for r in self.matcher.related(faq["id"])]}

    def feedback(self, query_id, helpful):
        with self._lock:
            row = self.db.execute("SELECT id FROM queries WHERE id=?", (query_id,)).fetchone()
            if not row:
                raise KeyError("Unknown message id.")
            self.db.execute("INSERT OR REPLACE INTO feedback (query_id, helpful) VALUES (?,?)", (query_id, int(bool(helpful))))
            self.db.commit()

    def stats(self):
        with self._lock:
            q = self.db
            total = q.execute("SELECT COUNT(*) FROM queries").fetchone()[0]
            by_type = {r["type"]: r["n"] for r in q.execute("SELECT type, COUNT(*) n FROM queries GROUP BY type")}
            avg = q.execute("SELECT AVG(confidence) FROM queries WHERE type IN ('faq','clarify')").fetchone()[0]
            top = [dict(r) for r in q.execute("SELECT matched_id id, COUNT(*) n FROM queries WHERE matched_id IS NOT NULL "
                                              "GROUP BY matched_id ORDER BY n DESC LIMIT 5")]
            unanswered = [r["query"] for r in q.execute("SELECT query FROM queries WHERE type='fallback' ORDER BY id DESC LIMIT 10")]
            fb = q.execute("SELECT COUNT(*) n, SUM(helpful) h FROM feedback").fetchone()
        for t in top:
            t["question"] = self.matcher.by_id[t["id"]]["question"]
        return {"total_queries": total, "by_type": by_type, "avg_confidence": round(avg, 3) if avg else None,
                "fallback_rate": round(by_type.get("fallback", 0) / total, 3) if total else 0,
                "top_faqs": top, "recent_unanswered": unanswered,
                "feedback_count": fb["n"], "helpful_rate": round(fb["h"] / fb["n"], 3) if fb["n"] else None}

    # ---------- admin ----------
    def add_faq(self, category, question, answer, variants=()):
        category, question, answer = category.strip(), question.strip(), answer.strip()
        if not (category and question and answer):
            raise ValueError("category, question and answer are required.")
        faqs = self.matcher.faqs
        if any(f["question"].lower() == question.lower() for f in faqs):
            raise ValueError("This question already exists.")
        new = {"id": max(f["id"] for f in faqs) + 1, "category": category, "question": question, "answer": answer,
               "variants": [v.strip() for v in variants if v.strip()]}
        faqs = faqs + [new]
        save_faqs(faqs, self.faq_file)
        self.matcher = FAQMatcher(faqs, self.matcher.cfg)
        return new["id"]
