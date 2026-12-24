import os, shutil
import pytest
from chatbot import ChatBot
from evaluate import evaluate, load
from matcher import Config, DATA_DIR, FAQMatcher, load_faqs
from nlp import Preprocessor

@pytest.fixture(scope="module")
def faqs(): return load_faqs()

@pytest.fixture(scope="module")
def matcher(faqs): return FAQMatcher(faqs)

@pytest.fixture
def bot(matcher): return ChatBot(matcher=matcher)

# ---------- NLP pipeline ----------
def test_preprocessing_steps():
    p = Preprocessor(vocab={"order", "track", "refund", "password"})
    assert p.tokens("How can I TRACK my orders?") == ["track", "order"]            # stop words, lemma
    assert "refund" in p.tokens("wher is my refnd")                                 # spell correction
    assert p.tokens("I don't want it") == ["not"] or "not" in p.tokens("I don't want it")   # negation kept
    assert "return" in p.tokens("I want to send it back")                           # phrase normalisation
    assert p.tokens("") == []

def test_synonyms_map_to_same_concept(matcher):
    assert matcher.pre.tokens("postage") == matcher.pre.tokens("shipping") == ["ship"]

# ---------- retrieval quality (regression guard: fails if the system gets worse) ----------
def test_quality_on_heldout_test_set(matcher):
    m = evaluate(matcher, load("eval_test.csv"))
    assert m["top1"] >= 0.90 and m["top3"] >= 0.94 and m["oos_rejected"] >= 0.90 and m["answered"] >= 0.90

def test_every_faq_finds_itself(matcher, faqs):
    for f in faqs:
        assert matcher.rank(f["question"], 1)[0][0] == f["id"], f["question"]

# ---------- chat behaviour ----------
def test_high_confidence_answer(bot):
    r = bot.reply("how can I track my order")
    assert r["type"] == "faq" and "Track" in r["answer"] and len(r["related"]) == 3

def test_typo_tolerance(bot):
    assert "reset link" in bot.reply("i forgt my pasword")["answer"]

def test_out_of_scope_falls_back(bot):
    r = bot.reply("what is the capital of France")
    assert r["type"] == "fallback" and r["suggestions"] and "support@shopease" in r["answer"]

def test_smalltalk(bot):
    assert bot.reply("hello")["type"] == "smalltalk"
    assert bot.reply("thanks!")["type"] == "smalltalk"
    assert "Orders" in bot.reply("help")["answer"]
    assert "1-800" in bot.reply("let me talk to a human agent")["answer"]

def test_smalltalk_does_not_hijack_real_questions(bot):
    assert bot.reply("hello, how do I cancel my order")["type"] in ("faq", "clarify")

@pytest.mark.parametrize("msg", ["", "   ", "x" * 501])
def test_rejects_bad_input(bot, msg):
    with pytest.raises(ValueError): bot.reply(msg)

def test_feedback_and_stats(bot):
    a = bot.reply("how do I return a product")
    bot.reply("tell me a joke")
    bot.feedback(a["id"], True)
    s = bot.stats()
    assert s["total_queries"] == 2 and s["feedback_count"] == 1 and s["helpful_rate"] == 1.0
    assert s["fallback_rate"] == 0.5 and "tell me a joke" in s["recent_unanswered"]
    with pytest.raises(KeyError): bot.feedback(999, True)

def test_add_faq_updates_knowledge(tmp_path):
    f = tmp_path / "faqs.csv"; shutil.copy(os.path.join(DATA_DIR, "faqs.csv"), f)
    b = ChatBot(faq_file=str(f))
    assert b.reply("do you sell gift cards")["type"] == "fallback"
    b.add_faq("Products", "Do you sell gift cards?", "Yes, gift cards from 10 to 500 dollars are available.", ["Buy a gift voucher for a friend"])
    assert "gift cards from 10" in b.reply("do you sell gift cards")["answer"]
    assert len(load_faqs(str(f))) == 41
    with pytest.raises(ValueError): b.add_faq("X", "do you sell gift cards?", "dup")

# ---------- HTTP API ----------
@pytest.fixture
def client(bot):
    from app import create_app
    return create_app(bot).test_client()

def test_api_chat_and_errors(client):
    r = client.post("/api/chat", json={"message": "do you ship internationally", "session": "s1"})
    assert r.status_code == 200 and "countries" in r.json["answer"]
    assert client.post("/api/chat", json={"message": ""}).status_code == 400
    assert client.post("/api/chat", data="garbage").status_code == 400

def test_api_feedback_stats_faqs(client):
    mid = client.post("/api/chat", json={"message": "refund time"}).json["id"]
    assert client.post("/api/feedback", json={"id": mid, "helpful": False}).status_code == 200
    assert client.post("/api/feedback", json={"id": 9999, "helpful": True}).status_code == 400
    assert client.get("/api/stats").json["feedback_count"] == 1
    assert set(client.get("/api/faqs").json) == {"Orders", "Shipping", "Returns & Refunds", "Payments", "Account", "Products", "Support"}

def test_api_admin_requires_token(client, monkeypatch):
    body = {"category": "Products", "question": "Q?", "answer": "A."}
    assert client.post("/api/admin/faq", json=body).status_code == 403
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    assert client.post("/api/admin/faq", json=body, headers={"X-Admin-Token": "wrong"}).status_code == 403

def test_ui_served(client):
    assert b"ShopEase Assistant" in client.get("/").data
