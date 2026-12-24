import os, tempfile
from bot import FAQBot

bot = FAQBot(log_file=os.path.join(tempfile.mkdtemp(), "u.txt"))

CASES = {
    "what is pip": "pip is the package installer",
    "who made python": "Guido",
    "who is the creator of python?": "Guido",
    "how can i install python": "installer",
    "is python free": "free and open source",
    "difference between list and tuple": "mutable",
    "how to handle exceptions": "try/except",
    "explain inheritance": "reuse and extend",
    "which editor is best": "VS Code",
    "how do i open a text file": "open('file.txt')",
    "tell me about numpy": "NumPy is a library",
    "how long to learn python": "2 to 3 months",
    "whats a tupel": "unchangeable",
}

def test_matching():
    wrong = [(q, bot.ask(q)["answer"][:50]) for q, k in CASES.items() if k not in bot.ask(q)["answer"]]
    assert not wrong, wrong

def test_intents():
    assert bot.ask("hello")["kind"] == "intent"
    assert bot.ask("thanks")["kind"] == "intent"
    assert "Basics" in bot.ask("help")["answer"]

def test_unknown_gives_suggestions_and_logs():
    r = bot.ask("what is the capital of france")
    assert r["kind"] == "unknown"
    assert open(bot.log_file).read().strip()

def test_empty():
    assert bot.ask("   ")["kind"] == "empty"

def test_add_faq():
    import json, shutil
    d = tempfile.mkdtemp(); f = os.path.join(d, "f.json")
    shutil.copy(os.path.join(os.path.dirname(__file__), "faqs.json"), f)
    b = FAQBot(f, log_file=os.path.join(d, "u.txt"))
    b.add_faq("What is Flask?", "Flask is a lightweight web framework.")
    assert "lightweight web" in b.ask("what is flask")["answer"]
