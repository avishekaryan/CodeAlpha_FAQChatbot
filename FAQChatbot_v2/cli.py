"""Terminal version: python cli.py"""
from bot import FAQBot

bot = FAQBot()
print("Python FAQ Bot - type 'help' for topics, 'quit' to exit.")
while True:
    q = input("You: ")
    r = bot.ask(q)
    print("Bot:", r["answer"])
    if r["kind"] == "answer":
        print(f"     (matched: '{r['matched']}', confidence {r['confidence']:.0%})")
    if r["suggestions"]:
        print("     Did you mean:", " | ".join(r["suggestions"]))
    if r["kind"] == "intent" and "Goodbye" in r["answer"]:
        break
