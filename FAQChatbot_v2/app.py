"""Chat window for the FAQ bot (Tkinter)."""
import tkinter as tk
from tkinter import ttk

from bot import FAQBot


class ChatApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Python FAQ Chatbot")
        self.geometry("640x620")
        self.bot = FAQBot()

        self.chat = tk.Text(self, wrap="word", state="disabled", font=("Segoe UI", 11), padx=8, pady=8)
        self.chat.pack(fill="both", expand=True, padx=8, pady=8)
        self.chat.tag_config("user", foreground="#0b5394", justify="right", spacing1=6)
        self.chat.tag_config("bot", foreground="#222222", spacing1=6)
        self.chat.tag_config("meta", foreground="#888888", font=("Segoe UI", 9))

        self.sugg = ttk.Frame(self)
        self.sugg.pack(fill="x", padx=8)

        bottom = ttk.Frame(self)
        bottom.pack(fill="x", padx=8, pady=8)
        self.entry = ttk.Entry(bottom, font=("Segoe UI", 11))
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", lambda e: self.send())
        self.entry.focus()
        ttk.Button(bottom, text="Send", command=self.send).pack(side="left", padx=5)
        ttk.Button(bottom, text="Clear", command=self.clear).pack(side="left")

        self.say("bot", "Hi! I'm the Python FAQ bot. Type 'help' to see topics.")
        # quick-start buttons
        for q in ("What is Python?", "How do I install Python?", "What is a list?"):
            ttk.Button(self.sugg, text=q, command=lambda q=q: self.send(q)).pack(side="left", padx=2)

    def say(self, who, text, meta=None):
        self.chat.config(state="normal")
        prefix = "You: " if who == "user" else "Bot: "
        self.chat.insert("end", prefix + text + "\n", who)
        if meta:
            self.chat.insert("end", meta + "\n", "meta")
        self.chat.config(state="disabled")
        self.chat.see("end")

    def send(self, text=None):
        text = text or self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, "end")
        self.say("user", text)
        r = self.bot.ask(text)
        meta = f"matched: {r['matched']} ({r['confidence']:.0%})" if r["kind"] == "answer" else None
        self.say("bot", r["answer"], meta)
        for w in self.sugg.winfo_children():
            w.destroy()
        for s in r["suggestions"]:
            ttk.Button(self.sugg, text=s, command=lambda s=s: self.send(s)).pack(side="left", padx=2)

    def clear(self):
        self.chat.config(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.config(state="disabled")


if __name__ == "__main__":
    ChatApp().mainloop()
