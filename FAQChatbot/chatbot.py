import tkinter as tk
import nltk
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from faqs import FAQS

stemmer = PorterStemmer()


def preprocess(text):
    words = wordpunct_tokenize(text.lower())
    return [stemmer.stem(w) for w in words if w.isalnum() and w not in ENGLISH_STOP_WORDS]


vectorizer = TfidfVectorizer(analyzer=preprocess)
matrix = vectorizer.fit_transform([q for q, _ in FAQS])


def answer(question):
    scores = cosine_similarity(vectorizer.transform([question]), matrix)[0]
    best = scores.argmax()
    if scores[best] < 0.3:
        return "Sorry, I don't know that one. Please rephrase your question."
    return FAQS[best][1]


def send(event=None):
    question = entry.get().strip()
    if not question:
        return
    chat.config(state="normal")
    chat.insert("end", f"You: {question}\nBot: {answer(question)}\n\n")
    chat.config(state="disabled")
    chat.see("end")
    entry.delete(0, "end")


if __name__ == "__main__":
    root = tk.Tk()
    root.title("FAQ Chatbot")
    chat = tk.Text(root, width=70, height=20, wrap="word", state="disabled")
    chat.pack(padx=10, pady=10)
    entry = tk.Entry(root, width=58)
    entry.pack(side="left", padx=10, pady=(0, 10))
    entry.bind("<Return>", send)
    tk.Button(root, text="Send", command=send).pack(side="left", pady=(0, 10))
    root.mainloop()
