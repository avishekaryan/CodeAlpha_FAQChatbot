# FAQ Chatbot
CodeAlpha AI Internship - Task 2

A customer-support chatbot for a fictional online store (ShopEase). It answers questions by matching them
to a knowledge base of 40 FAQs (7 categories) using NLP, and has a web chat interface.

## NLP pipeline (NLTK + scikit-learn)
1. **Preprocessing** (`nlp.py`): lowercase -> contraction expansion -> phrase/slang normalisation ("send back" -> return, "cod" -> cash on delivery) -> NLTK tokenisation -> **spelling correction** against the FAQ vocabulary -> NLTK stop-word removal (negations kept) -> **WordNet lemmatisation** -> domain synonym mapping
2. **Retrieval** (`matcher.py`): every FAQ has a main question plus paraphrase variants. Each form is vectorised with **TF-IDF** (word 1-2 grams) and **character n-grams** (robust to typos); the **cosine similarity** of the query against each form is combined and the best form per FAQ wins
3. **Confidence**: similarity x *vocabulary coverage* (share of the query's words the knowledge base knows). Off-topic questions contain many unknown words, so they are rejected even if two words happen to match
4. **Response policy**: high confidence -> answer + related questions; medium -> answer framed as "I think you're asking..." + alternatives; low -> polite fallback with suggestions and support contacts

## Measured quality (`python evaluate.py`, held-out test set of 62 queries incl. typos and off-topic questions)
| System | Top-1 | Top-3 | Off-topic rejected |
|---|---|---|---|
| Raw TF-IDF, no NLP | 65.4% | 84.6% | 60% |
| + stop words & lemmatisation | 67.3% | 86.5% | 70% |
| + synonyms & spell correction | 94.2% | 98.1% | 50% |
| + character n-grams | 94.2% | 96.2% | 50% |
| + coverage confidence (final) | **94.2%** | **96.2%** | **100%** |

Weights/thresholds were tuned only on a separate dev set (`python evaluate.py --tune`). Full report incl. the remaining errors: `EVALUATION.md`.

## Features
Chat UI with typing indicator, suggestion chips, topic browser, thumbs up/down feedback, dark mode and saved transcript - small-talk handling (greeting, thanks, human agent, help) - SQLite logging of every query - `/api/stats` analytics (fallback rate, top FAQs, unanswered questions, helpful rate) - admin endpoint to add FAQs at runtime (`ADMIN_TOKEN`) - 18 automated tests including a quality regression guard.

## Run
```bash
pip install -r requirements.txt
python app.py        # http://127.0.0.1:5001   (NLTK data downloads automatically on first run)
python evaluate.py   # accuracy report
pytest
```
Add your own FAQs by editing `data/faqs.csv` (columns: id, category, question, answer, variants separated by `|`).
