# FAQ Chatbot (CodeAlpha AI Internship - Task 2)

Chatbot that answers Python FAQs using NLP.

## Pipeline
1. FAQs stored in `faqs.json` (30 questions, 8 categories)
2. **Preprocessing (NLTK):** lowercase, tokenize, remove punctuation and stop words, synonym mapping, Porter stemming
3. **TF-IDF** vectors with unigrams + bigrams (scikit-learn)
4. **Cosine similarity** between the user question and every FAQ; best match above a threshold is returned
5. Fallbacks: fuzzy matching for typos, "did you mean" suggestions, unanswered questions logged to `unanswered.txt`

## Extra features
Intent handling (greeting, thanks, help, bye), confidence score, add FAQs at runtime (`bot.add_faq`), GUI chat window with quick-reply buttons, terminal mode, unit tests.

## Run
    pip install -r requirements.txt
    python app.py      # GUI
    python cli.py      # terminal
    pytest
