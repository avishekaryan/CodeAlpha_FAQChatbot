# Chatbot evaluation

FAQs: 40 | dev queries: 45 (tuning only) | held-out test queries: 62

## Ablation on the held-out test set

| System | Top-1 | Top-3 | In-scope answered | Out-of-scope rejected | ms/query |
|---|---|---|---|---|---|
| 1. Raw word TF-IDF (no NLP) | 65.4% | 84.6% | 75% | 60% | 1.0 |
| 2. + stop words & lemmatisation | 67.3% | 86.5% | 79% | 70% | 1.1 |
| 3. + synonyms & spell correction | 94.2% | 98.1% | 92% | 50% | 1.9 |
| 4. + character n-grams (hybrid) | 94.2% | 96.2% | 98% | 50% | 3.5 |
| 5. + vocabulary-coverage confidence (full system) | 94.2% | 96.2% | 96% | 100% | 3.5 |

Final configuration: `Config(preprocess=True, synonyms=True, spell=True, use_char=True, use_answer=True, w_word=0.55, w_char=0.45, w_answer=0.0, t_high=0.55, t_low=0.35, coverage_power=1.0)`

## Remaining errors of the full system

- "package is missing, what should I do" -> expected "What if my package is delayed or lost?", got "I did not receive an order confirmation email. What should I do?" (score 0.42)
- "tell me about returns" -> expected "What is your return policy?", got "How do I return a product?" (score 1.0)
- "can I pay with PayPal or debit card" -> expected "Which payment methods do you accept?", got "My payment failed but money was deducted. What now?" (score 0.26)
