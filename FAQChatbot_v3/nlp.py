"""Text preprocessing pipeline (NLTK).

raw text -> lowercase -> contraction expansion -> phrase/slang normalisation -> tokenisation
         -> spelling correction (against the FAQ vocabulary) -> stop-word removal
         -> lemmatisation (WordNet) -> domain synonym mapping
"""
import difflib
import re

import nltk

for _pkg, _path in (("punkt_tab", "tokenizers/punkt_tab"), ("stopwords", "corpora/stopwords"),
                    ("wordnet", "corpora/wordnet")):
    try:
        nltk.data.find(_path)
    except LookupError:
        try:
            nltk.download(_pkg, quiet=True)
        except Exception:  # offline: fall back below
            pass

try:
    from nltk.corpus import stopwords as _sw
    _STOP = set(_sw.words("english"))
except Exception:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _STOP
    _STOP = set(_STOP)

try:
    from nltk.stem import WordNetLemmatizer
    _wnl = WordNetLemmatizer()
    _wnl.lemmatize("tests")
except Exception:
    _wnl = None
    from nltk.stem import PorterStemmer
    _porter = PorterStemmer()

# keep negations; drop conversational filler
STOP = (_STOP - {"not", "no", "nor", "against", "off", "out", "over", "under", "after", "before", "back", "again", "free"}) | {
    "please", "plz", "pls", "tell", "want", "need", "would", "like", "could", "hello", "hi", "hey", "thanks",
    "thank", "know", "get", "also", "shopease", "site", "website", "kindly", "wanna", "gonna", "let", "just", "much", "many"}

CONTRACTIONS = [(r"won't", "will not"), (r"can't", "can not"), (r"cannot", "can not"), (r"n't", " not"),
                (r"'re", " are"), (r"'m", " am"), (r"'ll", " will"), (r"'ve", " have"), (r"'d", " would"),
                (r"what's", "what is"), (r"it's", "it is"), (r"that's", "that is"), (r"let's", "let us")]
SLANG = {"u": "you", "ur": "your", "hw": "how", "r": "are", "pls": "please", "plz": "please", "thx": "thanks",
         "wanna": "want", "abt": "about", "wat": "what", "cod": "cash on delivery", "emi": "instalment",
         "bnpl": "instalment", "info": "information", "acct": "account", "msg": "message", "ya": "you"}
PHRASES = [(r"\bsend(ing)? (\w+ ){0,3}back\b", "return"), (r"\bmoney back\b", "refund"),
           (r"\bget my money\b", "refund"), (r"\bpay(ing)? back\b", "refund"), (r"\bsold out\b", "out stock"),
           (r"\bback in stock\b", "restock"), (r"\bavailable again\b", "restock"), (r"\bcome[s]? back\b", "restock"),
           (r"\bstop sending( me)?\b", "unsubscribe"), (r"\bopt out\b", "unsubscribe"), (r"\bsign ?up\b", "register"),
           (r"\blog ?in\b", "login"), (r"\bsign ?in\b", "login"), (r"\bcustomer (service|care)\b", "customer support"),
           (r"\b(let me know|tell me when|inform me|alert me)\b", "notify"), (r"\bwalk into\b", "visit"),
           (r"\bmonthly installments?\b", "instalment"), (r"\bpay later\b", "instalment"),
           (r"\bcash on delivery\b", "cashondelivery"), (r"\bsame[- ]day\b", "sameday"), (r"\be-?mail\b", "email"),
           (r"\bpromo(tional)? (code|emails?)\b", lambda m: "coupon" if m.group(2) == "code" else "newsletter email"),
           (r"\bwrong (address|delivery address)\b", "wrong address"), (r"\bshipping address\b", "address"),
           (r"\bhelp (team|desk|line)\b", "support"), (r"\bhelpline\b", "support")]
# lemma -> canonical term (domain thesaurus)
SYNONYMS = {"purchase": "order", "buy": "order", "bought": "order", "checkout": "order",
             "deliver": "ship", "delivery": "ship", "dispatch": "ship", "parcel": "ship", "package": "ship", "shipment": "ship",
             "shipping": "ship", "postage": "ship", "courier": "ship", "arrive": "ship", "late": "delay", "delayed": "delay",
             "price": "cost", "fee": "cost", "charge": "cost", "rate": "cost", "spend": "cost",
             "payment": "pay", "paid": "pay", "money": "refund", "reimburse": "refund",
             "cancellation": "cancel", "swap": "exchange", "replace": "exchange", "replacement": "exchange",
             "broken": "damage", "defective": "damage", "faulty": "damage", "damaged": "damage", "incorrect": "wrong",
             "promo": "coupon", "voucher": "coupon", "discount": "coupon", "passcode": "password",
             "remove": "delete", "close": "delete", "deactivate": "delete", "erase": "delete",
             "availability": "stock", "inventory": "stock", "available": "stock", "guarantee": "warranty",
             "genuine": "authentic", "original": "authentic", "counterfeit": "authentic", "fake": "authentic",
             "reach": "contact", "phone": "contact", "call": "contact", "helpdesk": "support", "assistance": "support",
             "shop": "store", "outlet": "store", "showroom": "store", "retail": "store", "visit": "store",
             "missing": "lost", "abroad": "international", "overseas": "international", "foreign": "international", "internationally": "international",
             "country": "international", "bill": "invoice", "receipt": "invoice", "installment": "instalment",
             "register": "create", "join": "create", "profile": "account", "bug": "problem", "issue": "problem",
             "report": "problem", "suggestion": "feedback", "secure": "safe", "protect": "safe", "encrypt": "safe",
             "safety": "safe", "protected": "safe", "refunded": "refund", "debited": "deduct", "deducted": "deduct",
             "left": "deduct", "edit": "modify", "change": "modify", "update": "modify",
             "sameday": "sameday", "express": "sameday", "item": "product", "goods": "product"}
KEEP_SHORT = {"no", "not", "cod", "emi", "sms", "otp", "gst", "vat"}


class Preprocessor:
    def __init__(self, vocab=None, lemmatize=True, synonyms=True, spell=True, stopwords=True):
        self.vocab = sorted(vocab) if vocab else []
        self.vocab_set = set(self.vocab)
        self.opts = dict(lemmatize=lemmatize, synonyms=synonyms, spell=spell, stopwords=stopwords)

    # ----- steps -----
    @staticmethod
    def normalise(text):
        t = text.lower().replace("\u2019", "'")
        for pat, rep in CONTRACTIONS:
            t = re.sub(pat, rep, t)
        t = re.sub(r"https?://\S+|\S+@\S+", " ", t)
        return t

    @staticmethod
    def tokenize(text):
        try:
            toks = nltk.word_tokenize(text)
        except LookupError:
            toks = re.findall(r"[a-z0-9]+", text)
        return [t for t in toks if re.fullmatch(r"[a-z0-9]+", t)]

    def correct(self, tok):
        if (not self.vocab or tok in self.vocab_set or tok in STOP or tok in SLANG or tok in SYNONYMS
                or len(tok) < 4 or tok.isdigit()):
            return tok
        m = difflib.get_close_matches(tok, self.vocab, n=1, cutoff=0.8)
        return m[0] if m else tok

    @staticmethod
    def lemma(tok):
        if _wnl is None:
            return _porter.stem(tok)
        v = _wnl.lemmatize(tok, "v")
        if v != tok:
            return v
        return _wnl.lemmatize(tok, "n")

    # ----- pipeline -----
    def tokens(self, text):
        t = self.normalise(text)
        if self.opts["synonyms"]:
            for pat, rep in PHRASES:
                t = re.sub(pat, rep, t)
        out = []
        for tok in self.tokenize(t):
            tok = " ".join(SLANG[tok].split()) if tok in SLANG else tok
            for piece in tok.split():
                if self.opts["spell"]:
                    piece = self.correct(piece)
                if self.opts["stopwords"] and piece in STOP:
                    continue
                if self.opts["lemmatize"]:
                    piece = self.lemma(piece)
                if self.opts["synonyms"]:
                    piece = SYNONYMS.get(piece, piece)
                out.append(piece)
        return out

    def __call__(self, text):
        return " ".join(self.tokens(text))


def surface_vocab(texts):
    """Every plain word found in the FAQ corpus (used by the spelling corrector)."""
    words = set()
    for t in texts:
        words.update(re.findall(r"[a-z]{4,}", t.lower()))
    return words
