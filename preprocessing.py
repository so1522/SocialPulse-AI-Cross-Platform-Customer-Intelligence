"""
preprocessing.py — Advanced NLP Text Preprocessing Pipeline
============================================================
Features:
  • Emoji → text conversion (via unicode character names)
  • Contraction expansion (can't → cannot, etc.)
  • Slang / abbreviation expansion (LOL → laugh, etc.)
  • NLTK WordNet Lemmatizer with graceful fallback
  • Negation scope handling: marks next 3 tokens after negation
  • Normalization of repeated characters (soooo → so)
"""

import re
import unicodedata

# ── Try to load NLTK lemmatizer (graceful fallback if not installed) ──
_LEMMATIZER = None
_USE_LEMMATIZER = False
try:
    from nltk.stem import WordNetLemmatizer
    from nltk.corpus import wordnet
    import nltk
    for _pkg in ["wordnet", "omw-1.4", "averaged_perceptron_tagger"]:
        try:
            nltk.data.find(f"corpora/{_pkg}")
        except LookupError:
            try:
                nltk.download(_pkg, quiet=True)
            except Exception:
                pass
    _test_lemma = WordNetLemmatizer()
    _test_lemma.lemmatize("running")
    _LEMMATIZER = _test_lemma
    _USE_LEMMATIZER = True
except Exception:
    _LEMMATIZER = None
    _USE_LEMMATIZER = False


# ── Contraction map ───────────────────────────────────────────────────
CONTRACTIONS = {
    "ain't": "am not", "aren't": "are not", "can't": "cannot",
    "can't've": "cannot have", "could've": "could have",
    "couldn't": "could not", "didn't": "did not", "doesn't": "does not",
    "don't": "do not", "hadn't": "had not", "hasn't": "has not",
    "haven't": "have not", "he'd": "he would", "he'll": "he will",
    "he's": "he is", "i'd": "i would", "i'll": "i will",
    "i'm": "i am", "i've": "i have", "isn't": "is not",
    "it's": "it is", "let's": "let us", "mightn't": "might not",
    "mustn't": "must not", "shan't": "shall not", "she'd": "she would",
    "she'll": "she will", "she's": "she is", "shouldn't": "should not",
    "that's": "that is", "there's": "there is", "they'd": "they would",
    "they'll": "they will", "they're": "they are", "they've": "they have",
    "wasn't": "was not", "we'd": "we would", "we'll": "we will",
    "we're": "we are", "we've": "we have", "weren't": "were not",
    "what'll": "what will", "what're": "what are", "what's": "what is",
    "what've": "what have", "where's": "where is", "who'll": "who will",
    "who's": "who is", "who've": "who have", "won't": "will not",
    "wouldn't": "would not", "you'd": "you would", "you'll": "you will",
    "you're": "you are", "you've": "you have",
}

# ── Slang / abbreviation map ──────────────────────────────────────────
SLANG = {
    "lol": "laugh", "lmao": "laugh", "rofl": "laugh",
    "omg": "oh my god", "wtf": "what the heck", "smh": "shaking my head",
    "imo": "in my opinion", "imho": "in my honest opinion",
    "tbh": "to be honest", "ngl": "not gonna lie",
    "irl": "in real life", "afk": "away from keyboard",
    "brb": "be right back", "gtg": "got to go",
    "dm": "direct message", "rt": "retweet",
    "ty": "thank you", "thx": "thanks",
    "np": "no problem", "nvm": "never mind",
    "ikr": "i know right", "idk": "i do not know",
    "fyi": "for your information",
    "asap": "as soon as possible", "atm": "at the moment",
    "gr8": "great", "l8r": "later", "b4": "before",
    "luv": "love", "u": "you", "r": "are", "ur": "your",
    "2": "to", "4": "for", "b": "be",
    "gonna": "going to", "wanna": "want to", "gotta": "got to",
    "kinda": "kind of", "sorta": "sort of", "lotsa": "lots of",
    "cuz": "because", "coz": "because", "cos": "because",
    "pls": "please", "plz": "please", "k": "okay",
}

# ── Stopwords (negations excluded) ───────────────────────────────────
_BASE_STOPWORDS = set("""
a an the and but or if as until while of at by for with about against
between into through during before after above below to from up down in
out on off over under again further then once here there all both each
few more most other some such than too very just being having do does
did doing will would could should may might shall am is are was were be
been what which who whom this that these those very just
""".split())

NEGATION_WORDS = {"no", "not", "nor", "never", "nothing", "nobody",
                  "nowhere", "neither", "without", "hardly", "barely",
                  "scarcely", "seldom", "rarely"}

STOPWORDS = _BASE_STOPWORDS - NEGATION_WORDS


def _emoji_to_text(text: str) -> str:
    """Convert emoji characters to their English description."""
    result = []
    for char in text:
        cp = ord(char)
        if (0x1F600 <= cp <= 0x1F64F or
                0x1F300 <= cp <= 0x1F5FF or
                0x1F680 <= cp <= 0x1F6FF or
                0x2600 <= cp <= 0x26FF or
                0x2700 <= cp <= 0x27BF or
                0xFE00 <= cp <= 0xFE0F):
            try:
                name = unicodedata.name(char, "").lower()
                if name:
                    result.append(name.replace("-", " ").replace("_", " "))
            except Exception:
                pass
        else:
            result.append(char)
    return "".join(result)


def _expand_contractions(text: str) -> str:
    pattern = re.compile(
        r'\b(' + '|'.join(re.escape(k) for k in CONTRACTIONS.keys()) + r')\b',
        re.IGNORECASE
    )
    def replace(m):
        return CONTRACTIONS.get(m.group(0).lower(), m.group(0))
    return pattern.sub(replace, text)


def _reduce_repeats(text: str) -> str:
    return re.sub(r'(.)\1{2,}', r'\1\1', text)


def _get_wordnet_pos(word: str):
    try:
        import nltk
        tag = nltk.pos_tag([word])[0][1][0].upper()
        tag_map = {'J': wordnet.ADJ, 'V': wordnet.VERB,
                   'N': wordnet.NOUN, 'R': wordnet.ADV}
        return tag_map.get(tag, wordnet.NOUN)
    except Exception:
        return None


def preprocess_text(text: str) -> str:
    """
    NLP preprocessing pipeline:
    1. Emoji to text description
    2. Lowercasing
    3. Contraction expansion
    4. Remove URLs, mentions, hashtag symbols
    5. Reduce repeated characters
    6. Expand slang
    7. Remove non-alphabetic characters
    8. Remove stopwords (preserving negations)
    9. Negation scope handling (window of 3)
    10. Lemmatization
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    text = _emoji_to_text(text)
    text = text.lower()
    text = _expand_contractions(text)
    text = re.sub(r'http\S+|www\S+', ' ', text)
    text = re.sub(r'@\w+', ' ', text)
    text = re.sub(r'#(\w+)', r' \1', text)
    text = _reduce_repeats(text)
    text = re.sub(r'[^a-z\s]', ' ', text)

    words = text.split()
    words = [SLANG.get(w, w) for w in words]
    words = " ".join(words).split()
    words = [w for w in words if w not in STOPWORDS or w in NEGATION_WORDS]

    new_words = []
    neg_counter = 0
    for w in words:
        if w in NEGATION_WORDS:
            neg_counter = 3
            new_words.append(w)
            continue
        if neg_counter > 0:
            new_words.append("not_" + w)
            neg_counter -= 1
        else:
            new_words.append(w)

    if _USE_LEMMATIZER:
        final_words = []
        for w in new_words:
            if w.startswith("not_"):
                stem = w[4:]
                pos = _get_wordnet_pos(stem)
                lemma = _LEMMATIZER.lemmatize(stem, pos) if pos else _LEMMATIZER.lemmatize(stem)
                final_words.append("not_" + lemma)
            else:
                pos = _get_wordnet_pos(w)
                lemma = _LEMMATIZER.lemmatize(w, pos) if pos else _LEMMATIZER.lemmatize(w)
                final_words.append(lemma)
        new_words = final_words

    return " ".join(new_words)
