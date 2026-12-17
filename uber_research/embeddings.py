"""
Multilingual sentence embeddings: spotting texts that say the same thing, in other words or another language.

Used in three places:
  - the digest folds reworded headlines of one story into one line ("+2 similar headlines");
  - a claim already listed under another article is not repeated, but credited to both ("also reported in [S9]");
  - the research step reads different stories first, instead of ten versions of one.

The model (MODEL_NAME, ~470 MB, downloaded from Hugging Face on first use and cached) runs on the CPU, for free.
If sentence-transformers isn't installed or the model can't load, every function says so through available()
and the callers fall back to word overlap: nothing breaks.

A similarity score alone is not enough: "Uber Eats crece en Monterrey" and "Uber Eats crece en Guadalajara" score
0.89, as high as two versions of one story. compatible() therefore refuses a match when each text names someone
or somewhere the other doesn't, or when their figures differ.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import unicodedata

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # Windows without Developer Mode: harmless warning

log = logging.getLogger(__name__)

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
SAME_STORY = 0.85  # headlines at or above this (and compatible) are one story. Calibrated on the 16 Dec headlines
SAME_CLAIM = 0.90  # claims at or above this (and with the same figures) state the same fact

options = {"enabled": True}  # False: never load the model (Config.use_embeddings)

_model = None
_error = ""
_lock = threading.Lock()
_vectors: dict[str, object] = {}  # text -> vector, for this run


def _load():
    """The model, loaded once; None (with _error set) when it can't be used."""
    global _model, _error
    if not options["enabled"]:
        return None
    with _lock:
        if _model is None and not _error:
            try:
                from sentence_transformers import SentenceTransformer
                _model = SentenceTransformer(MODEL_NAME, device="cpu")
            except Exception as e:  # not installed, no network on first use, ...
                _error = f"{type(e).__name__}: {e}"[:200]
                log.warning("Embeddings off (%s): falling back to word overlap", _error)
        return _model


def available() -> bool:
    return _load() is not None


def status() -> str:
    """One line for the run log."""
    if not options["enabled"]:
        return "Embeddings: off (use_embeddings=False), word overlap only"
    if available():
        return f"Embeddings: {MODEL_NAME.split('/')[-1]}"
    return f"Embeddings: unavailable ({_error}), word overlap only"


def embed(texts):
    """Unit vectors for `texts` (a numpy array, one row each), or None when the model is unavailable."""
    model = _load()
    if model is None:
        return None
    todo = [t for t in dict.fromkeys(texts) if t not in _vectors]
    if todo:
        for text, vector in zip(todo, model.encode(todo, batch_size=64, normalize_embeddings=True,
                                                    show_progress_bar=False)):
            _vectors[text] = vector
    import numpy as np
    return np.array([_vectors[t] for t in texts]) if texts else np.zeros((0, 0))


# ---- the guard -----------------------------------------------------------------------------------

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
_WORD_RE = re.compile(r"[^\W\d_][\w'’-]*", re.UNICODE)


def _plain(word):
    word = "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c)).lower()
    return re.sub(r"['’]s$", "", word)


# Companies are names even as a headline's first word, where any word is capitalised
KNOWN_NAMES = {"uber", "didi", "rappi", "cabify", "indrive", "doordash", "ifood", "cornershop", "pedidosya", "tesla",
               "waymo", "lyft", "glovo", "bolt", "grab"}


def _names(text):
    """
    Capitalised words: people, places, companies, bodies ("Monterrey", "IMSS", "Intrant"). The first word counts
    only when it is a known company or has capitals inside (DiDi, IMSS): otherwise it is capitalised by position.
    """
    words = _WORD_RE.findall(text or "")
    names = {_plain(w) for w in words[1:] if w[0].isupper()}
    if words and (_plain(words[0]) in KNOWN_NAMES or any(c.isupper() for c in words[0][1:])):
        names.add(_plain(words[0]))
    return names


def _numbers(text):
    return {n.replace(",", "").replace(".", "") for n in _NUMBER_RE.findall(text or "")}


_NEGATIONS = {"no", "not", "nao", "never", "nunca", "niega", "niegan", "desmiente", "desmienten", "denies", "deny",
              "ni", "sin", "without", "isn't", "won't", "doesn't", "don't", "can't"}


def _negated(text):
    return bool({_plain(w) for w in _WORD_RE.findall(text or "")} & _NEGATIONS)


def compatible(a: str, b: str, same_numbers=False) -> bool:
    """
    False when the two texts can't be the same story or fact, whatever their score:
      - each names someone or somewhere the other doesn't (Monterrey vs Guadalajara, Rappi vs DiDi);
      - their figures differ: with same_numbers, any difference; otherwise only when both have figures;
      - one is negated and the other isn't ("Rappi no está en venta" vs "Rappi está en venta").
    One text naming MORE than the other ("Intrant da 10 días a Uber..." vs "Uber... deberán ... en 10 días") is fine.
    """
    if _negated(a) != _negated(b):
        return False
    names_a, names_b = _names(a), _names(b)
    if names_a - names_b and names_b - names_a:
        return False
    nums_a, nums_b = _numbers(a), _numbers(b)
    if same_numbers:
        return nums_a == nums_b
    return not (nums_a and nums_b and nums_a != nums_b)


class Matcher:
    """
    Texts seen so far, to ask "does this one say the same as one of them?".
    Add vectors from embed(); find() returns the key of the first earlier text it matches, or None.
    """

    def __init__(self, threshold, same_numbers=False):
        self.threshold, self.same_numbers = threshold, same_numbers
        self.entries = []  # (key, vector, text)

    def find(self, vector, text, skip=None):
        """skip(key) -> True to ignore an earlier text, e.g. one from the same article."""
        for key, other, other_text in self.entries:
            if skip is not None and skip(key):
                continue
            if float(vector @ other) >= self.threshold and compatible(text, other_text, self.same_numbers):
                return key
        return None

    def add(self, key, vector, text):
        self.entries.append((key, vector, text))


def spread_out(items, title=lambda i: i.title, threshold=SAME_STORY):
    """
    The same items, reordered so that different stories come first: an item whose headline matches one already
    placed moves behind every item that doesn't, keeping the given (relevance) order otherwise. Reading the first N
    then covers N different stories where it can. Without the model the order is unchanged.
    """
    items = list(items)
    vectors = embed([title(i) for i in items])
    if vectors is None or not items:
        return items
    matcher, first, later = Matcher(threshold), [], []
    for n, item in enumerate(items):
        if matcher.find(vectors[n], title(item)) is None:
            first.append(item)
        else:
            later.append(item)
        matcher.add(n, vectors[n], title(item))
    return first + later
