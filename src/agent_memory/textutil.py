"""Small, dependency-free text helpers shared by extraction, search and metrics."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'A-Z0-9])")
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "mr.", "mrs.", "ms.", "dr.", "approx.")

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have he her
    him his how i if in into is it its me my of on or our she so than that the their them
    then there these they this those to too us was we were what when where which who whom
    why will with would you your yours user users user's about also am any both each just
    more most much no not only other out over same some such up very s t don""".split()  # noqa: SIM905
)


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def tokenize(text: str) -> list[str]:
    return [match.group(0).replace("'s", "") for match in _WORD.finditer(text.lower())]


_NOT_GERUNDS = frozenset(
    """thing bring king ring sing wing spring string during evening morning nothing something
    anything everything sibling ceiling building""".split()  # noqa: SIM905
)
_SIBILANT_PLURALS = ("sses", "shes", "ches", "xes", "zes")


def stem(word: str) -> str:
    """A deliberately light stemmer: plurals, -ing, -ed and a final e.

    It only has to make "lives", "living" and "live" meet; it is applied to both
    sides of every comparison, so an ugly stem is harmless as long as it is stable.
    """
    if len(word) > 4 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 4 and word.endswith(_SIBILANT_PLURALS):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    if word not in _NOT_GERUNDS:
        for suffix in ("ing", "ed"):
            root = word[: -len(suffix)]
            if word.endswith(suffix) and len(root) >= 2 and any(c in "aeiouy" for c in root):
                word = root[:-1] if len(root) > 2 and root[-1] == root[-2] else root
                break
    if len(word) >= 3 and word.endswith("e"):
        word = word[:-1]
    for suffix, minimum in (("ly", 3), ("er", 5), ("or", 5)):
        if word.endswith(suffix) and len(word) - len(suffix) >= minimum:
            return word[: -len(suffix)]
    return word


def content_terms(text: str) -> list[str]:
    return [stem(token) for token in tokenize(text) if token not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    """Sentence splitter used by both the extractor and the gold-label matcher."""
    protected = text
    for abbreviation in _ABBREVIATIONS:
        pattern = re.compile(re.escape(abbreviation), re.IGNORECASE)
        protected = pattern.sub(lambda m: m.group(0).replace(".", "\x00"), protected)
    parts = _SENTENCE_END.split(protected.strip())
    return [part.replace("\x00", ".").strip() for part in parts if part.strip()]


def jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    left_set, right_set = set(left), set(right)
    if not left_set and not right_set:
        return 1.0
    union = left_set | right_set
    return len(left_set & right_set) / len(union)


def slugify(text: str, max_length: int = 40) -> str:
    slug = "-".join(tokenize(text))[:max_length].strip("-")
    return slug or "memory"


def contains_phrase(haystack: str, phrase: str) -> bool:
    """Case-insensitive whole-phrase containment; the basis of every support metric."""
    needle = normalise(phrase)
    if not needle:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])"
    return re.search(pattern, normalise(haystack)) is not None


def extract_entities(text: str) -> list[str]:
    """Capitalised spans that are not sentence-initial filler; good enough for linking."""
    found: list[str] = []
    for match in re.finditer(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*", text):
        span = match.group(0)
        if match.start() == 0 and " " not in span:
            continue  # a sentence-initial capital is not evidence of a name
        if span.lower() in {"user", "i", "on", "the", "summary"}:
            continue
        if span not in found:
            found.append(span)
    return found


class LexicalIndex:
    """IDF-weighted query coverage in [0, 1].

    Coverage of the query (not a BM25 score) keeps relevance on an absolute scale:
    1.0 means every informative query term occurs in the document.
    """

    def __init__(self, documents: Sequence[Sequence[str]]) -> None:
        self._documents = [Counter(document) for document in documents]
        self._count = len(self._documents)
        frequency: Counter[str] = Counter()
        for document in self._documents:
            frequency.update(document.keys())
        self._frequency = frequency

    def idf(self, term: str) -> float:
        seen = self._frequency.get(term, 0)
        return math.log(1.0 + (self._count - seen + 0.5) / (seen + 0.5))

    def score(self, query_terms: Sequence[str], index: int) -> float:
        unique = set(query_terms)
        if not unique:
            return 0.0
        total = sum(self.idf(term) for term in unique)
        if total <= 0.0:
            return 0.0
        document = self._documents[index]
        matched = sum(self.idf(term) for term in unique if term in document)
        return matched / total
