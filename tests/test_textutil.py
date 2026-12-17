from __future__ import annotations

import pytest

from agent_memory.textutil import (
    LexicalIndex,
    contains_phrase,
    content_terms,
    extract_entities,
    jaccard,
    slugify,
    split_sentences,
    stem,
)
from agent_memory.tokens import ApproxTokenCounter


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        (["lives", "living", "live"], "liv"),
        (["uses", "using", "use"], "us"),
        (["codes", "coding", "code"], "cod"),
        (["supervisor", "supervises"], "supervis"),
        (["hourly", "hour"], "hour"),
    ],
)
def test_stem_conflates_inflections(words: list[str], expected: str) -> None:
    assert {stem(word) for word in words} == {expected}


def test_stem_leaves_non_gerunds_alone() -> None:
    assert stem("thing") == "thing"
    assert stem("glass") == "glass"


def test_content_terms_drop_stopwords_and_the_word_user() -> None:
    assert content_terms("The user lives in Lisbon") == ["liv", "lisbon"]


def test_split_sentences_keeps_abbreviations_together() -> None:
    parts = split_sentences("I like tea, e.g. oolong. It is raining! Is that ok?")
    assert parts == ["I like tea, e.g. oolong.", "It is raining!", "Is that ok?"]


def test_contains_phrase_is_whole_word_and_case_insensitive() -> None:
    assert contains_phrase("User lives in  LISBON.", "lisbon")
    assert not contains_phrase("User likes Lisbonne.", "Lisbon")
    assert not contains_phrase("anything", "")
    assert contains_phrase("rate is 65 euros", "65 euros")
    assert not contains_phrase("rate is 165 euros", "65 euros")


def test_jaccard_and_slug_edges() -> None:
    assert jaccard([], []) == 1.0
    assert jaccard(["a"], ["b"]) == 0.0
    assert slugify("User's dog is Biscuit!") == "user-dog-is-biscuit"
    assert slugify("???") == "memory"


def test_entities_skip_sentence_initial_capitals() -> None:
    assert extract_entities("Always give distances in kilometres.") == []
    assert extract_entities("User works at Kestrel Labs in Porto.") == ["Kestrel Labs", "Porto"]


def test_lexical_index_scores_query_coverage() -> None:
    docs = [content_terms("User lives in Lisbon"), content_terms("User likes oolong tea")]
    index = LexicalIndex(docs)
    query = content_terms("Where does the user live?")
    assert index.score(query, 0) == pytest.approx(1.0)
    assert index.score(query, 1) == 0.0
    assert index.score([], 0) == 0.0


def test_token_counter_is_four_characters_per_token() -> None:
    counter = ApproxTokenCounter()
    assert counter.count("") == 0
    assert counter.count("abcd") == 1
    assert counter.count("abcde") == 2
    with pytest.raises(ValueError, match="positive"):
        ApproxTokenCounter(0)
