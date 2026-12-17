from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from agent_memory.clock import ManualClock
from agent_memory.memory import MemorySystem
from agent_memory.stores.graph_store import GraphStore, expand_query, split_key
from agent_memory.textutil import stem
from tests.conftest import START, user_turn


@pytest.fixture
def graph(tmp_path: Path) -> MemorySystem:
    return MemorySystem(GraphStore(tmp_path / "graph.sqlite"), clock=ManualClock(START))


def triples(system: MemorySystem, **kwargs: object) -> list[tuple[str, str, str]]:
    store = system.backend
    assert isinstance(store, GraphStore)
    return [(f.subject, f.predicate, f.object) for f in store.facts(**kwargs)]  # type: ignore[arg-type]


def test_keyed_facts_become_relations(graph: MemorySystem) -> None:
    graph.observe(user_turn("I live in Lisbon and my dog is called Biscuit."))
    assert triples(graph) == [("user", "dog", "Biscuit"), ("user", "location", "Lisbon")]


def test_temporal_validity_answers_as_of_questions(graph: MemorySystem) -> None:
    graph.observe(user_turn("I live in Lisbon.", START, "s1"))
    graph.observe(user_turn("I moved to Porto.", START + timedelta(days=30), "s2"))
    graph.observe(user_turn("I moved to Faro.", START + timedelta(days=90), "s3"))
    assert triples(graph) == [("user", "location", "Faro")]
    assert triples(graph, as_of=START + timedelta(days=10)) == [("user", "location", "Lisbon")]
    assert triples(graph, as_of=START + timedelta(days=30)) == [("user", "location", "Porto")]
    assert triples(graph, as_of=START + timedelta(days=89)) == [("user", "location", "Porto")]
    assert triples(graph, as_of=START + timedelta(days=400)) == [("user", "location", "Faro")]
    assert triples(graph, as_of=START - timedelta(days=1)) == []
    store = graph.backend
    assert isinstance(store, GraphStore)
    [lisbon] = [f for f in store.facts(as_of=START) if f.object == "Lisbon"]
    assert (lisbon.valid_from, lisbon.valid_to) == (START, START + timedelta(days=30))


def test_mentions_are_separate_from_facts(graph: MemorySystem) -> None:
    graph.observe(user_turn("I work at Kestrel Labs."))
    assert ("user", "employer", "Kestrel Labs") in triples(graph)
    assert all(predicate != "mentions" for _, predicate, _ in triples(graph))
    assert ("user", "mentions", "Kestrel Labs") in triples(graph, include_mentions=True)


def test_predicate_aliases_bridge_question_wording(graph: MemorySystem) -> None:
    graph.observe(user_turn("I work at Kestrel Labs."))
    graph.observe(user_turn("My favourite tea is oolong.", index=1))
    assert stem("employer") in expand_query("Which company does the user work for?")
    top = graph.store.search("Who is the user's employer?", 3)[0]
    assert top.record.key == "user.employer"


def test_one_hop_expansion_brings_in_a_linked_memory(graph: MemorySystem) -> None:
    graph.remember("User works at Kestrel Labs.", key="user.employer", value="Kestrel Labs")
    graph.remember("Kestrel Labs closes its office every August.")
    graph.remember("User's favourite tea is oolong.", key="user.favourite_tea", value="oolong")
    texts = [hit.record.text for hit in graph.store.search("Who is the user's employer?", 5)]
    assert texts[0] == "User works at Kestrel Labs."
    assert "Kestrel Labs closes its office every August." in texts
    assert "User's favourite tea is oolong." not in texts


def test_split_key() -> None:
    assert split_key("user.location") == ("user", "location")
    assert split_key("user.pref.distance") == ("user", "pref.distance")
    assert split_key("location") == ("user", "location")
