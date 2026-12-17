"""Rules for facts about the user (semantic memory) and for events (episodic memory)."""

from __future__ import annotations

import re

from agent_memory.extract import lexicon as lx
from agent_memory.extract.rule_common import (
    PROPER,
    SUBJECT,
    Clause,
    Rule,
    article,
    candidate_from,
    clean_value,
    semantic_from,
    slug,
    third_person,
)
from agent_memory.models import MemoryCandidate, MemoryType
from agent_memory.textutil import tokenize

_NAME = re.compile(
    r"\b(?:my name is|my name's|call me|I go by|you can call me|I'm called) (?P<v>[A-Z][\w'-]+)"
)
_LOCATION = re.compile(
    SUBJECT + r"\s+(?:live|living|based|moved|relocated|settled)(?: back| out| over)?"
    r"(?: from (?P<old>" + PROPER + r"))?\s+(?:in|to|near)\s+(?P<v>" + PROPER + r")"
)
_HOMETOWN = re.compile(
    r"\bI(?:'m| am) (?:originally )?from (?P<a>"
    + PROPER
    + r")|\bI grew up in (?P<b>"
    + PROPER
    + r")"
)
_EMPLOYER = re.compile(
    SUBJECT + r"\s+(?:work(?:ing)?|started(?: a new (?:job|role|position)| working| work)?|"
    r"accepted (?:a|an|the) (?:job|offer|role|position)|took a (?:job|role|position))"
    r"\s+(?:at|for|with|from)\s+(?P<v>" + PROPER + r")"
)
_JOINED = re.compile(
    SUBJECT
    + r"\s+(?:left (?P<old>"
    + PROPER
    + r") (?:for|to join|and joined)|joined)\s+(?P<v>"
    + PROPER
    + r")"
)
_EMPLOYER_AS = re.compile(
    r"\bI(?:'m| am)(?: now| currently)? (?:a|an|the) [A-Za-z][\w -]*? (?:at|for|with) (?P<v>"
    + PROPER
    + r")"
)
_ROLE_AS = re.compile(
    SUBJECT
    + r"\s+work(?:ing)? as (?:a|an|the) (?P<v>[a-z][\w -]*?)(?=\s+(?:at|for|in|with|on)\b|[.,;!]|$)"
)
_ROLE_AM = re.compile(
    r"\bI(?:'m| am)(?: now| currently| actually)? (?:a|an|the) "
    r"(?P<v>(?:[A-Za-z][\w-]* ){0,3}?\b[\w-]*"
    + lx.ROLE_SUFFIX
    + r")(?=\s+(?:at|for|in|with|on)\b|[.,;!]|$)"
)
_ROLE_PROMOTED = re.compile(
    r"\b(?:I(?:'ve| have)?(?: just| recently)? (?:got|was|been) promoted to|"
    r"I(?:'m| am) now (?:a|an|the))\s+(?:a |an |the )?(?P<v>[a-z][\w -]+)",
    re.IGNORECASE,
)
_DIET = re.compile(
    r"\bI(?:'m| am|'ve gone| have gone| went| became|'ve become| have become)"
    r"(?: now| a| an| strictly| fully| completely)* (?P<v>" + lx.DIET_WORDS + r")\b",
    re.IGNORECASE,
)
_TRAIT = re.compile(r"\bI(?:'m| am)(?: now| also)? (?P<v>" + lx.TRAIT_WORDS + r")\b", re.IGNORECASE)
_ALLERGY = re.compile(
    r"\bI(?:'m| am)(?: severely| mildly| also| badly)? allergic to (?P<v>.+)$", re.IGNORECASE
)
_NO_EAT = re.compile(
    r"\bI (?:don't|do not|can't|cannot|never) (?P<verb>eat|drink) (?P<v>.+)$", re.IGNORECASE
)
_AGE = re.compile(r"\bI(?:'m| am| just turned| turned) (?P<v>\d{2})(?: years old\b|[.,!]|$)")
_BORN = re.compile(r"\bI was born (?:in|on) (?P<v>.+)$", re.IGNORECASE)
_SPEAK = re.compile(r"\bI speak (?P<v>.+)$", re.IGNORECASE)
_ATTRIBUTE = re.compile(
    r"\b(?:my|our) (?P<a>[a-z][\w' -]{1,40}?) (?P<be>is|are|was|were|has been|have been)"
    r"(?P<adv>(?: now| currently| still| actually| called| named| officially)*)\s+(?P<v>.+)$",
    re.IGNORECASE,
)
_ATTRIBUTE_CHANGED = re.compile(
    r"\b(?:(?:my|our) (?P<a>[a-z][\w' -]{1,40}?) (?:has |have )?(?:changed|moved|switched|went)|"
    r"(?:I|we)(?:'ve| have)?(?: just| recently)? (?:changed|updated|moved) (?:my|our) "
    r"(?P<b>[a-z][\w' -]{1,40}?))"
    r"(?: from (?P<old>.+?))? to (?P<v>.+)$",
    re.IGNORECASE,
)
_SWITCHED = re.compile(
    SUBJECT
    + r"\s+(?:switched|moved|migrated|changed|upgraded)(?: over)?(?: from (?P<old>.+?))? to "
    r"(?P<v>.+?)(?: (?P<prep>for|as) (?P<p>.+))?$",
    re.IGNORECASE,
)
_USES = re.compile(
    r"\b(?:I|we)(?:'m| am|'re| are)?(?: mostly| mainly| usually| now| currently| still| only| just| always)* "
    r"(?:use|using|rely on)\s+(?P<v>.+?)(?:\s+(?P<prep>for|as|to)\s+(?P<p>.+))?$",
    re.IGNORECASE,
)
_RETRACT = re.compile(
    r"\bI (?:no longer|don't|do not) (?P<a>.+?)(?: any ?more| any longer)?$|"
    r"\bI(?:'m| am) (?:no longer|not) (?P<c>.+?)(?: any ?more| any longer)?$|"
    r"\bI(?:'ve| have)? (?P<verb>stopped|quit|gave up|given up|cancelled|canceled) (?P<b>.+)$",
    re.IGNORECASE,
)
_RETRACT_MARK = re.compile(
    r"\b(no longer|any ?more|any longer|stopped|quit|gave up|given up|cancel)", re.IGNORECASE
)
_LIKES = re.compile(
    r"\bI(?: really| absolutely| also| do| genuinely| still)* "
    r"(?P<verb>love|like|enjoy|adore|hate|dislike|loathe|can't stand|cannot stand)\s+(?P<v>.+)$",
    re.IGNORECASE,
)
_FAN = re.compile(
    r"\bI(?:'m| am) (?:really |very |quite )?(?:into|a (?:huge |big |massive )?fan of) (?P<v>.+)$",
    re.IGNORECASE,
)
_HAS = re.compile(
    r"\b(?:I|we)(?:'ve| have)?(?: also| just| recently| now)* (?:have|got|own)\s+"
    r"(?P<q>a|an|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+|my own|our own|"
    r"some|several)\s+(?P<v>.+)$",
    re.IGNORECASE,
)
_ONGOING = re.compile(
    r"\b(?:I|we)(?:'m| am|'re| are)(?: currently| now| still)? (?P<verb>learning|studying|training for|working on|"
    r"building|writing|saving for|preparing for|moving to|relocating to|renovating|restoring|"
    r"taking|teaching|coaching|restoring|rehearsing for) (?P<v>.+)$",
    re.IGNORECASE,
)
_PLANS = re.compile(
    r"\b(?:I(?:'m| am) (?:planning|hoping|aiming) to|I plan to|I intend to|I(?:'ve| have) decided to) "
    r"(?P<v>.+)$",
    re.IGNORECASE,
)
_EVENT = re.compile(
    r"^(?:" + lx.LEADING_TIME.pattern.lstrip("^") + r")?"
    r"(?P<who>I|we|my [a-z]+|our [a-z]+|(?-i:[A-Z][a-z]+(?: [A-Z][a-z]+)?))(?:'ve| have)?"
    r"(?: just| finally| also| recently| already)* (?P<verb>"
    + lx.EVENT_VERBS
    + r")\b(?P<rest>.*)$",
    re.IGNORECASE,
)


def rule_name(clause: Clause) -> MemoryCandidate | None:
    match = _NAME.search(clause.body)
    if match is None:
        return None
    value = match.group("v")
    return semantic_from(clause, f"User's name is {value}", 0.8, key="user.name", value=value)


def rule_location(clause: Clause) -> MemoryCandidate | None:
    match = _LOCATION.search(clause.body)
    if match is None:
        return None
    value = match.group("v")
    return semantic_from(
        clause,
        f"User lives in {value}",
        0.7,
        key="user.location",
        value=value,
        replaces=match.group("old"),
    )


def rule_hometown(clause: Clause) -> MemoryCandidate | None:
    match = _HOMETOWN.search(clause.body)
    if match is None:
        return None
    value = match.group("a") or match.group("b")
    return semantic_from(clause, f"User is from {value}", 0.6, key="user.hometown", value=value)


def rule_employer(clause: Clause) -> MemoryCandidate | None:
    match = (
        _EMPLOYER.search(clause.body)
        or _JOINED.search(clause.body)
        or _EMPLOYER_AS.search(clause.body)
    )
    if match is None:
        return None
    value = match.group("v")
    old = match.groupdict().get("old")
    return semantic_from(
        clause, f"User works at {value}", 0.7, key="user.employer", value=value, replaces=old
    )


def rule_role(clause: Clause) -> MemoryCandidate | None:
    match = (
        _ROLE_AS.search(clause.body)
        or _ROLE_PROMOTED.search(clause.body)
        or _ROLE_AM.search(clause.body)
    )
    if match is None:
        return None
    value = clean_value(match.group("v"))
    words = value.lower().split()
    if not words or len(words) > 5 or words[-1] in lx.NOT_ROLES:
        return None
    return semantic_from(
        clause, f"User is {article(value)} {value}", 0.7, key="user.role", value=value
    )


_TEAM = re.compile(
    r"\b(?:I(?:'m| am)(?: now| currently)? (?:on|in|part of|with)|on|in) the (?P<v>[\w -]+?) team\b",
    re.IGNORECASE,
)


def rule_team(clause: Clause) -> MemoryCandidate | None:
    match = _TEAM.search(clause.body)
    if match is None or not re.search(r"\bI\b|\bI'm\b", clause.body):
        return None
    value = match.group("v").strip()
    if len(value.split()) > 4:
        return None
    return semantic_from(clause, f"User is on the {value} team", 0.6, key="user.team", value=value)


def rule_diet(clause: Clause) -> MemoryCandidate | None:
    match = _DIET.search(clause.body)
    if match is not None:
        value = match.group("v").lower()
        return semantic_from(clause, f"User is {value}", 0.8, key="user.diet", value=value)
    match = _TRAIT.search(clause.body)
    if match is not None:
        return semantic_from(clause, f"User is {match.group('v').lower()}", 0.6)
    match = _ALLERGY.search(clause.body)
    if match is not None:
        return semantic_from(clause, f"User is allergic to {clean_value(match.group('v'))}", 0.9)
    match = _NO_EAT.search(clause.body)
    if match is not None and not _RETRACT_MARK.search(clause.body):
        verb = match.group("verb").lower()
        return semantic_from(clause, f"User does not {verb} {clean_value(match.group('v'))}", 0.8)
    return None


def rule_personal(clause: Clause) -> MemoryCandidate | None:
    match = _AGE.search(clause.body)
    if match is not None:
        value = match.group("v")
        return semantic_from(clause, f"User is {value} years old", 0.6, key="user.age", value=value)
    match = _BORN.search(clause.body)
    if match is not None:
        value = clean_value(match.group("v"))
        return semantic_from(clause, f"User was born in {value}", 0.6, key="user.born", value=value)
    match = _SPEAK.search(clause.body)
    if match is not None:
        value = clean_value(match.group("v"))
        return semantic_from(clause, f"User speaks {value}", 0.6, key="user.languages", value=value)
    return None


def _attribute_name(raw: str) -> tuple[str, bool] | None:
    words = raw.lower().split()
    if words and words[0] in {"old", "previous", "former", "last", "ex"}:
        return None
    words = [w for w in words if w not in {"new", "current", "own", "actual", "real"}]
    preference = bool(words) and words[0] in {"preferred", "default", "usual", "go-to"}
    if preference:
        words = words[1:]
    if not words or len(words) > 4 or words[-1] in lx.ATTRIBUTE_STOP:
        return None
    if any(w in {"that", "which", "who", "says", "said", "thinks", "told"} for w in words):
        return None
    return " ".join(words), preference


def rule_attribute_changed(clause: Clause) -> MemoryCandidate | None:
    match = _ATTRIBUTE_CHANGED.search(clause.body)
    if match is None:
        return None
    named = _attribute_name(match.group("a") or match.group("b"))
    value = clean_value(match.group("v"))
    if named is None or not value:
        return None
    attribute, _ = named
    old = match.group("old")
    return semantic_from(
        clause,
        f"User's {attribute} is {value}",
        0.6,
        key=f"user.{slug(attribute)}",
        value=value,
        replaces=clean_value(old) if old else None,
    )


def rule_attribute(clause: Clause) -> MemoryCandidate | None:
    match = _ATTRIBUTE.search(clause.body)
    if match is None:
        return None
    named = _attribute_name(match.group("a"))
    goal_like = match.group("a").lower().split()[-1] in {"goal", "aim", "dream", "plan", "ambition"}
    value = clean_value(match.group("v"), keep_clauses=goal_like)
    if named is None or not value or len(value.split()) > 12:
        return None
    if re.match(
        r"^(that|why|what|how|whether|not|too|so|really|very|a bit|kind of)\b", value, re.I
    ):
        return None
    if value.lower().split()[-1] in lx.EVALUATIVE and len(value.split()) <= 2:
        return None
    if value.lower().startswith("to ") and not goal_like:
        return None
    attribute, preference = named
    verb = "are" if match.group("be").lower() in {"are", "were", "have been"} else "is"
    text = f"User's {attribute} {verb} {third_person(value)}"
    if preference:
        return candidate_from(
            clause,
            MemoryType.PROCEDURAL,
            f"User's preferred {attribute} {verb} {third_person(value)}",
            0.7,
            key=f"user.pref.{slug(attribute)}",
            value=value,
        )
    return semantic_from(clause, text, 0.6, key=f"user.{slug(attribute)}", value=value)


def _purpose_key(purpose: str | None) -> str | None:
    if not purpose:
        return None
    name = slug(purpose, 3)
    return f"user.tool.{name}" if name else None


def rule_switched(clause: Clause) -> MemoryCandidate | None:
    match = _SWITCHED.search(clause.body)
    if match is None:
        return None
    value = clean_value(match.group("v"))
    if not value or len(value.split()) > 6:
        return None
    purpose = clean_value(match.group("p")) if match.group("p") else None
    tail = f" {match.group('prep').lower()} {third_person(purpose)}" if purpose else ""
    old = match.group("old")
    return semantic_from(
        clause,
        f"User uses {value}{tail}",
        0.6,
        key=_purpose_key(purpose),
        value=value,
        replaces=clean_value(old) if old else None,
    )


def rule_uses(clause: Clause) -> MemoryCandidate | None:
    match = _USES.search(clause.body)
    if match is None:
        return None
    value = clean_value(match.group("v"))
    if not value or len(value.split()) > 6 or lx.REACTION_START.match(value):
        return None
    purpose = clean_value(match.group("p")) if match.group("p") else None
    tail = f" {match.group('prep').lower()} {third_person(purpose)}" if purpose else ""
    return semantic_from(
        clause, f"User uses {value}{tail}", 0.55, key=_purpose_key(purpose), value=value
    )


def rule_retract(clause: Clause) -> MemoryCandidate | None:
    if not _RETRACT_MARK.search(clause.body):
        return None
    match = _RETRACT.search(clause.body)
    if match is None:
        return None
    if match.group("a"):
        text = f"User does not {third_person(clean_value(match.group('a'), True))} any more"
    elif match.group("c"):
        text = f"User is no longer {third_person(clean_value(match.group('c'), True))}"
    else:
        verb = match.group("verb").lower()
        text = f"User {verb} {third_person(clean_value(match.group('b'), True))}"
    return candidate_from(clause, MemoryType.SEMANTIC, text, 0.6, retracts=True)


def rule_likes(clause: Clause) -> MemoryCandidate | None:
    match = _LIKES.search(clause.body)
    if match is not None:
        value = clean_value(match.group("v"), True)
        if not value or lx.REACTION_START.match(value):
            return None
        negative = match.group("verb").lower() in {
            "hate",
            "dislike",
            "loathe",
            "can't stand",
            "cannot stand",
        }
        verb = "dislikes" if negative else "likes"
        return semantic_from(clause, f"User {verb} {third_person(value)}", 0.5)
    match = _FAN.search(clause.body)
    if match is not None:
        return semantic_from(
            clause, f"User likes {third_person(clean_value(match.group('v'), True))}", 0.5
        )
    return None


def rule_has(clause: Clause) -> MemoryCandidate | None:
    match = _HAS.search(clause.body)
    if match is None:
        return None
    value = clean_value(match.group("v"), True)
    words = tokenize(value)
    if not words or words[0] in lx.HAVE_STOP or (len(words) > 1 and words[1] in lx.HAVE_STOP):
        return None
    return semantic_from(clause, f"User has {match.group('q').lower()} {third_person(value)}", 0.5)


def rule_ongoing(clause: Clause) -> MemoryCandidate | None:
    match = _ONGOING.search(clause.body)
    if match is not None:
        value = clean_value(match.group("v"), True)
        if value and not lx.REACTION_START.match(value):
            verb = match.group("verb").lower()
            return semantic_from(clause, f"User is {verb} {third_person(value)}", 0.5)
    match = _PLANS.search(clause.body)
    if match is not None:
        value = clean_value(match.group("v"), True)
        return semantic_from(clause, f"User plans to {third_person(value)}", 0.45)
    return None


def rule_event(clause: Clause) -> MemoryCandidate | None:
    match = _EVENT.match(clause.body)
    if match is None:
        return None
    rest = lx.TRAILING_TIME.sub("", match.group("rest").strip(" .!?,;:")).strip()
    if len(tokenize(rest)) < 2:
        return None
    trivial = bool(lx.TRIVIAL_EVENT.search(clause.body))
    who = match.group("who")
    subject = "user" if who.lower() in {"i", "we"} else third_person(who)
    text = f"On {clause.date}, {subject} {match.group('verb').lower()} {third_person(rest)}"
    return candidate_from(clause, MemoryType.EPISODIC, text, 0.4, ephemeral=trivial)


SEMANTIC_RULES: tuple[Rule, ...] = (
    rule_name,
    rule_retract,
    rule_attribute_changed,
    rule_location,
    rule_hometown,
    rule_employer,
    rule_role,
    rule_team,
    rule_diet,
    rule_personal,
    rule_attribute,
    rule_switched,
    rule_uses,
    rule_event,
    rule_likes,
    rule_has,
    rule_ongoing,
)
