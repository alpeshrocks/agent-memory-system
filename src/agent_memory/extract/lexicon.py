"""Word lists for the rule-based extractor, kept apart from the control flow."""

from __future__ import annotations

import re

LEAD_INS = re.compile(
    r"^(?:(?:oh|ah|ok|okay|well|so|also|and|but|btw|by the way|actually|sorry|correction|update|"
    r"quick update|small correction|fyi|just so you know|for the record|one more thing|"
    r"heads up|note that|please note that|remember that|please remember that|"
    r"keep in mind that|for context|for future reference|good news|big news|"
    r"turns out|it turns out|in fact|to be clear|just to say)\b[,:;! -]*\s*)+",
    re.IGNORECASE,
)
REMEMBER = re.compile(
    r"\b(remember that|please remember|keep in mind|for future reference|note that|don't forget)\b",
    re.IGNORECASE,
)
HEDGES = re.compile(
    r"\b(maybe|might|perhaps|possibly|probably|not sure|i wonder|wondering|thinking about|"
    r"thinking of|considering|i guess|could be|someday|one day|if i ever|toying with|"
    r"haven't decided|undecided|on the fence|tempted to|debating)\b",
    re.IGNORECASE,
)
EPHEMERAL = re.compile(
    r"\b(right now|at the moment|tonight|this afternoon|this evening|in a minute|in a bit|"
    r"in a hurry|running late|later today|for now|just now|tomorrow)\b",
    re.IGNORECASE,
)
TRIVIAL_EVENT = re.compile(
    r"\b(lunch|breakfast|dinner|coffee|sandwich|snack|nap|shower|traffic|walk|slept|sleep|"
    r"tv|episode|queue|rain|raining|weather|sunny|cold outside|headache|tired|bus|train late)\b",
    re.IGNORECASE,
)
QUESTION_START = re.compile(
    r"^(what|how|why|can|could|would|will|do|does|did|is|are|which|who|when|where|should|any)\b",
    re.IGNORECASE,
)
STANDING = re.compile(
    r"\b(always|never|from now on|going forward|in future|in the future|every time|by default|"
    r"whenever|as a rule|in general|for all|from here on|each time|unless i say otherwise)\b",
    re.IGNORECASE,
)
_NEW_CLAUSE = (
    r"so|but|because|since|which|who|where|when|if|although|though|unless|especially|mostly|"
    r"still|not|no|please|in case|by the way|and (?:i|we|it|she|he|they|my|our)|i|i'm|i've|we|"
    r"we're|it|it's|she|he|they|my|our|the|that's|which is"
)
CLAUSE_END = re.compile(
    r"\s*(?:,\s*(?:"
    + _NEW_CLAUSE
    + r")\b|;|\s-\s|\s\N{EN DASH}\s|\bbut\b|\bbecause\b|\bsince\b|\bso\b|\bwhich\b|\balthough\b|"
    r"\bthough\b|\band i\b|\band it\b|\bwhere i\b|\bafter\b|\bbefore\b)\s*.*$",
    re.IGNORECASE,
)
TRAILING_TIME = re.compile(
    r"\s+(?:now|these days|at present|currently|again|as of .+|last (?:week|month|year|night)|"
    r"last weekend|at the weekend|over the weekend|this (?:week|month|year)|recently|yesterday|today|"
    r"on (?:mon|tues|wednes|thurs|fri|satur|sun)day|please|a (?:week|month|year) ago|"
    r"(?:two|three|a few|a couple of) (?:days|weeks|months|years) ago|back in \w+|in (?:19|20)\d\d)$",
    re.IGNORECASE,
)
LEADING_TIME = re.compile(
    r"^(?:yesterday|last night|last week|last month|last year|this morning|today|earlier today|"
    r"earlier this week|over the weekend|at the weekend|on (?:mon|tues|wednes|thurs|fri|satur|sun)day|"
    r"a few days ago|a couple of days ago|two weeks ago|recently|the other day|this week)\b[, ]*",
    re.IGNORECASE,
)
TIME_MARKER = re.compile(
    r"\b(yesterday|last night|last week|last month|last year|this morning|today|over the weekend|"
    r"at the weekend|on (?:mon|tues|wednes|thurs|fri|satur|sun)day|days ago|weeks ago|months ago|"
    r"the other day|this week|recently|finally|just)\b",
    re.IGNORECASE,
)
EVENT_VERBS = (
    "finished|completed|shipped|submitted|booked|signed|attended|ran|visited|passed|failed|bought|"
    "sold|launched|deployed|fixed|presented|met|interviewed|started|went|received|won|lost|"
    "published|released|migrated|upgraded|cancelled|canceled|returned|gave|celebrated|graduated|"
    "ordered|renewed|registered|filed|paid|handed|delivered|wrapped up|merged|defended|hosted|"
    "adopted|enrolled|planted|repaired|sat|took|closed|accepted|climbed|cycled|swam|hiked"
)
ATTRIBUTE_STOP = frozenset(
    """day morning week weekend guess question point problem issue bad hope concern worry mood
    head back feeling thought thoughts idea understanding impression opinion take answer
    mistake fault turn bet first second next last only main other""".split()  # noqa: SIM905
)
HAVE_STOP = frozenset(
    """question meeting call headache cold minute second moment feeling idea problem issue
    favour favor request appointment deadline lot few couple bit doubt hunch look think
    go chance""".split()  # noqa: SIM905
)
REACTION_START = re.compile(
    r"^(this|that|it|your|the way you|how you|these|those)\b", re.IGNORECASE
)
DIET_WORDS = (
    "vegetarian|vegan|pescatarian|gluten[- ]free|lactose[- ]intolerant|dairy[- ]free|"
    "teetotal|halal|kosher"
)
TRAIT_WORDS = "left[- ]handed|right[- ]handed|colou?r[- ]?blind|bilingual|self[- ]employed|retired"
ROLE_SUFFIX = (
    r"(?:er|or|ist|ian|eer|ect|ant|nurse|chef|pilot|judge|coach|lead|analyst|student|"
    r"midwife|vet|clerk|scientist|professor|principal|apprentice|intern)"
)
NOT_ROLES = frozenset(
    """vegetarian vegan pescatarian beginner runner fan member owner parent father mother
    reader learner lover drinker user believer supporter volunteer newcomer foreigner
    stranger regular customer subscriber follower listener gamer hiker swimmer cyclist
    climber sister brother daughter partner""".split()  # noqa: SIM905
)
ASSISTANT_VERBS = (
    "use|using|add|adding|include|including|give|giving|write|writing|call|calling|send|"
    "sending|ask|asking|suggest|suggesting|recommend|recommending|apologise|apologize|"
    "apologising|apologizing|explain|explaining|repeat|repeating|summarise|summarize|"
    "summarising|summarizing|assume|assuming|abbreviate|abbreviating|sugar-coat|round|rounding|"
    "mention|mentioning|schedule|scheduling|put|putting|reply|replying|answer|answering|"
    "format|formatting|show|showing|quote|quoting|cite|citing|start|starting|end|ending"
)
OUTPUT_NOUNS = (
    "answers?|replies|responses?|explanations?|summaries|emails?|messages?|code|drafts?|"
    "reports?|notes|lists?|recipes?|suggestions?|things|it"
)
PREFERENCE_TOPICS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("temperature", re.compile(r"\b(celsius|fahrenheit|centigrade)\b", re.IGNORECASE)),
    ("distance", re.compile(r"\b(kilomet(?:re|er)s?|km|miles?)\b", re.IGNORECASE)),
    ("weight", re.compile(r"\b(kilograms?|kilos?|kg|pounds|lbs|stone|grams)\b", re.IGNORECASE)),
    ("units", re.compile(r"\b(metric|imperial)\b", re.IGNORECASE)),
    (
        "format",
        re.compile(
            r"\b(bullet points?|bullets|numbered lists?|tables?|prose|paragraphs|plain text|markdown)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "length",
        re.compile(
            r"\b(concise|brief|short|terse|detailed|long|verbose|thorough|in depth|"
            r"(?:one|two|three|a single|a couple of) (?:sentences?|paragraphs?|lines?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tone",
        re.compile(
            r"\b(formal|casual|informal|friendly|professional|blunt|direct|polite|playful)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "spelling",
        re.compile(
            r"\b((?:british|american|uk|us|canadian|australian) (?:english|spelling))\b",
            re.IGNORECASE,
        ),
    ),
    ("time_format", re.compile(r"\b((?:24|12)[- ]?(?:hour|h)(?: clock| time)?)\b", re.IGNORECASE)),
    (
        "currency",
        re.compile(
            r"\b(euros?|dollars?|sterling|rupees?|yen|francs?|kroner?|usd|eur|gbp|inr|chf|jpy)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reply_language",
        re.compile(
            r"\b(?:reply|respond|answer|write|speak|talk)(?: to me| back)? in ([A-Z][a-z]+)\b"
        ),
    ),
    (
        "code_language",
        re.compile(
            r"\b(?:code|examples?|snippets?|scripts?)\b.*?\bin (Python|TypeScript|JavaScript|Rust|Go|"
            r"Kotlin|Swift|Java|Ruby|Elixir|Haskell|Julia|R|C\+\+|C#|Bash|SQL)\b"
        ),
    ),
    (
        "date_format",
        re.compile(
            r"\b(iso(?: 8601)?|dd/mm(?:/yyyy)?|mm/dd(?:/yyyy)?|day[- ]month[- ]year|month[- ]day[- ]year)\b",
            re.IGNORECASE,
        ),
    ),
)

REASON_TAIL = re.compile(
    r",\s*(?:i|i'm|i've|my|we|we're|our|they|it|it's|she|he|because|since|as)\b.*$", re.IGNORECASE
)
QUANTIFIED_REQUEST = re.compile(
    r"^(?:please )?[a-z]+ (?:me |us )?(?:all|every|everything|any|each)\b", re.IGNORECASE
)
EVALUATIVE = frozenset(
    """chaos fine great terrible awful good bad ok okay crazy mess busy full packed worse
    better best worst hectic mad nuts insane tough hard easy over done ready here there""".split()  # noqa: SIM905
)
