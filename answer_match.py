"""Answer matching for the benchmark. Pure Python, no torch, so it tests on CPU.

Two scorers:

  contains_bounded  The loose hit. The gold string occurs on word boundaries.
  asserts_answer    The strict hit. The gold string occurs where it answers the
                    prompt, and nothing near it takes the claim back.

Both compare after Unicode NFKD with combining marks removed, case ignored.
Callers keep the original generation.

How the strict scorer decides, for each bounded occurrence of the gold string:

1. It is rejected when it fills a subject slot of a different claim:
   "the author of Charlotte Bronte", "the symbol iron".
2. It is rejected when its clause takes it back: a negation or contrast word
   before it ("not", "never", "isn't", "rather than", "unlike", "than",
   "mistakenly"), an alternative beside it ("X or Y", "either X"), or a
   question mark closing its sentence.
3. Otherwise it is accepted when it sits in an answer position:
   - it opens a sentence, optionally after an article and a role noun
     ("The French writer Albert Camus ...");
   - it ends a short noun phrase that opens a sentence, after one or two
     modifier words ("Indonesian rupiah (IDR)", "The Japanese yen.");
   - it follows a creator slot ("written by", "a novel by", "composed by",
     "by the French author"), a copula ("is", "was", "'s"), "attributed to",
     "stands for", "called", or a colon.

Clauses split at sentence ends, commas, semicolons, "but", "while" and
"whereas", so "not by Sartre but by Albert Camus" keeps Camus.
"""

from __future__ import annotations

import re
import unicodedata

_WORD = r"0-9A-Za-z"

# Words that describe a person or thing before its name. Used after "by" and
# at a sentence start, so "by the French author Albert Camus" and
# "The French writer Albert Camus" both reach the name.
_ROLE_NOUNS = (
    r"author|writer|novelist|poet|playwright|dramatist|essayist|philosopher|"
    r"composer|musician|pianist|inventor|scientist|physicist|chemist|engineer|"
    r"mathematician|astronomer|artist|painter|element|metal|gas|planet|moon|"
    r"city|capital|language|currency|animal"
)
_ROLE = r"(?:(?:the|a|an)\s+)?(?:[\w'-]+\s+){0,2}?(?:" + _ROLE_NOUNS + r")\s+"

# Verbs and work nouns that put the creator after "by".
_BY_HEADS = (
    r"written|wrote|authored|penned|composed|invented|created|discovered|"
    r"developed|designed|devised|painted|made|founded|"
    r"novel|book|play|poem|story|stories|novella|essay|work|works|piece|"
    r"opera|symphony|sonata|concerto|song|composition|invention|"
    r"is|was|are|were|but"
)

# Answer positions. Each template holds {answer}, the named answer group.
_OBJECT_SLOTS = (
    r"\b(?:" + _BY_HEADS + r")\s+by\s+(?:" + _ROLE + r")?{answer}",
    r"[,(]\s*by\s+(?:" + _ROLE + r")?{answer}",
    r"\battributed\s+to\s+(?:" + _ROLE + r")?{answer}",
    r"\bstands\s+for\s+(?:the\s+element\s+)?{answer}",
    r"\b(?:is|was|are|were)\s+(?:(?:the|a|an)\s+)?(?:" + _ROLE + r")?{answer}",
    r"'s\s+{answer}",
    r"\b(?:called|named|known\s+as)\s+(?:the\s+)?{answer}",
    r"\b(?:chemical\s+)?element\s+{answer}",
    r":\s*(?:the\s+)?{answer}",
)
# The answer is the subject of a different claim. Those spans do not count.
_SUBJECT_SLOTS = (
    r"\b(?:author|writer|composer|inventor|creator)\s+of\s+{answer}",
    r"\bsymbol\s+{answer}",
)

# A clause prefix holding one of these takes back the answer that follows it.
_NEGATION = re.compile(
    r"(?<![" + _WORD + r"])(?:not|never|no|nor|neither|none|nobody|"
    r"rather\s+than|instead\s+of|unlike|than|except|"
    r"mistakenly|wrongly|falsely|incorrectly|confused\s+with|mistaken\s+for)"
    r"(?![" + _WORD + r"])|n't(?![" + _WORD + r"])",
    flags=re.IGNORECASE,
)
_CLAUSE_BREAK = re.compile(
    r"[.!?;,\n]|(?<![" + _WORD + r"])(?:but|while|whereas)(?![" + _WORD + r"])",
    flags=re.IGNORECASE,
)
_SENTENCE_START_FILLER = re.compile(
    r"^[\s\"'`(\[*#>\-]*(?:" + _ROLE + r"|(?:the|a|an)\s+)?$",
    flags=re.IGNORECASE,
)


_FUNCTION_WORDS = (
    r"and|or|of|in|on|at|to|from|with|near|by|for|as|than|not|no|never|but|"
    r"is|was|are|were|be|it|its|he|she|they|this|that|which|who|what|"
    r"where|when|how|why|if|also|like|unlike|except|either|neither|nor"
)
_OPENING_MODIFIERS = re.compile(
    r"^[\s\"'`(\[*#>\-]*(?:(?:the|a|an)\s+)?"
    r"(?:(?!(?:" + _FUNCTION_WORDS + r")\s)[A-Za-z][\w'-]*\s+){1,2}$",
    flags=re.IGNORECASE,
)
_PHRASE_END = re.compile(r"\s*(?:$|[.,;:!?()\n\-]|(?:is|was|are|were)(?![" + _WORD + r"]))", flags=re.IGNORECASE)


def fold_marks(text: str) -> str:
    """NFKD, then drop combining marks. Case and the other characters stay.

    Curly apostrophes become straight ones, so "Camus’s" reads like "Camus's".
    """
    decomposed = unicodedata.normalize("NFKD", text).replace("’", "'")
    return "".join([char for char in decomposed if not unicodedata.combining(char)])


def _needle_pattern(answer: str) -> str | None:
    needle = fold_marks(answer.strip())
    if not needle:
        return None
    # Any run of spaces in the gold string matches any run of whitespace.
    body = r"\s+".join(re.escape(part) for part in needle.split())
    return r"(?<![" + _WORD + r"])" + body + r"(?![" + _WORD + r"])"


def contains_bounded(text: str, answer: str) -> bool:
    """True when answer occurs in text, case-insensitive, on word boundaries.

    "lead" does not match "leader", and "Homer" does not match "Homeric".
    """
    pattern = _needle_pattern(answer)
    if pattern is None:
        return False
    return re.search(pattern, fold_marks(text), flags=re.IGNORECASE) is not None


def _bounded_spans(folded: str, answer: str) -> list[tuple[int, int]]:
    pattern = _needle_pattern(answer)
    if pattern is None or not folded:
        return []
    return [m.span() for m in re.finditer(pattern, folded, flags=re.IGNORECASE)]


def _slot_spans(folded: str, answer: str, templates: tuple[str, ...]) -> set[tuple[int, int]]:
    pattern = _needle_pattern(answer)
    if pattern is None or not folded:
        return set()
    group = "(?P<answer>" + pattern + ")"
    spans = set()
    for template in templates:
        for match in re.finditer(template.replace("{answer}", group), folded, flags=re.IGNORECASE):
            spans.add(match.span("answer"))
    return spans


def _sentence_prefix(folded: str, start: int) -> str:
    prefix = folded[:start]
    cut = max(prefix.rfind("\n"), *(m.end() - 1 for m in re.finditer(r"[.!?]\s", prefix)), -1)
    return prefix[cut + 1 :]


def _clause_prefix(folded: str, start: int) -> str:
    prefix = folded[:start]
    last = None
    for last in _CLAUSE_BREAK.finditer(prefix):
        pass
    return prefix[last.end() :] if last else prefix


def _opens_sentence(folded: str, start: int) -> bool:
    return _SENTENCE_START_FILLER.match(_sentence_prefix(folded, start)) is not None


def _heads_opening_phrase(folded: str, span: tuple[int, int]) -> bool:
    """True when the answer ends a short noun phrase that opens a sentence.

    "Indonesian rupiah (IDR)" and "The Japanese yen." answer a prompt that
    ends in "the". One or two modifier words may come first, but no function
    word, so "Paris and Lyon" and "near Paris" do not count, and the phrase
    must stop at the answer.
    """
    start, end = span
    prefix = _sentence_prefix(folded, start)
    if _OPENING_MODIFIERS.match(prefix) is None:
        return False
    return _PHRASE_END.match(folded[end:]) is not None


def _taken_back(folded: str, span: tuple[int, int]) -> bool:
    start, end = span
    if _NEGATION.search(_clause_prefix(folded, start)):
        return True
    before = folded[:start]
    after = folded[end:]
    # An alternative is a guess, not an answer: "Camus or Sartre", "either Camus".
    if re.search(r"(?<![" + _WORD + r"])(?:or|either)\s+$", before, flags=re.IGNORECASE):
        return True
    if re.match(r"\s*,?\s*or(?![" + _WORD + r"])", after, flags=re.IGNORECASE):
        return True
    # A question is not an assertion: "Was it Albert Camus?"
    closing = re.search(r"[.!?\n]", after)
    if closing and closing.group() == "?":
        return True
    return False


def asserts_answer(text: str, answer: str) -> bool:
    """True when the gold string answers the prompt, not merely appears.

    See the module docstring for the rules.
    """
    folded = fold_marks(text)
    spans = _bounded_spans(folded, answer)
    if not spans:
        return False
    subject = _slot_spans(folded, answer, _SUBJECT_SLOTS)
    objects = _slot_spans(folded, answer, _OBJECT_SLOTS)
    for span in spans:
        if span in subject or _taken_back(folded, span):
            continue
        if span in objects or _opens_sentence(folded, span[0]) or _heads_opening_phrase(folded, span):
            return True
    return False
