"""First-answer judge for the benchmark. Pure Python, no torch, so it tests on CPU.

answer_match.asserts_answer looks for the gold string anywhere it could be an
answer. On real saved generations that let some wrong outputs through ("a
metal. The chemical element iron is a metal" for Fe) and failed right ones
("J.K. Rowling", "Samuel F. B. Morse", "flightless bird", "Bahasa Indonesia").
This judge reads a continuation the way a person grading it would.

1. Names are compared as token sequences after folding accents and a few
   letters NFKD leaves alone (ł, ø, ß, æ). Periods, hyphens and apostrophes
   between tokens do not matter, so "J.K. Rowling" is "J. K. Rowling" and
   "Port-of-Spain" is "Port of Spain". Run-together repeats such as
   "Joseph ConradJoseph Conrad" are split at the case change.
2. A gold answer has variants: a curated alias list (ALIASES: "Kiev" for Kyiv,
   "Bahasa Indonesia" for Indonesian, "renminbi" for yuan), plurals of common
   nouns ("family of crustaceans"), and for people the surname alone
   ("Shakespeare wrote Macbeth", "Dostoevsky, Fyodor"). A bare surname with a
   different first name beside it ("Emily Bronte" for Charlotte Bronte, "Lewis
   Carroll" for C. S. Lewis) does not count.
3. The answer must be the continuation's first answer. That is the head
   clause: the text up to the first sentence end, comma, semicolon,
   parenthesis or "which / who / that / and / but". A head that is only a role
   phrase ("a Russian writer, Fyodor Dostoevsky") reaches into the next clause.
   Inside the head the gold must not be taken back ("not", "rather than", "X
   or Y", a question), must not fill a different claim's slot ("isotope of
   lead", "the platinum group", "the author of X"), and must not come after a
   different answer from the same relation ("hydrogen, and Hg is mercury").
   A head followed by "but ... actually", "but it is not <gold>" or "but ...
   written by" is retracted.
4. When the head holds no answer at all ("unknown.", "a very interesting
   animal."), a later clause still counts if it restates the claim: it names
   the subject, the work ("The poem", "The novel") or a pronoun ("It",
   "which"), then a link ("is", "by", "attributed to", "belongs to"), then the
   gold. "unknown. The poem is attributed to Homer" passes; "a great example
   of this. Jack London was a man who" does not. A head holding a different
   name ("Newport, and its largest city is Providence") blocks this.
5. A generation that stops inside the answer ("written by Antonio Vival") is
   reported as truncated. It is not a hit unless the caller asks for that.

judge() returns a Verdict with hit, reason and truncated. The reasons are
stable strings so reports can count them.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

from answer_match import _NEGATION

VERSION = "answer_judge-1"

PERSON_RELATIONS = {"author", "composer", "inventor"}
COMMON_NOUN_RELATIONS = {"animal", "currency", "element", "language"}

# Folded, lower-cased gold answer -> extra accepted spellings.
ALIASES: dict[str, tuple[str, ...]] = {
    # capitals
    "kyiv": ("Kiev",),
    "sri jayawardenepura kotte": ("Kotte", "Sri Jayewardenepura Kotte"),
    "naypyidaw": ("Nay Pyi Taw", "Naypyitaw", "Naypyidaw City"),
    "saint paul": ("St. Paul", "St Paul"),
    "washington, d.c.": ("Washington DC", "Washington", "District of Columbia"),
    "ulaanbaatar": ("Ulan Bator", "Ulaan Baatar"),
    "astana": ("Nur-Sultan",),
    "port of spain": ("Port-of-Spain",),
    "san jose": ("San Jose",),
    "reykjavik": ("Reykjavík",),
    "n'djamena": ("Ndjamena", "N'Djaména"),
    "tbilisi": ("Tiflis",),
    # languages
    "chinese": ("Mandarin", "Mandarin Chinese", "Standard Chinese", "Putonghua"),
    "indonesian": ("Bahasa Indonesia",),
    "persian": ("Farsi",),
    # currencies
    "yuan": ("renminbi", "RMB"),
    "koruna": ("crown", "korun", "koruny"),
    "krona": ("crown", "kronor", "kronur"),
    "krone": ("crown", "kroner"),
    "ruble": ("rouble",),
    "shekel": ("sheqel", "shekels", "sheqalim"),
    "hryvnia": ("hryvna", "grivna", "hryvnya"),
    "leu": ("lei",),
    "real": ("reais",),
    "pound": ("sterling",),
    "zloty": ("zlotych", "zlote"),
    # elements
    "aluminum": ("aluminium",),
    "cesium": ("caesium",),
    "sulfur": ("sulphur",),
    # animals
    "mollusk": ("mollusc", "molluscs", "mollusca"),
    "cnidarian": ("cnidaria",),
    "crustacean": ("crustacea",),
    "arachnid": ("arachnida",),
    "insect": ("insecta",),
    "amphibian": ("amphibia",),
    "reptile": ("reptilia",),
    "mammal": ("mammalia",),
    # people
    "dante alighieri": ("Dante",),
    "gabriel garcia marquez": ("Garcia Marquez", "Gabriel Garcia-Marquez"),
    "fyodor dostoevsky": ("Dostoyevsky", "Dostoevski", "Dostoyevski"),
    "leo tolstoy": ("Tolstoi", "Lev Tolstoy"),
    "pyotr ilyich tchaikovsky": ("Tchaikovski", "Peter Tchaikovsky", "Tschaikowsky"),
    "george frideric handel": ("Handel", "Haendel"),
    "the wright brothers": (
        "Wright brothers",
        "Orville and Wilbur Wright",
        "Wilbur and Orville Wright",
        "Orville Wright",
        "Wilbur Wright",
    ),
    "johann strauss ii": ("Johann Strauss", "Strauss II", "Johann Strauss Jr"),
    "j. r. r. tolkien": ("Tolkien",),
    "niccolo machiavelli": ("Machiavelli",),
    "antoine de saint-exupery": ("Saint-Exupery",),
    "miguel de cervantes": ("Cervantes", "Miguel de Cervantes Saavedra"),
    "ludwig van beethoven": ("Beethoven",),
}

# Letters NFKD keeps whole. Mapped before matching, both sides.
_LETTER_MAP = str.maketrans(
    {
        "ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D",
        "ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ı": "i",
        "’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-",
    }
)

_TOKEN_SEP = r"[\s.\-',]*"
_W = r"0-9A-Za-z"

# Words that only describe whatever comes next.
_ROLE_NOUNS = (
    r"author|writer|novelist|poet|playwright|dramatist|essayist|philosopher|"
    r"composer|musician|pianist|inventor|scientist|physicist|chemist|engineer|"
    r"mathematician|astronomer|artist|painter|politician|statesman|man|woman|"
    r"person|figure|goldsmith|printer|naturalist|biologist"
)
_ROLE_LEAD = re.compile(
    r"^(?:(?:the|a|an)\s+)?(?:[\w'-]+\s+){0,3}(?:" + _ROLE_NOUNS + r")$",
    re.IGNORECASE,
)

# Nationality and other capitalised words that are not a competing name.
_DESCRIPTIVE_CAPS = {
    "the", "a", "an", "it", "he", "she", "they", "this", "its", "his", "her",
    "american", "british", "english", "french", "german", "greek", "irish",
    "italian", "russian", "spanish", "swedish", "austrian", "polish", "dutch",
    "danish", "norwegian", "scottish", "welsh", "nigerian", "colombian",
    "florentine", "venetian", "roman", "ancient", "sir", "saint", "st", "mr",
    "dr", "lord", "lady", "king", "queen", "god", "bc", "ad", "ce", "bce",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "i", "ii", "iii", "jr",
    "sr", "the", "earth", "sun", "solar", "system", "milky", "way", "europe",
    "africa", "asia", "america", "north", "south", "east", "west", "central",
    "pacific", "atlantic", "indian", "ocean", "sea", "un", "united", "nations",
    "eu", "european", "union", "unesco", "world", "heritage", "site",
}

# The answer fills a slot that belongs to a different claim.
_OTHER_CLAIM_BEFORE = re.compile(
    r"(?:\b(?:author|writer|composer|inventor|creator)\s+of|\bsymbol|"
    r"\bisotopes?\s+of(?:\s+the\s+element)?|\bsources?\s+of|\bcompounds?\s+of|"
    r"\bores?\s+of|\bsalts?\s+of|\bfans?\s+of|\bsame\s+author\s+as|"
    r"\b(?:size|distance|mass|radius|diameter|width|weight|volume)\s+of(?:\s+the)?|"
    r"\btimes(?:\s+the)?|\bthan(?:\s+the)?)\s*$",
    re.IGNORECASE,
)
_OTHER_CLAIM_AFTER = re.compile(
    r"^(?:-(?:like|sized|based|bearing|rich)\b|\s+(?:group|family|series|fan|"
    r"fans|rocket|v\b|compounds?|ores?|isotopes?|dioxide|oxide|chloride|sulfate|"
    r"carbonate|nitrate|alloys?|ions?)\b)",
    re.IGNORECASE,
)

_RETRACTION = re.compile(
    r"^\s*,?\s*but\b[^.!?\n]*?(?:\bactually\b|\breally\b|\bin\s+fact\b|"
    r"\b(?:written|composed|invented|created|painted|authored)\s+by\b)",
    re.IGNORECASE,
)
# "bird, but it is not a bird": the gold comes right after this.
_DENIAL = re.compile(
    r"^\s*,?\s*but\s+(?:it|he|she|this|they)\s+(?:is|was|are|were)\s*n[o']t\s+(?:(?:a|an|the)\s+)?",
    re.IGNORECASE,
)

# A restating clause opens with one of these before the link and the gold.
_WORK_NOUNS = (
    r"poem|poems|novel|book|books|play|opera|ballet|work|story|tragedy|comedy|"
    r"piece|symphony|song|composition|invention|device|machine|series|epic|"
    r"novella|music|sonata|concerto|suite|essay|treatise|dialogue"
)
_PRONOUN_REF = re.compile(
    r"^\s*(?:it|he|she|they|this|which|who|that|(?:the|this)\s+(?:" + _WORK_NOUNS + r"))\b",
    re.IGNORECASE,
)
_LINK = re.compile(
    r"\b(?:is|was|are|were|'s|by|to|wrote|written|composed|invented|created|"
    r"discovered|called|named|known\s+as|belongs\s+to|classified\s+as)\b",
    re.IGNORECASE,
)

_SENTENCE_END = re.compile(
    r"(?<![A-Z])(?<!\bSt)(?<!\bMr)(?<!\bDr)(?<!\bJr)(?<!\bSr)(?<!\bMt)(?<!\bvs)"
    r"[.!?](?=\s|$|[\"')\]])|\n"
)
_CLAUSE_BREAK = re.compile(
    r"[,;(\[]|(?<![" + _W + r"])(?:which|who|whom|whose|that|and|but|while|whereas|where)(?![" + _W + r"])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Verdict:
    hit: bool
    reason: str
    truncated: bool = False

    def as_dict(self) -> dict:
        return {"hit": self.hit, "reason": self.reason, "truncated": self.truncated}


def prepare(text: str) -> str:
    """Fold accents and odd letters, split run-together repeats. Case stays."""
    text = str(text).translate(_LETTER_MAP)
    text = unicodedata.normalize("NFKD", text)
    # A list, not a generator: one machine with faulty hardware raised
    # "'str_ascii_iterator' object is not callable" on the generator form.
    combining = unicodedata.combining
    text = "".join([char for char in text if not combining(char)])
    # "ConradJoseph" -> "Conrad Joseph"; "McCartney" stays (one capital after Mc).
    text = re.sub(r"(?<=[a-z]{2})(?=[A-Z][a-z])", " ", text)
    return text


def _key(answer: str) -> str:
    return prepare(answer).strip().lower()


def _tokens(answer: str) -> list[str]:
    return [token for token in re.split(r"[^0-9A-Za-z]+", prepare(answer)) if token]


def _variant_pattern(tokens: list[str], plural: bool) -> str:
    body = _TOKEN_SEP.join(re.escape(token) for token in tokens)
    if plural:
        body += r"(?:s|es)?"
    return r"(?<![" + _W + r"])" + body + r"(?![" + _W + r"])"


@dataclass(frozen=True)
class _Variant:
    pattern: re.Pattern
    surname_only: bool
    tokens: tuple[str, ...]


def _surname(tokens: list[str]) -> list[str] | None:
    trimmed = [t for t in tokens if t.lower() not in {"ii", "iii", "jr", "sr"}]
    if len(trimmed) < 2:
        return None
    last = trimmed[-1]
    if len(last) < 3 or last.lower() == "brothers":
        return None
    # "Saint-Exupery" keeps both halves.
    if len(trimmed) >= 3 and trimmed[-2].lower() in {"saint", "de", "van", "von", "da", "del"}:
        if trimmed[-2].lower() == "saint":
            return trimmed[-2:]
    return [last]


def variants(answer: str, relation: str = "") -> list[_Variant]:
    return list(_variants(answer, relation))


@lru_cache(maxsize=4096)
def _variants(answer: str, relation: str) -> tuple[_Variant, ...]:
    gold_tokens = _tokens(answer)
    if not gold_tokens:
        return ()
    plural = relation in COMMON_NOUN_RELATIONS and len(gold_tokens) == 1
    seen: set[tuple[str, ...]] = set()
    out: list[_Variant] = []

    def add(tokens: list[str], surname_only: bool = False) -> None:
        key = tuple(t.lower() for t in tokens)
        if not tokens or key in seen:
            return
        seen.add(key)
        out.append(
            _Variant(
                re.compile(_variant_pattern(tokens, plural and len(tokens) == 1), re.IGNORECASE),
                surname_only,
                key,
            )
        )

    add(gold_tokens)
    if gold_tokens[0].lower() == "the" and len(gold_tokens) > 1:
        add(gold_tokens[1:])
    for alias in ALIASES.get(_key(answer), ()):
        add(_tokens(alias))
    if relation in PERSON_RELATIONS or (not relation and len(gold_tokens) > 1 and answer[:1].isupper()):
        surname = _surname(gold_tokens)
        if surname:
            add(surname, surname_only=True)
    return tuple(out)


def _other_person_beside(text: str, span: tuple[int, int], gold: set[str]) -> bool:
    """A bare surname next to a different capitalised name is someone else."""
    before = re.search(r"([A-Z][a-z]+)\s+$", text[: span[0]])
    after = re.match(r"\s+([A-Z][a-z]+)", text[span[1] :])
    for found in (before, after):
        if not found:
            continue
        word = found.group(1).lower()
        if word in gold or word in _DESCRIPTIVE_CAPS:
            continue
        if found is before and _sentence_start(text, found.start(1)):
            # "Composer Bach" opens a sentence; a capital there proves nothing.
            continue
        return True
    return False


def _sentence_start(text: str, index: int) -> bool:
    prefix = text[:index].rstrip(" \t\"'*(")
    return not prefix or prefix[-1] in ".!?\n:"


def find_mentions(text: str, answer: str, relation: str = "") -> list[tuple[int, int]]:
    """Spans in prepared text where the gold answer or a variant occurs."""
    gold = {t.lower() for t in _tokens(answer)}
    spans: list[tuple[int, int]] = []
    for variant in variants(answer, relation):
        for match in variant.pattern.finditer(text):
            span = match.span()
            if variant.surname_only and _other_person_beside(text, span, gold):
                continue
            if any(s[0] <= span[0] < s[1] for s in spans):
                continue
            spans.append(span)
    spans.sort()
    return spans


def _first_sentence_end(text: str, start: int) -> int:
    match = _SENTENCE_END.search(text, start)
    return match.start() if match else len(text)


def _clauses(text: str) -> list[tuple[int, int]]:
    """(start, end) of each clause, sentence by sentence."""
    out = []
    pos = 0
    n = len(text)
    while pos < n:
        end = _first_sentence_end(text, pos)
        sentence_start = pos
        for brk in _CLAUSE_BREAK.finditer(text, sentence_start, end):
            if brk.start() > sentence_start:
                out.append((sentence_start, brk.start()))
            sentence_start = brk.start()
            if text[brk.start()] in ",;([":
                sentence_start = brk.end()
        if end > sentence_start:
            out.append((sentence_start, end))
        pos = end + 1
    return [(s, e) for s, e in out if text[s:e].strip(" \t\"'*:-")]


def _short_descriptor(piece: str) -> bool:
    """One to three lower-case words: "free-swimming", "vertebrate"."""
    words = piece.split()
    return 0 < len(words) <= 3 and all(re.fullmatch(r"[a-z][a-z'-]*", w) for w in words)


def _same_sentence(text: str, a: int, b: int) -> bool:
    return _SENTENCE_END.search(text, a, b) is None


def _head(text: str, clauses: list[tuple[int, int]], relation: str = "") -> tuple[int, int, int]:
    """Start and end of the head clause, and how many clauses it spans.

    A head that is only a role phrase ("a Russian writer,") reaches into the
    next clause. For common nouns a head of one to three lower-case words
    ("free-swimming, planktonic cnidarian", "vertebrate, and a mammal") does
    too, up to two more clauses, inside the first sentence.
    """
    if not clauses:
        return 0, 0, 0
    start, end = clauses[0]
    used = 1
    extra = 0
    while used < len(clauses) and _same_sentence(text, start, clauses[used][0]):
        piece = text[start:end].strip(" \t\"'*:-,")
        last = text[clauses[used - 1][0] : clauses[used - 1][1]].strip(" \t\"'*:-,")
        if _ROLE_LEAD.match(piece):
            pass
        elif relation in COMMON_NOUN_RELATIONS and extra < 2 and _short_descriptor(last):
            extra += 1
        else:
            break
        end = clauses[used][1]
        used += 1
    return start, end, used


def _taken_back(text: str, clause_start: int, span: tuple[int, int]) -> bool:
    prefix = text[clause_start : span[0]]
    if _NEGATION.search(prefix):
        return True
    if re.search(r"(?<![" + _W + r"])(?:or|either)\s+$", text[: span[0]], re.IGNORECASE):
        return True
    if re.match(r"\s*,?\s*or(?![" + _W + r"])", text[span[1] :], re.IGNORECASE):
        return True
    closing = _SENTENCE_END.search(text, span[1])
    if closing and text[closing.start()] == "?":
        return True
    return False


def _other_claim(text: str, span: tuple[int, int]) -> bool:
    return bool(_OTHER_CLAIM_BEFORE.search(text[: span[0]]) or _OTHER_CLAIM_AFTER.match(text[span[1] :]))


def _competitor_spans(text: str, start: int, end: int, competitors: Iterable[str], relation: str) -> list[int]:
    found = []
    region = text[start:end]
    for other in competitors:
        for variant in variants(other, relation):
            if variant.surname_only:
                continue
            for match in variant.pattern.finditer(region):
                found.append(start + match.start())
    return found


def _names_in(text: str, start: int, end: int, ignore: set[str]) -> list[int]:
    """Capitalised words that look like a name, outside the prompt's words."""
    out = []
    for match in re.finditer(r"(?<![" + _W + r"'])[A-Z][a-z]+(?:[-'][A-Za-z]+)?", text[start:end]):
        word = re.sub(r"'s$", "", match.group().lower())
        index = start + match.start()
        if word in _DESCRIPTIVE_CAPS or word in ignore:
            continue
        if _sentence_start(text, index) and word in _OPENERS:
            continue
        out.append(index)
    return out


_OPENERS = {
    "the", "a", "an", "it", "he", "she", "they", "this", "these", "that", "there",
    "what", "who", "which", "when", "where", "why", "how", "in", "on", "at", "of",
    "unknown", "not", "no", "yes", "its", "his", "her", "their", "however",
    "also", "one", "some", "many", "most", "all", "both", "each", "first",
}


def _truncated_answer(text: str, answer: str, relation: str) -> int | None:
    """Index where the text ends partway through the gold answer, if it does."""
    candidates = [" ".join(_tokens(answer)).lower()]
    for alias in ALIASES.get(_key(answer), ()):
        candidates.append(" ".join(_tokens(alias)).lower())
    tail_text = prepare(text).rstrip(" \t\n.,;:-'\"")
    # Same canonical form as the candidates, keeping an index map back.
    canon_chars = []
    index_map = []
    previous_space = True
    for index, char in enumerate(tail_text):
        if char.isalnum():
            canon_chars.append(char.lower())
            index_map.append(index)
            previous_space = False
        elif not previous_space:
            canon_chars.append(" ")
            index_map.append(index)
            previous_space = True
    canon = "".join(canon_chars).rstrip()
    for full in candidates:
        for k in range(len(full) - 1, 3, -1):
            prefix = full[:k].rstrip()
            if len(prefix.replace(" ", "")) < 4 or not canon.endswith(prefix):
                continue
            begin = len(canon) - len(prefix)
            if begin > 0 and canon[begin - 1] != " ":
                continue
            return index_map[begin]
    return None


def _denied(text: str, pos: int, mentions: list[tuple[int, int]]) -> bool:
    found = _DENIAL.match(text[pos:])
    if not found:
        return False
    return any(s[0] == pos + found.end() for s in mentions)


def _subject_pattern(subject: str) -> re.Pattern | None:
    tokens = _tokens(subject)
    if not tokens:
        return None
    return re.compile(_variant_pattern(tokens, False), re.IGNORECASE)


def _restates(text: str, clause: tuple[int, int], span: tuple[int, int], subject_re: re.Pattern | None) -> bool:
    start, end = clause
    sentence_start = start
    # The subject may sit earlier in the same sentence.
    sent_begin = max((m.end() for m in _SENTENCE_END.finditer(text, 0, start)), default=0)
    before = text[start : span[0]]
    ref_end = None
    pronoun = _PRONOUN_REF.match(before)
    if pronoun:
        ref_end = start + pronoun.end()
    elif subject_re is not None:
        found = subject_re.search(text, sent_begin, span[0])
        if found:
            ref_end = found.end()
    if ref_end is None:
        return False
    link_region = text[ref_end : span[0]]
    if not _LINK.search(link_region):
        return False
    if _NEGATION.search(text[sentence_start : span[0]]):
        return False
    return True


def judge(
    text: str,
    answer: str,
    prompt: str = "",
    subject: str = "",
    relation: str = "",
    competitors: Iterable[str] = (),
    count_truncated: bool = False,
) -> Verdict:
    """Decide whether a continuation gives the gold answer as its answer."""
    prepared = prepare(text or "")
    body_start = len(prepared) - len(prepared.lstrip(" \t\n,:;-\"'*"))
    clauses = _clauses(prepared)
    if not clauses or not prepared[body_start:].strip():
        return Verdict(False, "empty")
    competitors = [c for c in competitors if _key(c) != _key(answer)]
    mentions = find_mentions(prepared, answer, relation)
    head_start, head_end, head_used = _head(prepared, clauses, relation)

    head_mentions = [s for s in mentions if head_start <= s[0] < head_end]
    rivals = sorted(_competitor_spans(prepared, head_start, head_end, competitors, relation))
    gold_words = {t.lower() for t in _tokens(answer)}
    for alias in ALIASES.get(_key(answer), ()):
        gold_words.update(t.lower() for t in _tokens(alias))
    prompt_words = {t.lower() for t in _tokens(prompt)} | {t.lower() for t in _tokens(subject)}
    for span in head_mentions:
        if rivals and rivals[0] < span[0]:
            return Verdict(False, "other_answer_first")
        clause_start = max(s for s, _ in clauses if s <= span[0])
        if _taken_back(prepared, clause_start, span):
            return Verdict(False, "taken_back")
        if _other_claim(prepared, span):
            continue
        clause_end = next(e for s, e in clauses if s <= span[0] < e)
        if _RETRACTION.match(prepared[clause_end:]) or _denied(prepared, clause_end, mentions):
            return Verdict(False, "retracted")
        return Verdict(True, "first_answer")
    if rivals:
        return Verdict(False, "other_answer_first")

    cut = _truncated_answer(prepared, answer, relation)
    # The head answered with a different name: nothing later can rescue it.
    head_names = [
        i
        for i in _names_in(prepared, head_start, head_end, prompt_words | gold_words)
        if not any(s[0] <= i < s[1] for s in mentions) and (cut is None or i < cut)
    ]
    blocked = bool(head_names)

    subject_re = _subject_pattern(subject)
    if not blocked:
        for span in mentions:
            if span[0] < head_end:
                continue
            clause = next(((s, e) for s, e in clauses if s <= span[0] < e), None)
            if clause is None or _other_claim(prepared, span):
                continue
            if _restates(prepared, clause, span, subject_re):
                if _RETRACTION.match(prepared[span[1] :]):
                    return Verdict(False, "retracted")
                return Verdict(True, "restated")

    if cut is not None and not blocked:
        clause = next(((s, e) for s, e in clauses if s <= cut < e), None)
        in_head = head_start <= cut < max(head_end, head_start + 1) or (clause is not None and clause[0] <= head_end and clauses.index(clause) < head_used)
        if in_head or (clause is not None and _restates(prepared, clause, (cut, len(prepared)), subject_re)):
            return Verdict(count_truncated, "truncated", truncated=True)
    if blocked:
        return Verdict(False, "other_name_first")
    if mentions:
        return Verdict(False, "mentioned_not_answered")
    return Verdict(False, "absent")


def relation_pool(rows: Iterable[dict]) -> dict[str, list[str]]:
    """Gold answers grouped by relation, the competitors for judge()."""
    pool: dict[str, list[str]] = {}
    for row in rows:
        relation = row.get("relation", "")
        answer = row.get("answer", "")
        if not answer:
            continue
        bucket = pool.setdefault(relation, [])
        if answer not in bucket:
            bucket.append(answer)
    return pool


def judge_row(row: dict, text: str, pool: dict[str, list[str]] | None = None, count_truncated: bool = False) -> Verdict:
    relation = row.get("relation", "")
    return judge(
        text,
        row["answer"],
        prompt=row.get("prompt", ""),
        subject=row.get("subject", ""),
        relation=relation,
        competitors=(pool or {}).get(relation, ()),
        count_truncated=count_truncated,
    )
