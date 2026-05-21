"""
disambiguator.py
----------------
Context-aware word-sense disambiguator for Hokkien (POJ) → Indonesian translation.

When a POJ token maps to multiple Indonesian words across vocabulary categories
(e.g. 'bo' → 'tidak ada' / 'istri' / 'tidak'), this module examines the
surrounding tokens in the sentence and scores each candidate by how well it
fits the local context.

Scoring signals
---------------
1. **POS context clues** – patterns of nearby known verbs, nouns, adjectives, or
   particles that increase/decrease the probability of each sense.
2. **Positional heuristics** – e.g. a token right after a subject pronoun and
   before a noun is more likely a verb than a kinship noun.
3. **Category priority** – a learned default priority order used as a tiebreaker
   when contextual signals are weak.

The disambiguator is injected into WordByWordModel and IndonesianToHokkienModel
at construction time.  It adds zero latency for unambiguous tokens (fast-path).

Usage
-----
    from disambiguator import ContextDisambiguator
    dis = ContextDisambiguator.from_vocab_block(raw_json["vocabulary"])
    best = dis.disambiguate("bo", context_tokens=["goa", "u", "bo", "peng-iu"], position=2)
    # → "tidak ada"
"""

from __future__ import annotations

import unicodedata
from typing import Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _strip(text: str) -> str:
    """Strip POJ tone-diacritics and lowercase (mirrors POJTokenizer)."""
    nfd = unicodedata.normalize("NFD", text.strip())
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped).lower()


# ─────────────────────────────────────────────────────────────────────────────
# Category metadata
# ─────────────────────────────────────────────────────────────────────────────

# Default priority when no context signal distinguishes candidates.
# Lower index = higher priority.
_CATEGORY_PRIORITY: List[str] = [
    "pronouns",
    "verbs",
    "adverbs_particles",
    "adjectives",
    "nouns_people",
    "nouns_place",
    "nouns_food",
    "nature_environment",
    "common_objects",
    "numbers",
    "greetings_phrases",
    "religious_cultural",
    "emotions_states",
    "time_expressions",
    "body",
]

# Which categories are "verbal" (clue: nearby subject pronoun → verbal meaning)
_VERBAL_CATS = {"verbs", "adverbs_particles"}
# Which categories are "nominal"
_NOMINAL_CATS = {"nouns_people", "nouns_place", "nouns_food", "common_objects",
                 "nature_environment", "body"}
# Which categories are "adjectival"
_ADJECTIVAL_CATS = {"adjectives", "emotions_states"}


# ─────────────────────────────────────────────────────────────────────────────
# Context rule definitions
# ─────────────────────────────────────────────────────────────────────────────

# For each ambiguous POJ token we define explicit sense rules.
# Each rule is: (sense_indonesian_prefix, score_delta, trigger_fn)
# trigger_fn(left_tokens, right_tokens) -> bool
# If trigger fires, score_delta is added to that sense's score.

def _has_any(tokens: List[str], wordset: frozenset) -> bool:
    return any(t in wordset for t in tokens)


# Subject pronouns – when these appear to the left, a verb/particle sense is
# more likely than a kinship noun.
_SUBJECT_PRONOUNS = frozenset({"goa", "li", "i", "lan", "goan", "in"})

# Possessive marker – when "e" appears between pronoun and the ambiguous token,
# it signals a noun phrase (possession).
_POSSESS_MARKER = frozenset({"e"})

# Verb auxiliaries that precede objects (after these, a noun sense is likely)
_VERB_AUX = frozenset({"beh", "ai", "u", "bo", "tioh", "thang", "hiau"})

# Existential / negation context: "u / bo + X" → X is likely a noun
_EXIST_VERBS = frozenset({"u", "bo"})

# Copula 'si' → next token is a noun / predicate nominal
_COPULA = frozenset({"si"})

# Greeting / sentence-final particles
_SENTENCE_FINAL = frozenset({"ah", "lah", "ne", "oh", "bo", "a"})

# Quantity / number tokens → next token is probably a noun (classifier)
_NUMBERS = frozenset({
    "chit", "nn", "sa", "si", "go", "lak", "chhit", "peh", "kau", "chap",
    "it", "ji", "san", "sann",
})

# Known POJ verbs (stripped) — used in context checks below
_KNOWN_VERBS = frozenset({
    "khi", "lai", "kong", "thian", "khoan", "chhoe", "boe", "be", "tng",
    "cho", "siu", "chai", "hiau", "tioh", "thang", "ki-to", "po-pi",
    "thiang", "hioh", "ho", "tau", "phah", "kio", "ng-bang", "kam",
    "tan", "kian", "hioh-khun", "phah-sng", "tau-saⁿ-kang", "chiah",
    "lim", "khun", "teh",
})


# ─────────────────────────────────────────────────────────────────────────────
# Candidate dataclass
# ─────────────────────────────────────────────────────────────────────────────

class _Candidate:
    __slots__ = ("indonesian", "category", "priority", "score")

    def __init__(self, indonesian: str, category: str):
        self.indonesian = indonesian
        self.category = category
        self.priority = (
            _CATEGORY_PRIORITY.index(category)
            if category in _CATEGORY_PRIORITY
            else len(_CATEGORY_PRIORITY)
        )
        self.score: float = 0.0

    def __repr__(self):
        return (f"_Candidate(indonesian={self.indonesian!r}, "
                f"cat={self.category}, score={self.score:.1f})")


# ─────────────────────────────────────────────────────────────────────────────
# Main disambiguator
# ─────────────────────────────────────────────────────────────────────────────

class ContextDisambiguator:
    """
    Resolves ambiguous POJ tokens to the most context-appropriate Indonesian
    translation.

    Parameters
    ----------
    collision_map : dict[str, list[_Candidate]]
        Maps each ambiguous (stripped) POJ token to its list of candidates.
        Built by ``from_vocab_block``.
    window : int
        How many tokens to look left/right of the target token (default: 3).
    """

    def __init__(
        self,
        collision_map: Dict[str, List[_Candidate]],
        window: int = 3,
    ):
        self._map = collision_map
        self.window = window

    # ── Construction ─────────────────────────────────────────────────────────

    @classmethod
    def from_vocab_block(cls, vocab_block: dict, window: int = 3) -> "ContextDisambiguator":
        """
        Build the disambiguator directly from the raw ``vocabulary`` block of
        dataset.json.  Only tokens with ≥2 distinct Indonesian meanings are
        added to the collision map.
        """
        from collections import defaultdict

        raw: Dict[str, List[_Candidate]] = defaultdict(list)

        for category, entries in vocab_block.items():
            if category == "description" or not isinstance(entries, list):
                continue
            for item in entries:
                if "poj" not in item or "indonesian" not in item:
                    continue
                key = _strip(item["poj"])
                # Avoid duplicate (poj, indonesian) pairs across categories
                candidate = _Candidate(item["indonesian"], category)
                raw[key].append(candidate)

        # Keep only genuinely ambiguous tokens (multiple distinct Indonesian values)
        collision_map: Dict[str, List[_Candidate]] = {}
        for key, candidates in raw.items():
            unique_meanings = {c.indonesian for c in candidates}
            if len(unique_meanings) > 1:
                collision_map[key] = candidates

        return cls(collision_map, window=window)

    # ── Fast-path check ───────────────────────────────────────────────────────

    def is_ambiguous(self, token: str) -> bool:
        """Return True iff this token has multiple possible translations."""
        return _strip(token) in self._map

    # ── Core disambiguation ───────────────────────────────────────────────────

    def disambiguate(
        self,
        token: str,
        context_tokens: List[str],
        position: int,
    ) -> Optional[str]:
        """
        Choose the best Indonesian translation for *token* given its position
        in *context_tokens*.

        Returns the best Indonesian string, or None if the token is not
        registered as ambiguous (caller should fall back to its own lookup).

        Parameters
        ----------
        token : str
            The raw POJ token to resolve (tone marks will be stripped).
        context_tokens : list[str]
            All tokens in the sentence (already stripped / lowercased).
        position : int
            Index of *token* inside *context_tokens*.
        """
        key = _strip(token)
        if key not in self._map:
            return None

        candidates = [
            _Candidate(c.indonesian, c.category)
            for c in self._map[key]
        ]

        left = context_tokens[max(0, position - self.window): position]
        right = context_tokens[position + 1: position + 1 + self.window]

        self._apply_context_scores(key, candidates, left, right, position, context_tokens)

        # Sort: highest score first; ties broken by category priority (lower = better)
        candidates.sort(key=lambda c: (-c.score, c.priority))
        return candidates[0].indonesian

    # ── Scoring rules ─────────────────────────────────────────────────────────

    def _apply_context_scores(
        self,
        key: str,
        candidates: List[_Candidate],
        left: List[str],
        right: List[str],
        position: int,
        all_tokens: List[str],
    ):
        """
        Mutate each candidate's `score` in-place based on surrounding tokens.
        Rules are applied in order; multiple rules can fire for one candidate.
        """
        # ── Generic structural rules ─────────────────────────────────────────

        # Rule 1: Subject pronoun immediately left → verbal / particle meaning
        if left and left[-1] in _SUBJECT_PRONOUNS:
            for c in candidates:
                if c.category in _VERBAL_CATS:
                    c.score += 3.0
                elif c.category in _NOMINAL_CATS:
                    c.score -= 1.5

        # Rule 2: Possessive marker "e" immediately left → noun meaning
        if left and left[-1] in _POSSESS_MARKER:
            for c in candidates:
                if c.category in _NOMINAL_CATS:
                    c.score += 3.0
                elif c.category in _VERBAL_CATS:
                    c.score -= 1.5

        # Rule 3: Verb auxiliary (beh/ai/u/tioh…) immediately left of target → noun object
        if left and left[-1] in _VERB_AUX:
            for c in candidates:
                if c.category in _NOMINAL_CATS:
                    c.score += 2.0

        # Rule 4: Existential/negation "u / bo" immediately left → noun phrase
        if left and left[-1] in _EXIST_VERBS:
            for c in candidates:
                if c.category in _NOMINAL_CATS:
                    c.score += 2.5
                elif c.category in _VERBAL_CATS:
                    c.score -= 1.0

        # Rule 5: Copula "si" left of target → predicate nominal / adjective
        if left and left[-1] in _COPULA:
            for c in candidates:
                if c.category in _NOMINAL_CATS | _ADJECTIVAL_CATS:
                    c.score += 2.0

        # Rule 6: Number / classifier left of target → noun sense
        if left and left[-1] in _NUMBERS:
            for c in candidates:
                if c.category in _NOMINAL_CATS:
                    c.score += 2.5

        # Rule 7: Known verb immediately right → current token is an adverb/particle
        if right and right[0] in _KNOWN_VERBS:
            for c in candidates:
                if c.category in {"adverbs_particles"}:
                    c.score += 2.0

        # Rule 8: First position in sentence (position == 0) → likely subject / pronoun
        if position == 0:
            for c in candidates:
                if c.category in {"pronouns", "nouns_people"}:
                    c.score += 1.5

        # Rule 9: Sentence-final position → particle / interjection sense
        if position == len(all_tokens) - 1:
            for c in candidates:
                if c.category in {"adverbs_particles"}:
                    c.score += 1.5

        # ── Token-specific fine-tuned rules ──────────────────────────────────

        # 'bo': verb=tidak ada | noun=istri | adverb=tidak
        if key == "bo":
            # "u bo" as a question tag (have-or-not?) → negation/tidak ada
            # This pattern: subject + u + bo  OR  ...verb + bo (sentence-final)
            if left and left[-1] == "u":
                for c in candidates:
                    if c.indonesian in ("tidak ada", "tidak"):
                        c.score += 4.0  # outweigh the existential-noun rule
                    if c.indonesian == "istri":
                        c.score -= 3.0
            # "goa bo X" or "li bo X" → particle/negation sense
            elif _has_any(left, _SUBJECT_PRONOUNS) and right:
                for c in candidates:
                    if c.indonesian == "tidak":
                        c.score += 2.0
            # "i e bo" (his wife) → noun
            if left and left[-1] in _POSSESS_MARKER:
                for c in candidates:
                    if c.indonesian == "istri":
                        c.score += 4.0

        # 'kian': verb=berjalan | noun=anak | emotion=takut
        if key == "kian":
            # "goa kian" (sentence-final, no following verb) → scared (emotion)
            if left and left[-1] in _SUBJECT_PRONOUNS and not right:
                for c in candidates:
                    if c.indonesian == "takut":
                        c.score += 4.0  # strong signal: statement of fear
                    if c.indonesian == "berjalan":
                        c.score -= 1.0
            # "u kian" / "i e kian" → child (noun)
            if (left and left[-1] in _EXIST_VERBS) or \
               (len(left) >= 2 and left[-1] in _POSSESS_MARKER):
                for c in candidates:
                    if c.indonesian == "anak":
                        c.score += 4.0
            # "kian khi" (walk go → go for a walk) → verb
            if right and right[0] in {"khi", "lai", "tng"}:
                for c in candidates:
                    if c.indonesian == "berjalan":
                        c.score += 3.0

        # 'kong': verb=bicara | noun=kakek
        if key == "kong":
            # "i kong" / "goa kong" → speak
            if left and left[-1] in _SUBJECT_PRONOUNS:
                for c in candidates:
                    if c.indonesian == "bicara":
                        c.score += 3.0
            # "goa e kong" → my grandfather
            if left and left[-1] in _POSSESS_MARKER:
                for c in candidates:
                    if c.indonesian == "kakek":
                        c.score += 4.0

        # 'si': verb=adalah | number=empat
        if key == "si":
            # "chit si" (this is) / "X si Y" copula pattern → adalah
            if left and (left[-1] in _SUBJECT_PRONOUNS or left[-1] in {"chit", "hit"}):
                for c in candidates:
                    if c.indonesian == "adalah":
                        c.score += 3.0
            # After a number or before a number → empat
            if (left and left[-1] in _NUMBERS) or (right and right[0] in _NUMBERS):
                for c in candidates:
                    if c.indonesian == "empat":
                        c.score += 3.0

        # 'ho': verb=memberi | adj=bagus | noun=hujan
        if key == "ho":
            # "ho li" / "ho goa" → give (verb: ho + pronoun)
            if right and right[0] in _SUBJECT_PRONOUNS:
                for c in candidates:
                    if c.indonesian == "memberi":
                        c.score += 3.5
            # "chin ho" → very good (adjective)
            if left and left[-1] == "chin":
                for c in candidates:
                    if c.indonesian == "bagus":
                        c.score += 4.0
            # "loh ho" / "lok ho" → raining (noun, set phrase)
            if left and left[-1] in {"loh", "lok"}:
                for c in candidates:
                    if c.indonesian == "hujan":
                        c.score += 5.0
            # Sentence-final "ho?" or "ho!" → good (adjective)
            if position == len(all_tokens) - 1:
                for c in candidates:
                    if c.indonesian == "bagus":
                        c.score += 2.0

        # 'ang': noun=suami | adj=merah
        if key == "ang":
            # "i e ang" → husband
            if left and left[-1] in _POSSESS_MARKER:
                for c in candidates:
                    if c.indonesian == "suami":
                        c.score += 4.0
            # "chin ang" / color context → red
            if left and left[-1] == "chin":
                for c in candidates:
                    if c.indonesian == "merah":
                        c.score += 4.0

        # 'chit': pronoun=ini | number=satu
        if key == "chit":
            # "chit e X" (this-CLASSIFIER noun) → satu when followed by classifier
            if right and right[0] in {"e", "-e"}:
                # ambiguous — could be "this" or "one"
                # if a noun follows the classifier → "one" is more natural count
                if len(right) >= 2:
                    for c in candidates:
                        if c.indonesian == "satu":
                            c.score += 1.5
            # "chit-e si sian?" → ini
            if right and right[0] in {"si", "e"}:
                for c in candidates:
                    if c.indonesian == "ini":
                        c.score += 2.0

        # 'tng': verb=kembali | adj=panjang
        if key == "tng":
            # "beh tng" / "tng khi" → kembali
            if (left and left[-1] in {"beh", "ai"}) or \
               (right and right[0] in {"khi", "lai"}):
                for c in candidates:
                    if c.indonesian == "kembali":
                        c.score += 3.0
            # "chin tng" → panjang
            if left and left[-1] == "chin":
                for c in candidates:
                    if c.indonesian == "panjang":
                        c.score += 4.0

        # 'sian': pronoun=apa | place=kota | adj=lelah
        if key == "sian":
            # "chit-e si sian?" / sentence-final question → apa
            if right and right[0] in {"?", "ne", "bo"}:
                for c in candidates:
                    if c.indonesian == "apa":
                        c.score += 3.0
            # "chin sian" → lelah
            if left and left[-1] == "chin":
                for c in candidates:
                    if c.indonesian == "lelah":
                        c.score += 4.0

        # 'sin': noun=Tuhan | adj=baru
        if key == "sin":
            # "sin ah" / sentence-initial → Tuhan (religious)
            if position == 0 or (right and right[0] in {"ah", "thiang", "e"}):
                for c in candidates:
                    if c.indonesian == "Tuhan":
                        c.score += 3.0
            # "chin sin" / after copula → baru
            if left and left[-1] in {"si", "chin"}:
                for c in candidates:
                    if c.indonesian == "baru":
                        c.score += 3.0

        # 'te': food=teh | adj=pendek | nature=bumi
        if key == "te":
            # "lim te" → teh (drink tea)
            if left and left[-1] in {"lim", "beh"}:
                for c in candidates:
                    if c.indonesian == "teh":
                        c.score += 5.0
            # "chin te" → pendek
            if left and left[-1] == "chin":
                for c in candidates:
                    if c.indonesian == "pendek":
                        c.score += 4.0

        # 'thang': verb=boleh | noun=jendela
        if key == "thang":
            # "li thang X" → boleh (may/can)
            if left and left[-1] in _SUBJECT_PRONOUNS:
                for c in candidates:
                    if c.indonesian == "boleh":
                        c.score += 3.0
            # "i e thang" / after possessive → jendela
            if left and left[-1] in _POSSESS_MARKER:
                for c in candidates:
                    if c.indonesian == "jendela":
                        c.score += 4.0

        # 'chi': noun_people=kakak perempuan | object=uang
        if key == "chi":
            # "goa e chi" → sister
            if left and left[-1] in _POSSESS_MARKER:
                for c in candidates:
                    if c.indonesian == "kakak perempuan":
                        c.score += 4.0
            # "u chi" / "bo chi" → money
            if left and left[-1] in _EXIST_VERBS:
                for c in candidates:
                    if c.indonesian == "uang":
                        c.score += 4.0

        # 'ti': noun_people=adik laki-laki | food=babi
        if key == "ti":
            # "goa e ti" → younger brother
            if left and left[-1] in _POSSESS_MARKER:
                for c in candidates:
                    if c.indonesian == "adik laki-laki":
                        c.score += 4.0
            # "chiah ti" / "beh ti" → pork
            if left and left[-1] in {"chiah", "beh", "boe", "be"}:
                for c in candidates:
                    if c.indonesian == "babi":
                        c.score += 4.0

        # 'hioh': verb=istirahat | food=daun
        if key == "hioh":
            # "beh hioh" / "teh hioh" → istirahat
            if left and left[-1] in {"beh", "teh", "tioh"}:
                for c in candidates:
                    if c.indonesian == "istirahat":
                        c.score += 4.0
            # after "chit" or classifier → daun (leaf)
            if left and left[-1] in _NUMBERS:
                for c in candidates:
                    if c.indonesian == "daun":
                        c.score += 4.0

        # 'chhiu': body=tangan | nature=pohon
        if key == "chhiu":
            # "i e chhiu" → hand (body part, possessed)
            if left and left[-1] in _POSSESS_MARKER:
                for c in candidates:
                    if c.indonesian == "tangan":
                        c.score += 3.0
            # "chit chhiu" / "toa chhiu" → pohon (large tree)
            if left and left[-1] in {*_NUMBERS, "toa", "sio"}:
                for c in candidates:
                    if c.indonesian == "pohon":
                        c.score += 3.0

    # ── Convenience: translate a full token list ──────────────────────────────

    def resolve_tokens(
        self,
        tokens: List[str],
        vocab: Dict[str, str],
    ) -> List[Tuple[str, str]]:
        """
        Given a list of (already stripped/lowercased) POJ tokens and a vocab
        lookup dict, return a list of (token, indonesian) pairs with
        disambiguation applied for ambiguous tokens.

        Parameters
        ----------
        tokens : list[str]
            Stripped/lowercased POJ tokens.
        vocab : dict[str, str]
            Flat {poj: indonesian} vocabulary (first-entry-wins without
            disambiguation).
        """
        results: List[Tuple[str, str]] = []
        for i, tok in enumerate(tokens):
            if self.is_ambiguous(tok):
                indo = self.disambiguate(tok, tokens, i)
            else:
                indo = vocab.get(tok)
            if indo is None:
                indo = f"[?{tok}]"
            results.append((tok, indo))
        return results

    # ── Introspection ─────────────────────────────────────────────────────────

    def ambiguous_tokens(self) -> List[str]:
        """Return sorted list of all POJ tokens registered as ambiguous."""
        return sorted(self._map.keys())

    def candidates_for(self, token: str) -> List[Tuple[str, str]]:
        """Return list of (indonesian, category) for a given token."""
        key = _strip(token)
        if key not in self._map:
            return []
        return [(c.indonesian, c.category) for c in self._map[key]]
