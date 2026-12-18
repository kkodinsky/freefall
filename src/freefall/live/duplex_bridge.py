"""Duplex execution bridge: classify spoken utterances and model action claims.

`gemini-live-duplex-1` often responds conversationally ("Opening Calculator...")
without emitting a `function_call`. This pure module decides whether a final
user utterance (or a model action claim) should be routed through Freefall's
instant-command engine or the planner (`Session.start`), while keeping pure
greetings, backchannels, and Q&A voice-only.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Literal

from .. import instant
from ..audio.utterance import clean_transcript, is_stop

DuplexRoute = Literal["instant", "plan"]

_CLAUSE_SPLIT = re.compile(r"[.!?;,\n]+")
_NON_WORD_SPACE = re.compile(r"[^\w\s'-]+")
_WHITESPACE = re.compile(r"\s+")

_CONVERSATIONAL_EXACT = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "hey there",
        "hi there",
        "hello there",
        "thanks",
        "thank you",
        "thanks a lot",
        "thank you very much",
        "no thanks",
        "yes please",
        "please",
        "ok",
        "okay",
        "ok thanks",
        "okay thanks",
        "yeah",
        "yep",
        "yup",
        "yes",
        "no",
        "nope",
        "nah",
        "sure",
        "cool",
        "nice",
        "great",
        "awesome",
        "got it",
        "alright",
        "all right",
        "sounds good",
        "makes sense",
        "mm",
        "mm-hm",
        "mm hm",
        "mmhm",
        "mhm",
        "uh huh",
        "uh-huh",
        "hmm",
        "hm",
        "huh",
        "wow",
        "whoa",
        "wait",
        "wait a second",
        "wait a sec",
        "hold on",
        "hold on a second",
        "one sec",
        "one second",
        "one moment",
        "just a second",
        "just a sec",
        "hang on",
        "can you hear me",
        "hello can you hear me",
        "hi can you hear me",
        "hey can you hear me",
        "are you there",
        "you there",
        "testing",
        "test",
        "testing testing",
        "how are you",
        "hows it going",
        "how's it going",
        "what's up",
        "whats up",
        "good morning",
        "good afternoon",
        "good evening",
        "bye",
        "goodbye",
        "see you",
        "wait a minute",
        "wait a moment",
        "hold on a minute",
        "no stop",
        "never mind",
        "nevermind",
        "forget it",
        "actually no",
        "actually never mind",
        "actually nevermind",
        "actually thanks",
        "actually thank you",
        "actually forget it",
        "that doesn't make sense",
        "that does not make sense",
        "hold on let me check",
        "let me check",
        "hang on let me check",
    }
)

_SENTENCE_SPLIT = re.compile(r"[.!?\n]+")

_GREETING_LEAD = re.compile(
    r"^(?:(?:hi|hello|hey(?:\s+there)?|ok|okay|yeah|well|so|um|uh|freefall|hey\s+freefall)\b[\s,]*)+",
    re.I,
)

_NEGATED_IMPERATIVE_LEAD = re.compile(
    r"^(?:please\s+)?(?:don'?t|do\s+not|never|stop)\s+",
    re.I,
)

_SELF_TALK = re.compile(
    r"^(?:(?:hold\s+on|hang\s+on|wait(?:\s+a\s+(?:sec|second|minute|moment))?)[\s,]+)*"
    r"(?:let\s+me\s+(?:check|see|think|know)|"
    r"i(?:'ve\s+got|\s+have)\s+to\s+go\s+to\s+(?:a\s+|an\s+|the\s+|my\s+)?"
    r"(?:meeting|work|bed|sleep|lunch|dinner|bathroom|restroom|store|gym|doctor|airport|class))\b",
    re.I,
)

_QA_OPENERS = re.compile(
    r"^(?:what(?:'s|'re|\s+(?:is|are|was|were|does|do|did|happens?))?|"
    r"who(?:'s|\s+(?:is|are|was|were))?|"
    r"when(?:'s|\s+(?:is|are|was|were|did|does|do))?|"
    r"where(?:'s|\s+(?:is|are|was|were|did|does|do))?|"
    r"why(?:'s|\s+(?:is|are|was|were|did|does|do))?|"
    r"how\s+(?:much|many|old|far|long|do|does|did|can|could|should|would|to|is|are)|"
    r"is\s+(?:there|this|that|it)|"
    r"are\s+(?:there|these|those|they)|"
    r"did\s+(?:it|that|this|you|they)|"
    r"should\s+(?:i|we)|"
    r"do\s+you\s+know|can\s+you\s+tell\s+me|can\s+you\s+explain|"
    r"explain|define|tell\s+me\s+about)\b",
    re.I,
)

_CLAUSE_IMPERATIVE_LEAD = re.compile(
    r"^(?:please\s+)?(?:click|double[\s-]click|right[\s-]click|press|type|scroll|open|launch|"
    r"close|quit|switch\s+to|go\s+to|navigate\s+to|drag|move|draw|circle|"
    r"highlight|point\s+to|point\s+at|show\s+me|search|look\s+up|google|find|"
    r"copy|save|hide|read|turn\s+on|turn\s+off|toggle)\b",
    re.I,
)

_ACTION_PATTERNS = re.compile(
    r"\b(?:open|launch|close|quit|switch\s+to|switch\s+tabs?|go\s+to|navigate\s+to|visit|"
    r"click|double[\s-]click|right[\s-]click|tap|press|hit|type|write|enter|"
    r"fill|paste|copy|cut|select|scroll|swipe|drag|drop|move|resize|minimize|"
    r"maximize|zoom|refresh|reload|go\s+back|go\s+forward|undo|redo|search|"
    r"look\s+up|google|find|play|pause|mute|unmute|turn\s+on|turn\s+off|toggle|"
    r"enable|disable|(?<!let me )check|uncheck|set|change|rename|create|"
    r"make\s+(?:a|an|the|this|that|it|me|new)\b|new\s+tab|"
    r"new\s+window|add|delete|remove|clear|save|send|reply|compose|draft|"
    r"download|upload|install|run|start|restart|focus|bring\s+up|pull\s+up|hide|read|"
    r"show\s+(?:me|the|my|all|hidden|\w+\s+(?:window|tab|app|bar|menu|settings|desktop|folder))|"
    r"point\s+to|point\s+at|highlight|circle|arrow|draw|annotate|"
    r"mark|take\s+a\s+screenshot|put|insert|submit|sign\s+in|sign\s+out|log\s+in|log\s+out|"
    r"cancel\s+(?:the|that|this|my)\b|calculate|compute|sort|filter|organize|clean\s+up|"
    r"fix|edit|update|replace|next\s+tab|previous\s+tab|prev\s+tab|spotlight)\b",
    re.I,
)

_MODEL_CLAIM = re.compile(
    r"\b(?:"
    r"opening|launching|pulling\s+up|bringing\s+up|clicking|typing|scrolling|"
    r"switching\s+to|navigating\s+to|searching\s+for|closing|turning\s+on|"
    r"turning\s+off|enabling|disabling|moving|selecting|pressing|dragging|"
    r"checking\s+applications|opening\s+spotlight|spotlighting|hitting|tapping|"
    r"minimizing|maximizing|reloading|refreshing|saving|copying|pasting|"
    r"deleting|creating|drawing|highlighting|circling|"
    r"(?:i'?ll|i\s+will|i'?m\s+going\s+to|let\s+me|i(?:'ve|\s+have)\s+(?:just\s+)?)\s*"
    r"(?:open(?:ed)?|launch(?:ed)?|pull(?:ed)?\s+up|bring\s+up|brought\s+up|"
    r"click(?:ed)?|type(?:d)?|scroll(?:ed)?|switch(?:ed)?\s+to|navigate(?:d)?\s+to|"
    r"close(?:d)?|quit|turn(?:ed)?\s+(?:on|off)|enable(?:d)?|disable(?:d)?|"
    r"press(?:ed)?|hit|tap(?:ped)?|search(?:ed)?\s+for|google(?:d)?|draw|drawn|"
    r"highlight(?:ed)?|circle(?:d)?|save(?:d)?|copy|copied|paste(?:d)?|delete(?:d)?|"
    r"select(?:ed)?|drag(?:ged)?|move(?:d)?)"
    r")\b",
    re.I,
)

_NEGATED_OR_ADVICE_PREFIX = re.compile(
    r"\b(?:not|never|don'?t|can'?t|cannot|won'?t|wouldn'?t|shouldn'?t|couldn'?t|"
    r"unable\s+to|no\s+way\s+to|try|avoid|instead\s+of|without|stop(?:ped)?)\s+$",
    re.I,
)


def _norm_clause(text: str) -> str:
    s = (text or "").replace("’", "'").lower()
    s = _NON_WORD_SPACE.sub(" ", s)
    return _WHITESPACE.sub(" ", s).strip(" '-")


def is_conversational_only(text: str) -> bool:
    """True when `text` is empty, a stop word, or purely conversational filler."""
    cleaned = clean_transcript(text)
    if not cleaned or is_stop(cleaned):
        return True
    whole = _norm_clause(cleaned)
    if not whole or whole in _CONVERSATIONAL_EXACT or is_stop(whole):
        return True
    clauses = [_norm_clause(part) for part in _CLAUSE_SPLIT.split(cleaned)]
    clauses = [c for c in clauses if c]
    return bool(clauses) and all(c in _CONVERSATIONAL_EXACT or is_stop(c) for c in clauses)


def _sentence_is_actionable(sent: str) -> bool:
    if not sent or is_stop(sent) or is_conversational_only(sent):
        return False
    norm = _norm_clause(sent)
    if not norm:
        return False
    trimmed = _GREETING_LEAD.sub("", norm).strip() or norm
    if _NEGATED_IMPERATIVE_LEAD.match(trimmed):
        return False
    if _SELF_TALK.match(trimmed):
        return False
    if _QA_OPENERS.search(trimmed):
        subclauses = [part.strip() for part in re.split(r"[,;]+", sent)[1:] if part.strip()]
        for sub in subclauses:
            sub_norm = _norm_clause(sub)
            sub_trim = _GREETING_LEAD.sub("", sub_norm).strip() or sub_norm
            if _CLAUSE_IMPERATIVE_LEAD.match(sub_trim):
                return True
        return False
    return bool(_ACTION_PATTERNS.search(sent))


def classify_utterance(
    text: str,
    *,
    app: str | None = None,
    platform: str | None = None,
    last_scroll=None,
    now: float = 0.0,
) -> DuplexRoute | None:
    """Route a final user transcript to 'instant', 'plan', or None (voice-only)."""
    cleaned = clean_transcript(text)
    if not cleaned or is_stop(cleaned):
        return None
    if is_conversational_only(cleaned):
        return None
    if instant.match(cleaned, last_scroll=last_scroll, now=now, platform=platform, app=app) is not None:
        return "instant"
    sentences = [part.strip() for part in _SENTENCE_SPLIT.split(cleaned) if part.strip()]
    for sent in sentences:
        if _sentence_is_actionable(sent):
            return "plan"
    return None


def model_claimed_action(agent_text: str) -> bool:
    """True when the duplex model narrated performing a desktop action."""
    if not agent_text:
        return False
    for m in _MODEL_CLAIM.finditer(agent_text):
        prefix = agent_text[max(0, m.start() - 32) : m.start()]
        if not _NEGATED_OR_ADVICE_PREFIX.search(prefix):
            return True
    return False


def is_echo_of_agent(user_text: str, recent_agent_text: str) -> bool:
    """True when `user_text` matches recent agent speech (speaker-to-mic bleed)."""
    cleaned = clean_transcript(user_text)
    if not cleaned or is_stop(cleaned):
        return False
    u_norm = _norm_clause(cleaned)
    a_norm = _norm_clause(recent_agent_text)
    if not u_norm or not a_norm:
        return False
    u_words = u_norm.split()
    a_words = a_norm.split()
    if len(u_words) >= 2 and u_norm in a_norm:
        return True
    if len(u_words) >= 3:
        matched = sum(b.size for b in SequenceMatcher(None, u_words, a_words).get_matching_blocks())
        if matched / len(u_words) >= 0.65:
            return True
    return False
