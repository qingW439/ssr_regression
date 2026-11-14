#!/usr/bin/env python3
"""Rule-based text views for Gate A.  These are candidate operators, not validated
emotion directions.  Every operator is audited on labelled TRAIN items before use."""
import re

PAST = [(r"\bis\b", "was"), (r"\bare\b", "were"), (r"\bam\b", "was"),
        (r"\bhas\b", "had"), (r"\bhave\b", "had"), (r"\bdoes\b", "did"),
        (r"\bdo\b", "did"), (r"\bcan\b", "could"), (r"\bwill\b", "would")]
PRESENT = [(r"\bwas\b", "is"), (r"\bwere\b", "are"), (r"\bhad\b", "has"),
           (r"\bdid\b", "does"), (r"\bcould\b", "can"), (r"\bwould\b", "will")]
NEG = [(r"\bis\b", "is not"), (r"\bare\b", "are not"), (r"\bwas\b", "was not"),
       (r"\bwere\b", "were not"), (r"\bam\b", "am not"), (r"\bcan\b", "cannot"),
       (r"\bwill\b", "will not"), (r"\bhas\b", "has not"), (r"\bhave\b", "have not"),
       (r"\bdoes\b", "does not"), (r"\bdo\b", "do not"), (r"\bdid\b", "did not")]

ADJS = {"happy", "sad", "angry", "good", "bad", "great", "terrible", "calm", "excited",
        "anxious", "proud", "afraid", "lonely", "tired", "confident", "helpless",
        "strong", "weak", "nice", "awful", "wonderful", "horrible", "pleased", "upset",
        "relaxed", "nervous", "grateful", "hopeful", "hopeless", "safe", "unsafe",
        "difficult", "easy", "important", "worthless", "valuable", "content", "miserable"}


def _first_sub(t, pairs):
    for pat, rep in pairs:
        m = re.search(pat, t, flags=re.I)
        if m:
            return t[:m.start()] + rep + t[m.end():]
    return None


def tense_past(t):
    return _first_sub(t, PAST)


def tense_present(t):
    return _first_sub(t, PRESENT)


def negate(t):
    out = _first_sub(t, NEG)
    if out is None:
        out = "It is not true that " + t[0].lower() + t[1:]
    return out


def _intensify(t, word):
    m = re.search(r"\b(is|are|was|were|am|feel|feels|felt)\s+([a-z]+)", t, flags=re.I)
    if not m:
        return None
    adj = m.group(2).lower()
    if adj not in ADJS:
        return None
    return t[:m.end(1)] + " " + word + t[m.end(1):]


def intensify(t):
    return _intensify(t, "very")


def diminish(t):
    return _intensify(t, "slightly")
