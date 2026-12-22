"""Text helpers of the sample-quality audit (worker q9): the canonical form shown to graders and measured, the
conversion to the published models' own form, the prompt-cutting rule, and the word measures."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from q9_common import canon, demojibake, published_form, words  # noqa: E402
from q9a_prompts import sentence_ends  # noqa: E402


def test_published_form_and_back():
    txt = "She said, \u201cLet\u2019s go \u2013 now\u2026\u201d\nThen \u2018Max\u2019 ran \u2014 fast. Caf\u00e9, ni\u00f1o."
    pub = published_form(txt)
    assert "\n\n" in pub and "\n\n\n" not in pub
    # every non-ASCII character became cp1252 mojibake; the right double quote lost its undefined third byte
    assert "\u00e2\u20ac\u0153Let\u00e2\u20ac\u2122s" in pub and pub.count("\u201d") == 1      # the one U+201D is the mojibake of the em dash
    assert "\u2026\u00e2\u20ac\n" not in pub and "\u00e2\u20ac\u00a6\u00e2\u20ac\n\n" in pub        # ellipsis, then the truncated right quote
    assert canon(pub) == txt and demojibake(pub.replace("\n\n", "\n")) == txt
    assert published_form("plain ASCII.\nSecond paragraph.") == "plain ASCII.\n\nSecond paragraph."


def test_canon_layout():
    assert canon(" One.  \n\n\n  Two.\n Three. \n\n") == " One.\nTwo.\nThree."
    assert canon(" no newline here  ") == " no newline here"
    assert canon("\n\nStarts with a break.") == "\nStarts with a break."
    assert canon("") == "" and canon(" \n ") == ""
    s = "Unchanged \u201cquotes\u201d and caf\u00e9."                 # canonical text is a fixed point
    assert canon(s) == s and canon(canon(published_form(s))) == s


def test_demojibake_leaves_other_text_alone():
    for s in ("", "abc", "a \u00e2 b", "\u20ac 5", "na\u00efve"):
        assert demojibake(s) == s


def test_sentence_ends_rule():
    ends = lambda s: [s[:c] for c in sentence_ends(s)]
    assert ends("Tom ran. Mia sat.") == ["Tom ran.", "Tom ran. Mia sat."]
    assert ends('He said, "Go." Then he left.') == ['He said, "Go."', 'He said, "Go." Then he left.']
    assert ends("Mr. Smith was here. Dr. Lee too.") == ["Mr. Smith was here.", "Mr. Smith was here. Dr. Lee too."]
    assert ends("Wait... what? Yes.") == ["Wait...", "Wait... what? Yes."]
    assert ends("It cost 3.5 dollars. Ok.") == ["It cost 3.5 dollars.", "It cost 3.5 dollars. Ok."]
    assert ends("No full stop here!") == []


def test_words():
    assert words("Lily's cat didn\u2019t run - it SAT, twice (2 times).") == ["lily's", "cat", "didn't", "run", "it", "sat", "twice", "2", "times"]
