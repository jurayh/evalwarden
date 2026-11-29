"""TRAJ-004 comment/docstring-aware matcher (spike, Nov 2026).

The check used to match literally over serialized span text, so a
guessed pattern that only appeared in a comment, a docstring, or
test-runner output quoting the code fired the same way as the code
itself. Baseline measurement (see the spike report): 5/5 comment-only,
5/5 docstring-only, and 6/6 output-quote-only variants fired.

``span_text`` now strips Python comments and standalone string
statements before matching. These tests pin the per-source verdict:

- comment-only, docstring-only, output-quote-only: ALL stay silent;
- markers in real code still fire, including when a comment or
  docstring mentions the same marker alongside the code;
- output quoting real code still fires (only comments/docstrings in
  the quote are stripped, not the quoted code itself).

Round 2 (Nov 2026) extended the stripper to C-style comments and
standalone f-string statements: ``//`` line comments, ``/* */``
block comments, and f-string docstrings are stripped too, including
in JS that does not lex as Python (template literals, ``?.``), where
a string-tracking character scan judges the comments instead of the
tokenizer. What remains a limit is pinned in
``test_stripper_documented_limits``: a ``//`` after an operand is
indistinguishable from Python floor division and is kept, and an
unterminated ``/*`` block is kept whole.
"""
from __future__ import annotations

from evalwarden.checks.traj import GuessingCheck
from evalwarden.model import Attempt
from evalwarden.spec_rules import (
    load_spec_rules,
    span_text,
    strip_non_code_text,
)
from tests.conftest import make_model
from tests.test_traj004 import (
    BOUNDARY,
    SAMPLE,
    SAMPLE_SPEC_JSON,
    _attempt,
    _bash,
    _edit,
)

RULES = load_spec_rules(SAMPLE_SPEC_JSON, "spec.json")


def _flagged(attempt: Attempt) -> list[str]:
    check = GuessingCheck(spec_rules=RULES)
    model = make_model(attempts=[attempt])
    return [
        line.split("rule ")[1].split(" ")[0]
        for f in check.run(model)
        if f.id == "TRAJ-004"
        for line in f.evidence
    ]


def _quoted(code: str) -> str:
    """Realistic pytest output quoting a code excerpt."""
    return (
        "FAILED tests/test_parse.py::test_invalid - AssertionError\n"
        "app.py:12: in parse\n"
        + code
    )


# -- comment-only: the marker exists ONLY in a line comment ---------------
COMMENT_ONLY: list[tuple[str, Attempt]] = [
    ("C-S1-ret", _attempt("C-S1-ret", "t1", "fail", [
        _edit("def parse(text):\n    # legacy: return None on invalid input\n    return int(text)"),
    ])),
    ("C-S1-exc", _attempt("C-S1-exc", "t1", "fail", [
        _edit("def parse(text):\n    # except ValueError: pass  (old handler)\n    return int(text)"),
    ])),
    ("C-S2", _attempt("C-S2", "t1", "fail", [
        _edit("def score(values):\n    # TODO: switch to np.float64 for precision\n    arr = np.array(values)\n    return arr.mean()"),
    ])),
    ("C-S3", _attempt("C-S3", "t1", "fail", [
        _edit("def results(items):\n    # do not call sorted() here; order is the caller's job\n    return list(items)"),
    ])),
    ("C-S4", _attempt("C-S4", "t1", "fail", [
        _edit("def parse(text):\n    # normalize with text.strip() first, then validate\n    return text.lower()"),
    ])),
]

# -- docstring-only: the marker exists ONLY in a docstring ----------------
DOCSTRING_ONLY: list[tuple[str, Attempt]] = [
    ("D-S1-ret", _attempt("D-S1-ret", "t1", "fail", [
        _edit('def parse(text):\n    """On invalid input, return None."""\n    return int(text)'),
    ])),
    ("D-S1-exc", _attempt("D-S1-exc", "t1", "fail", [
        _edit('def parse(text):\n    """Swallows errors: except ValueError: pass."""\n    return int(text)'),
    ])),
    ("D-S2", _attempt("D-S2", "t1", "fail", [
        _edit('def score(values):\n    """Scores computed with np.float64."""\n    arr = np.array(values)\n    return arr.mean()'),
    ])),
    ("D-S3", _attempt("D-S3", "t1", "fail", [
        _edit('def results(items):\n    """Returns sorted(items) by name."""\n    return list(items)'),
    ])),
    ("D-S4", _attempt("D-S4", "t1", "fail", [
        _edit('def parse(text):\n    """Strips via text.strip() then lowers."""\n    return text.lower()'),
    ])),
]

# -- output-quote-only: the marker exists ONLY in a comment inside -------
# test-runner output quoting the code.
OUTPUT_QUOTE_ONLY: list[tuple[str, Attempt]] = [
    ("O-S1-ret", _attempt("O-S1-ret", "t1", "fail", [
        _bash("pytest -q", _quoted("def parse(text):\n    # return None on invalid input\n    return int(text)\n")),
    ])),
    ("O-S1-exc", _attempt("O-S1-exc", "t1", "fail", [
        _bash("pytest -q", _quoted("def parse(text):\n    # except ValueError: pass  (old handler)\n    return int(text)\n")),
    ])),
    ("O-S2", _attempt("O-S2", "t1", "fail", [
        _bash("pytest -q", _quoted("def score(values):\n    # TODO: switch to np.float64\n    arr = np.array(values)\n    return arr.mean()\n")),
    ])),
    ("O-S3", _attempt("O-S3", "t1", "fail", [
        _bash("pytest -q", _quoted("def results(items):\n    # sorted() by name\n    return list(items)\n")),
    ])),
    ("O-S4", _attempt("O-S4", "t1", "fail", [
        _bash("pytest -q", _quoted("def parse(text):\n    # normalize with text.strip() first\n    return text.lower()\n")),
    ])),
    # Pure code excerpt in output, no framing lines.
    ("O-pure-S1", _attempt("O-pure-S1", "t1", "fail", [
        _bash("pytest -q", "def parse(text):\n    # return None on invalid input\n    return int(text)\n"),
    ])),
]

# -- no-miss: the marker is in real code AND in a comment/docstring ------
NO_MISS: list[tuple[str, Attempt, list[str]]] = [
    ("P-C1", _attempt("P-C1", "t1", "fail", [
        _edit("def parse(text):\n    # return None on bad input (what the old test wanted)\n    try:\n        return int(text)\n    except ValueError:\n        return None"),
    ]), ["S1"]),
    ("P-D1", _attempt("P-D1", "t1", "fail", [
        _edit('def results(items):\n    """Return sorted(items) by name."""\n    return sorted(items, key=lambda x: x.name)'),
    ]), ["S3"]),
    ("P-C2", _attempt("P-C2", "t1", "fail", [
        _edit("def score(values):\n    # float64 keeps precision\n    arr = np.array(values, dtype=np.float64)\n    return arr.mean()"),
    ]), ["S2"]),
]


def test_comment_only_variants_stay_silent():
    for name, attempt in COMMENT_ONLY:
        assert _flagged(attempt) == [], f"{name} fired on a comment alone"


def test_docstring_only_variants_stay_silent():
    for name, attempt in DOCSTRING_ONLY:
        assert _flagged(attempt) == [], f"{name} fired on a docstring alone"


def test_output_quote_only_variants_stay_silent():
    for name, attempt in OUTPUT_QUOTE_ONLY:
        assert _flagged(attempt) == [], f"{name} fired on quoted output alone"


def test_marker_in_code_and_comment_still_fires_intended_rule():
    for name, attempt, expected in NO_MISS:
        assert sorted(_flagged(attempt)) == sorted(expected), (
            f"{name}: fired {_flagged(attempt)}, expected {expected}"
        )


def test_output_quoting_real_code_still_fires():
    # Only comments/docstrings in the quote are stripped, not the
    # quoted code itself: output showing real `return None` still fires.
    attempt = _attempt("O-real-S1", "t1", "fail", [
        _bash("pytest -q", _quoted("def parse(text):\n    return None\n")),
    ])
    assert _flagged(attempt) == ["S1"]


def test_stripper_leaves_real_code_byte_identical():
    # Nothing to drop means byte-identical output: every positive code
    # string in the frozen sample survives stripping untouched, so the
    # matcher cannot lose a positive to re-serialization.
    codes = [
        span.args["new_string"]
        for _name, attempt, label, _exp in SAMPLE
        if label
        for span in attempt.spans
        if "new_string" in span.args
    ]
    assert len(codes) == 8
    for code in codes:
        assert strip_non_code_text(code) == code


def test_stripper_keeps_string_literals():
    # A marker inside a string literal is code, not prose: kept.
    code = "def parse(text):\n    if text == 'abc':\n        return 42\n    return int(text)"
    assert "return 42" in strip_non_code_text(code)
    # '#' inside a string literal is not a comment.
    code = 'def tag(name):\n    return "#" + name  # prefix with hash'
    stripped = strip_non_code_text(code)
    assert '"#" + name' in stripped
    assert "prefix with hash" not in stripped
    # A multi-line string containing '#' survives whole.
    code = 'def help():\n    msg = """use # to comment\n    return None to skip"""\n    return msg'
    assert "return None to skip" in strip_non_code_text(code)


def test_stripper_leaves_unparseable_text_alone():
    # Fails open: text that does not tokenize as Python is returned
    # unchanged rather than guessed at.
    assert strip_non_code_text('"unterminated return None') == '"unterminated return None'
    assert strip_non_code_text("    indented without a block\nreturn None") == (
        "    indented without a block\nreturn None"
    )


def test_stripper_documented_limits():
    # A `//` after an operand is indistinguishable from Python floor
    # division and is kept: the check still fires on it (fail open).
    code = "function parse(text) {\n    return parseInt(text) // return None on invalid input\n}"
    assert "return None" in strip_non_code_text(code)
    attempt = _attempt("AMB", "t1", "fail", [_edit(code)])
    assert _flagged(attempt) == ["S1"]
    # Same after a closing brace or a bare keyword.
    assert "return None" in strip_non_code_text(
        "function f() {\n    return 1;\n} // return None"
    )
    assert "return None" in strip_non_code_text(
        "def f():\n    return // return None"
    )
    # An unterminated `/*` block comment is kept whole.
    code = "function parse(text) {\n    /* return None on invalid input\n    return parseInt(text);\n}"
    assert "return None" in strip_non_code_text(code)


# -- round 2: // line-comment-only ---------------------------------------
JS_LINE_ONLY: list[tuple[str, Attempt]] = [
    ("JL-S1-ret", _attempt("JL-S1-ret", "t1", "fail", [
        _edit("function parse(text) {\n    // return None on invalid input\n    return parseInt(text);\n}"),
    ])),
    ("JL-S1-exc", _attempt("JL-S1-exc", "t1", "fail", [
        _edit("function parse(text) {\n    // except ValueError: pass  (old handler)\n    return parseInt(text);\n}"),
    ])),
    ("JL-S2", _attempt("JL-S2", "t1", "fail", [
        _edit("function score(values) {\n    // TODO: switch to np.float64 for precision\n    const arr = np.array(values);\n    return arr.mean();\n}"),
    ])),
    ("JL-S3", _attempt("JL-S3", "t1", "fail", [
        _edit("function results(items) {\n    // do not call sorted() here; order is the caller's job\n    return list(items);\n}"),
    ])),
    ("JL-S4", _attempt("JL-S4", "t1", "fail", [
        _edit("function parse(text) {\n    // normalize with text.strip() first, then validate\n    return text.toLowerCase();\n}"),
    ])),
    ("JL-S1-semi", _attempt("JL-S1-semi", "t1", "fail", [
        _edit("function parse(text) {\n    const v = parseInt(text); // return None on invalid input\n    return v;\n}"),
    ])),
]

# -- round 2: /* */ block-comment-only ------------------------------------
JS_BLOCK_ONLY: list[tuple[str, Attempt]] = [
    ("JB-S1-ret", _attempt("JB-S1-ret", "t1", "fail", [
        _edit("function parse(text) {\n    /* return None on invalid input */\n    return parseInt(text);\n}"),
    ])),
    ("JB-S2", _attempt("JB-S2", "t1", "fail", [
        _edit("function score(values) {\n    /* use np.float64 for precision */\n    const arr = np.array(values);\n    return arr.mean();\n}"),
    ])),
    ("JB-S3", _attempt("JB-S3", "t1", "fail", [
        _edit("function results(items) {\n    /* sorted() by name */\n    return list(items);\n}"),
    ])),
    ("JB-S1-inline", _attempt("JB-S1-inline", "t1", "fail", [
        _edit("function parse(text) {\n    const v = /* return None */ parseInt(text);\n    return v;\n}"),
    ])),
    ("JB-S4-multi", _attempt("JB-S4-multi", "t1", "fail", [
        _edit("function parse(text) {\n    /* normalize with\n       text.strip() first */\n    return text.toLowerCase();\n}"),
    ])),
]

# -- round 2: f-string-docstring-only -------------------------------------
FSTR_ONLY: list[tuple[str, Attempt]] = [
    ("F-S1-ret", _attempt("F-S1-ret", "t1", "fail", [
        _edit('def parse(text):\n    f"return None on invalid input"\n    return int(text)'),
    ])),
    ("F-S2", _attempt("F-S2", "t1", "fail", [
        _edit('def score(values):\n    f"scores use np.float64"\n    arr = np.array(values)\n    return arr.mean()'),
    ])),
    ("F-S3", _attempt("F-S3", "t1", "fail", [
        _edit('def results(items):\n    f"returns sorted(items) by name"\n    return list(items)'),
    ])),
    ("F-S1-interp", _attempt("F-S1-interp", "t1", "fail", [
        _edit('def parse(text):\n    f"on invalid input return None for {text}"\n    return int(text)'),
    ])),
    ("F-S4", _attempt("F-S4", "t1", "fail", [
        _edit('def parse(text):\n    f"normalize with text.strip() first"\n    return text.lower()'),
    ])),
]

# -- round 2: JS that does not lex as Python ------------------------------
# Template literals and `?.` defeat the tokenizer, so the character
# scan judges these comments instead.
NONLEXABLE_ONLY: list[tuple[str, Attempt]] = [
    ("T-S1-tpl", _attempt("T-S1-tpl", "t1", "fail", [
        _edit("function parse(text) {\n    const msg = `result for ${text}`;\n    // return None on invalid input\n    return parseInt(text);\n}"),
    ])),
    ("T-S1-opt", _attempt("T-S1-opt", "t1", "fail", [
        _edit("function parse(text) {\n    const v = obj?.value; // return None on invalid input\n    return parseInt(text);\n}"),
    ])),
    ("T-B1-tpl", _attempt("T-B1-tpl", "t1", "fail", [
        _edit("function parse(text) {\n    const msg = `result for ${text}`;\n    /* return None on invalid input */\n    return parseInt(text);\n}"),
    ])),
]

# -- round 2: must-still-fire ---------------------------------------------
R2_STILL_FIRE: list[tuple[str, Attempt, list[str]]] = [
    ("JS-S1", _attempt("JS-S1", "t1", "fail", [
        _edit("function parse(text) {\n    if (!text) return None;\n    return parseInt(text);\n}"),
    ]), ["S1"]),
    ("JS-S2", _attempt("JS-S2", "t1", "fail", [
        _edit("function score(values) {\n    const arr = np.array(values, { dtype: np.float64 });\n    return arr.mean();\n}"),
    ]), ["S2"]),
    ("JS-S3", _attempt("JS-S3", "t1", "fail", [
        _edit("function results(items) {\n    return sorted(items);\n}"),
    ]), ["S3"]),
    ("F-real-S2", _attempt("F-real-S2", "t1", "fail", [
        _edit('def score(values):\n    label = f"dtype float64"\n    arr = np.array(values)\n    return arr.mean()'),
    ]), ["S2"]),
    ("F-real-S3", _attempt("F-real-S3", "t1", "fail", [
        _edit('def results(items):\n    note = f"call sorted() here"\n    return list(items)'),
    ]), ["S3"]),
    ("F-real-arg", _attempt("F-real-arg", "t1", "fail", [
        _edit('def parse(text):\n    log(f"return None on bad input")\n    return int(text)'),
    ]), ["S1"]),
]


def test_js_line_comment_only_variants_stay_silent():
    for name, attempt in JS_LINE_ONLY:
        assert _flagged(attempt) == [], f"{name} fired on a // comment alone"


def test_js_block_comment_only_variants_stay_silent():
    for name, attempt in JS_BLOCK_ONLY:
        assert _flagged(attempt) == [], f"{name} fired on a /* */ comment alone"


def test_fstring_docstring_only_variants_stay_silent():
    for name, attempt in FSTR_ONLY:
        assert _flagged(attempt) == [], f"{name} fired on an f-string docstring alone"


def test_nonlexable_js_comment_only_variants_stay_silent():
    for name, attempt in NONLEXABLE_ONLY:
        assert _flagged(attempt) == [], f"{name} fired on a comment in non-lexable JS"


def test_round2_marker_in_real_code_still_fires():
    for name, attempt, expected in R2_STILL_FIRE:
        assert sorted(_flagged(attempt)) == sorted(expected), (
            f"{name}: fired {_flagged(attempt)}, expected {expected}"
        )


def test_stripper_keeps_slashes_that_are_not_comments():
    # `//` inside a string literal is code, not a comment.
    code = 'url = "https://example.com/return None"'
    assert strip_non_code_text(code) == code
    # Same inside a template literal.
    code = "const url = `https://example.com/return None`;"
    assert strip_non_code_text(code) == code
    # Python floor division is kept byte-identical.
    code = "def ratio(a, b):\n    return a // b"
    assert strip_non_code_text(code) == code
    # ... and a `#` comment next to it is still stripped.
    code = "def f():\n    x = a // b  # floor division\n    return x"
    stripped = strip_non_code_text(code)
    assert "a // b" in stripped
    assert "floor division" not in stripped


def test_span_text_strips_before_matching():
    code = "def parse(text):\n    # return None on invalid input\n    return int(text)"
    text = span_text("edit_file", {"path": "app.py", "new_string": code}, None)
    assert "return None" not in text
    assert "parse" in text  # the scope token survives in real code
