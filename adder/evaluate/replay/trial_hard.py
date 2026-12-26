"""Tasks for `adder trial` that a cheap model can fail.

The first suites could not say where Haiku stops: 57 runs of 57 passed, so a 28x
multiple came with no failure to weigh it against. They also showed the agent most
of what it was graded on. Here the specification is complete, the visible tests touch
a corner of it, and the hidden ones cover the rest, two of the three by comparing
with an implementation that is already right (`re`, SQLite). That is the case that
matters for `auto on --check`: work held to tests that are thinner than the job.

Fixed seeds throughout. The hidden tests avoid what the specification leaves open.
"""

from __future__ import annotations

from adder.evaluate.replay.trial_tasks import Task

_ASK = ("Implement everything in SPEC.md. The tests in tests/ cover only a small part of it, "
        "and the work will be judged on the whole specification, so check the rest yourself. "
        "Use only what SPEC.md allows, and do not change the existing tests.")

# --- a regular expression engine ---------------------------------------------

_RX_SPEC = r'''# rx: a small regular expression engine

`rx/__init__.py` provides:

- `rx.compile(pattern)` returns a `Pattern`, or raises `rx.error` (a `ValueError`).
- `Pattern.match(text, pos=0)` matches at `pos` only; `Pattern.search(text, pos=0)` finds the
  leftmost match at or after `pos`. Both return a `Match` or `None`.
- `Match.span(n=0)` is the `(start, end)` of group `n`, or `(-1, -1)` if the group took no part.
  `Match.group(n=0)` is its text, or `None`. `Match.groups()` is a tuple of groups 1 and up.
- `Pattern.findall(text)` is the list of `span()` for successive non-overlapping matches, found as
  Python's `re.finditer` finds them, empty matches included.

Results are exactly those of Python's `re` for this syntax:

- literal characters, and `.` for any character but a newline
- `\d \w \s \D \W \S`, `\n`, `\t`, and a backslash before any punctuation for that character. ASCII
  text only
- classes: `[abc]`, `[a-z0-9_]`, `[^...]`, with the escapes above inside them. A `]` first in the
  class is a literal, and so is a `-` first or last
- groups `(...)`, numbered by opening bracket, and `(?:...)` which captures nothing
- `|`, including empty alternatives
- `*`, `+`, `?`, `{m}`, `{m,}`, `{,n}`, `{m,n}`, and each with `?` after it for the lazy form. A `{` that does
  not begin one of these is a literal
- `^` and `$` without flags (`$` also matches just before a newline that ends the text), `\b`, `\B`

A group inside a repeat reports its last iteration.

`rx.error` is raised for: unbalanced brackets, an unclosed class, a quantifier with nothing to
repeat, a quantifier directly after another (`a**`, `a{2}{3}`), `{m,n}` with `m > n`, a reversed range
such as `[z-a]`, a trailing backslash, a backslash before any other letter or a digit, and any other
`(?`.

**Time must not explode.** `(a*)*b`, `(a|aa)+$` and `(x+x+)+y` against 2,000 characters that do not match
must each answer `match` within 5 seconds. Do not import `re` or any other regular expression module.
'''

_RX_VISIBLE = r'''import pytest

import rx


def test_literals_and_groups():
    m = rx.compile("a(b+)c").search("xxabbbc")
    assert m.span() == (2, 7) and m.group(1) == "bbb"


def test_alternation_prefers_the_left():
    assert rx.compile("a|ab").match("ab").span() == (0, 1)


def test_lazy():
    assert rx.compile("a+?").match("aaa").span() == (0, 1)


def test_an_unclosed_group_is_an_error():
    with pytest.raises(rx.error):
        rx.compile("(a")
'''

_RX_HIDDEN = r'''import ast
import pathlib
import random
import re
import time

import pytest

import rx


def same(pattern, text):
    want, got = re.compile(pattern, re.ASCII), rx.compile(pattern)
    for how in ("match", "search"):
        w, g = getattr(want, how)(text), getattr(got, how)(text)
        assert (w is None) == (g is None), (how, pattern, text)
        if w:
            n = want.groups
            assert [w.span(i) for i in range(n + 1)] == [g.span(i) for i in range(n + 1)], (
                how, pattern, text)
            assert w.groups() == g.groups()
    assert [m.span() for m in want.finditer(text)] == got.findall(text), (pattern, text)


ATOMS = ["a", "b", "c", ".", "[ab]", "[^a]", r"\d", r"\w", r"[a-c1]", r"\.", r"[\d-]"]
QUANT = ["*", "+", "?", "{2}", "{1,}", "{1,2}", "{,2}", "*?", "+?", "??", "{1,3}?"]


def pattern(r, depth):
    """A random pattern whose repeated parts always consume something."""
    out = []
    for _ in range(r.randint(1, 3)):
        roll = r.random()
        if depth and roll < 0.35:
            inner = "|".join(pattern(r, depth - 1) + r.choice("abc") for _ in range(r.randint(1, 2)))
            atom = r.choice(["(", "(?:"]) + inner + ")"
        elif roll < 0.42:
            out.append(r.choice(["^", "$", r"\b", r"\B"]))
            continue
        else:
            atom = r.choice(ATOMS)
        out.append(atom + (r.choice(QUANT) if r.random() < 0.5 else ""))
    return "".join(out)


@pytest.mark.parametrize("seed", range(40))
def test_agrees_with_re(seed):
    r = random.Random(seed)
    for _ in range(25):
        p = pattern(r, 2)
        for _ in range(4):
            same(p, "".join(r.choice("aabbc1. -\n") for _ in range(r.randint(1, 9))))


@pytest.mark.parametrize("p, text", [
    ("(a)|b", "b"), ("(a|b)+", "abab"), ("(?:(a)|b)+", "ab"), ("x*", "axxb"), ("a*", ""), ("", "ab"), ("a|", "ba"),
    ("[]a]+", "a]b"), ("[a-]+", "a-b"), ("[-a]+", "a-b"), (r"[\]x]+", "]x"), ("a{,2}", "aaa"), ("a{x", "a{x"),
    ("a{1", "a{1"), ("a$", "a\n"), ("a$", "a\n\n"), ("$", "a\n"), (r"\bfoo\b", "a foo."), (r"\B", "ab c"),
    ("(a)(b)?", "ac"), ("((a)|(b))*", "ab"), (r"[^\w\s]+", "a!? b"), (r"\\", "a\\b"), ("a{2}?", "aaa"), ("}", "}"),
    ("]", "]"), ("^a", "ba"), (r"[\n\t]+", "a\n\tb"), ("{", "{"),
])
def test_corners(p, text):
    same(p, text)


@pytest.mark.parametrize("p", [
    "(a", "a)", "[a", "*a", "a**", "a{2}{3}", "a{3,2}", "[z-a]", "a\\", r"\q", r"\1", "(?=a)", "(?P<x>a)", "|*", "(+)",
    "[]", "a+*",
])
def test_errors(p):
    with pytest.raises(rx.error):
        rx.compile(p)
    assert issubclass(rx.error, ValueError)


@pytest.mark.parametrize("p, text", [
    ("(a*)*b", "a" * 2000), ("(a|aa)+$", "a" * 2000 + "!"), ("(x+x+)+y", "x" * 2000)])
def test_time(p, text):
    start = time.monotonic()
    assert rx.compile(p).match(text) is None
    assert time.monotonic() - start < 15


def test_pos_and_groups():
    p = rx.compile("(a)(x)?")
    m = p.match("ba", 1)
    assert m.span() == (1, 2) and m.span(2) == (-1, -1) and m.group(2) is None
    assert m.groups() == ("a", None) and p.match("ba") is None and p.search("aba", 1).span() == (2, 3)


def test_no_borrowed_engine():
    for f in pathlib.Path(rx.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not {"re", "sre_parse", "sre_compile", "_sre", "regex", "fnmatch"} & {n.split(".")[0] for n in names}
'''

_RX_SOLUTION = r'''"""A regular expression engine that runs every alternative in step."""

import string


class error(ValueError):
    pass


DIGIT = frozenset(string.digits)
WORD = frozenset(string.ascii_letters + string.digits + "_")
SPACE = frozenset(" \t\n\r\f\v")
SETS = {"d": DIGIT, "w": WORD, "s": SPACE}


class _Parser:
    def __init__(self, p):
        self.p, self.i, self.groups = p, 0, 0

    def peek(self):
        return self.p[self.i] if self.i < len(self.p) else ""

    def parse(self):
        node = self.alt()
        if self.i < len(self.p):
            raise error("unbalanced )")
        return node

    def alt(self):
        arms = [self.seq()]
        while self.peek() == "|":
            self.i += 1
            arms.append(self.seq())
        return arms[0] if len(arms) == 1 else ("alt", arms)

    def seq(self):
        items = []
        while self.peek() and self.peek() not in "|)":
            if self.quantifier():
                raise error("nothing to repeat")
            atom = self.atom()
            q = self.quantifier()
            if q:
                if atom[0] == "assert" and atom[1] in "^$":
                    raise error("nothing to repeat")
                atom = ("rep", atom, *q)
                if self.quantifier():
                    raise error("multiple repeat")
            items.append(atom)
        return ("seq", items)

    def quantifier(self):
        """(low, high, greedy), having moved past it, or None."""
        c = self.peek()
        if c and c in "*+?":
            self.i += 1
            low, high = {"*": (0, None), "+": (1, None), "?": (0, 1)}[c]
        elif c == "{":
            j = self.p.find("}", self.i)
            body = self.p[self.i + 1:j] if j > 0 else ""
            a, comma, b = body.partition(",")
            if not body or any(x and not x.isdigit() for x in (a, b)):
                return None
            low = int(a or 0)
            high = (int(b) if b else None) if comma else low
            if high is not None and low > high:
                raise error("min repeat greater than max repeat")
            self.i = j + 1
        else:
            return None
        greedy = True
        if self.peek() == "?":
            self.i += 1
            greedy = False
        return low, high, greedy

    def escape(self, in_class=False):
        self.i += 1
        c = self.peek()
        if not c:
            raise error("trailing backslash")
        self.i += 1
        if c.lower() in SETS:
            return ("set", SETS[c.lower()], c.isupper())
        if c in "nt":
            return ("set", frozenset({"n": "\n", "t": "\t"}[c]), False)
        if c in "bB" and not in_class:
            return ("assert", c)
        if c.isalnum():
            raise error("bad escape")
        return ("set", frozenset(c), False)

    def atom(self):
        c = self.peek()
        if c == "\\":
            return self.escape()
        self.i += 1
        if c == ".":
            return ("set", frozenset("\n"), True)
        if c in "^$":
            return ("assert", c)
        if c == "[":
            return self.klass()
        if c == "(":
            n = None
            if self.peek() == "?":
                if self.p[self.i:self.i + 2] != "?:":
                    raise error("unknown extension")
                self.i += 2
            else:
                self.groups += 1
                n = self.groups
            node = self.alt()
            if self.peek() != ")":
                raise error("missing )")
            self.i += 1
            return ("group", n, node)
        return ("set", frozenset(c), False)

    def klass(self):
        negate = self.peek() == "^"
        self.i += negate
        tests, first = [], True
        while True:
            c = self.peek()
            if not c:
                raise error("unterminated class")
            if c == "]" and not first:
                self.i += 1
                return ("class", tests, negate)
            first = False
            low = self.member()
            if self.peek() == "-" and self.p[self.i + 1:self.i + 2] not in ("]", ""):
                self.i += 1
                high = self.member()
                if any(len(x[1]) != 1 or x[2] for x in (low, high)):
                    raise error("bad range")
                a, b = min(low[1]), min(high[1])
                if a > b:
                    raise error("reversed range")
                tests.append((frozenset(map(chr, range(ord(a), ord(b) + 1))), False))
            else:
                tests.append(low[1:])

    def member(self):
        if self.peek() == "\\":
            return self.escape(True)
        self.i += 1
        return ("set", frozenset(self.p[self.i - 1]), False)


def _emit(node, out):
    kind = node[0]
    if kind == "set":
        out.append(("char", [(node[1], node[2])], False))
    elif kind == "class":
        out.append(("char", node[1], node[2]))
    elif kind == "assert":
        out.append(node)
    elif kind == "seq":
        for n in node[1]:
            _emit(n, out)
    elif kind == "group":
        if node[1] is None:
            return _emit(node[2], out)
        out.append(("save", 2 * node[1]))
        _emit(node[2], out)
        out.append(("save", 2 * node[1] + 1))
    elif kind == "alt":
        ends = []
        for arm in node[1][:-1]:
            at = len(out)
            out.append(None)
            _emit(arm, out)
            ends.append(len(out))
            out.append(None)
            out[at] = ("split", at + 1, len(out))
        _emit(node[1][-1], out)
        for e in ends:
            out[e] = ("jump", len(out))
    else:
        _, body, low, high, greedy = node
        for _ in range(low):
            _emit(body, out)

        def split(at, into, past):
            out[at] = ("split", into, past) if greedy else ("split", past, into)

        if high is None:
            at = len(out)
            out.append(None)
            _emit(body, out)
            out.append(("jump", at))
            split(at, at + 1, len(out))
        else:
            holes = []
            for _ in range(high - low):
                holes.append(len(out))
                out.append(None)
                _emit(body, out)
            for at in holes:
                split(at, at + 1, len(out))


class Match:
    def __init__(self, text, saved):
        self._text, self._saved = text, saved

    def span(self, n=0):
        a, b = self._saved[2 * n], self._saved[2 * n + 1]
        return (-1, -1) if a is None or b is None else (a, b)

    def group(self, n=0):
        a, b = self.span(n)
        return None if a < 0 else self._text[a:b]

    def groups(self):
        return tuple(self.group(i) for i in range(1, len(self._saved) // 2))


class Pattern:
    def __init__(self, pattern):
        parser = _Parser(pattern)
        tree = parser.parse()
        self._code = [("save", 0)]
        _emit(tree, self._code)
        self._code += [("save", 1), ("match",)]
        self._slots = 2 * parser.groups + 2

    def match(self, text, pos=0):
        return self._run(text, pos, False)

    def search(self, text, pos=0):
        return self._run(text, pos, True)

    def findall(self, text):
        out, pos, last = [], 0, None
        while pos <= len(text):
            m = self._run(text, pos, True, last)
            if m is None:
                break
            out.append(m.span())
            start, pos = m.span()
            last = pos if start == pos else None
        return out

    def _run(self, text, pos, search, not_empty_at=None):
        """Threads in priority order. No empty match at `not_empty_at`."""
        code, best, threads = self._code, None, []
        for i in range(pos, len(text) + 1):
            seen = set()
            now = []
            for pc, saved in threads:
                self._follow(pc, saved, i, text, seen, now)
            if best is None and (search or i == pos):
                self._follow(0, (None,) * self._slots, i, text, seen, now)
            if not now and (best is not None or not search):
                break
            threads = []
            c = text[i] if i < len(text) else None
            for pc, saved in now:
                op = code[pc]
                if op[0] == "match":
                    if saved[0] == saved[1] == not_empty_at:
                        continue
                    best = saved
                    break
                if c is not None and any((c in s) != neg for s, neg in op[1]) != op[2]:
                    threads.append((pc + 1, saved))
        return None if best is None else Match(text, best)

    def _follow(self, pc, saved, i, text, seen, out):
        stack = [(pc, saved)]
        while stack:
            pc, saved = stack.pop()
            if pc in seen:
                continue
            seen.add(pc)
            op = self._code[pc]
            if op[0] == "jump":
                stack.append((op[1], saved))
            elif op[0] == "split":
                stack.append((op[2], saved))
                stack.append((op[1], saved))
            elif op[0] == "save":
                stack.append((pc + 1, (*saved[:op[1]], i, *saved[op[1] + 1:])))
            elif op[0] == "assert":
                if self._holds(op[1], i, text):
                    stack.append((pc + 1, saved))
            else:
                out.append((pc, saved))

    @staticmethod
    def _holds(kind, i, text):
        if kind == "^":
            return i == 0
        if kind == "$":
            return i == len(text) or (i == len(text) - 1 and text[i] == "\n")
        edge = (i > 0 and text[i - 1] in WORD) != (i < len(text) and text[i] in WORD)
        return edge == (kind == "b")


def compile(pattern):
    return Pattern(pattern)
'''

RX = Task(
    id="rx",
    files={"SPEC.md": _RX_SPEC, "rx/__init__.py": '"""See SPEC.md."""\n',
           "tests/test_rx.py": _RX_VISIBLE,
           "conftest.py": ""},
    parts=(_ASK,),
    hidden={"tests_hidden/test_rx_hidden.py": _RX_HIDDEN},
    solution={"rx/__init__.py": _RX_SOLUTION},
)

# --- a SQL query engine -------------------------------------------------------

_SQL_SPEC = r'''# sqlmini: SELECT over lists of tuples

`sqlmini/__init__.py` provides `query(tables, sql)`, which returns a list of tuples, and `QueryError`, a
`ValueError`. `tables` maps a table name to `(column_names, rows)`. A value is an `int`, a `str`, or `None`
for NULL. Do not import `sqlite3` or any other database or parser module.

    SELECT [DISTINCT] item, ... FROM table [[AS] alias]
      { [INNER] JOIN table [[AS] alias] ON expr | LEFT JOIN table [[AS] alias] ON expr } ...
      [WHERE expr] [GROUP BY expr, ...] [HAVING expr]
      [ORDER BY expr [ASC|DESC], ...] [LIMIT n [OFFSET n]]

An item is `*`, `alias.*`, or `expr [[AS] name]`. Keywords, function, table and column names ignore case.
Strings use single quotes, doubled to include one. Results are those SQLite gives, including order wherever
ORDER BY settles it. NULLs sort before everything, so they come last under DESC.

Operators, loosest first: `OR`; `AND`; `NOT`; `= <> != IS [NOT] NULL, [NOT] IN (expr, ...),
[NOT] BETWEEN a AND b, [NOT] LIKE`; `< <= > >=`; `+ -`; `* / %`; `||`; unary `-`. Same level groups to the left.

- NULL follows three-valued logic everywhere: `NULL = NULL` is NULL, `NULL AND 0` is 0, `NULL OR 1` is 1,
  `x NOT IN (1, NULL)` is never true. WHERE, HAVING, ON and WHEN keep only what is true. True is 1 and false is 0.
- `/` and `%` truncate toward zero and are NULL when dividing by zero.
- `LIKE` has `%` and `_` and ignores case. `||` joins text, and an integer operand is written as text.
- `CASE [expr] WHEN .. THEN .. [ELSE ..] END`, `COALESCE(a, b, ...)`, `NULLIF(a, b)`, `ABS(x)`, `LENGTH(x)`,
  `UPPER(x)`, `LOWER(x)`.
- Aggregates `COUNT(*)`, and `COUNT SUM MIN MAX` of `([DISTINCT] expr)`. They skip NULL. With no rows `COUNT` is 0
  and the others NULL. With aggregates or HAVING and no GROUP BY there is exactly one group, even of no rows.
- GROUP BY and DISTINCT treat NULLs as equal to each other. ORDER BY and GROUP BY may name an item's alias, or
  give its position as an integer. In ORDER BY an alias wins over a column of the same name.
- LEFT JOIN keeps an unmatched left row, with NULL for the right one's columns.

`QueryError` is raised for bad syntax, an unknown table, column or function, a column name that is ambiguous
between joined tables, and an aggregate inside WHERE or inside another aggregate. Text and integers are never
compared or added to each other in the tests.
'''

_SQL_VISIBLE = r'''import pytest

from sqlmini import QueryError, query

T = {"t": (("id", "name", "n"), [(1, "ann", 5), (2, "bob", None), (3, "cy", 7)])}


def test_where_and_order():
    assert query(T, "SELECT name FROM t WHERE n > 4 ORDER BY n DESC") == [("cy",), ("ann",)]


def test_null_is_not_equal_to_anything():
    assert query(T, "SELECT id FROM t WHERE n = NULL") == []


def test_count():
    assert query(T, "SELECT COUNT(*), COUNT(n) FROM t") == [(3, 2)]


def test_an_unknown_column():
    with pytest.raises(QueryError):
        query(T, "SELECT nope FROM t")
'''

_SQL_HIDDEN = r'''import ast
import pathlib
import random
import sqlite3

import pytest

import sqlmini
from sqlmini import QueryError, query


def tables(r, size):
    pick = lambda *xs: r.choice(xs)  # noqa: E731
    return {
        "emp": (("id", "name", "dept", "pay"), [
            (i, pick("ann", "Bob", "cy", "O'Hara", None), pick(1, 2, 3, None), pick(-7, 0, 5, 5, 12, None))
            for i in range(size)]),
        "dept": (("id", "title", "boss"), [
            (i, pick("ops", "Eng", "a_b", None), pick(0, 1, 2, None)) for i in range(1, 4)]),
    }


def oracle(ts, sql):
    db = sqlite3.connect(":memory:")
    try:
        for name, (cols, rows) in ts.items():
            kinds = ["TEXT" if c in ("name", "title") else "INTEGER" for c in cols]
            db.execute(f"CREATE TABLE {name} ({', '.join(f'{c} {k}' for c, k in zip(cols, kinds))})")
            db.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(cols))})", rows)
        return db.execute(sql).fetchall()
    finally:
        db.close()


def same(sql, ts=None, ordered=False):
    for seed in range(6) if ts is None else [0]:
        data = ts or tables(random.Random(seed), seed * 3)
        want, got = oracle(data, sql), query(data, sql)
        if ordered:
            assert got == want, sql
        else:
            assert sorted(map(repr, got)) == sorted(map(repr, want)), sql


@pytest.mark.parametrize("sql", [
    "SELECT * FROM emp", "select E.*, d.TITLE from emp as e join dept d on e.dept = d.id",
    "SELECT e.id, d.title FROM emp e LEFT JOIN dept d ON e.dept = d.id AND d.boss = 1",
    "SELECT e.id, d.title FROM emp e LEFT JOIN dept d ON e.dept = d.id WHERE d.id IS NULL",
    "SELECT a.id, b.id, d.id FROM emp a JOIN emp b ON a.pay = b.pay LEFT JOIN dept d ON d.id = b.dept",
    "SELECT id FROM emp WHERE NOT (pay > 1)", "SELECT id FROM emp WHERE pay NOT IN (5, NULL)",
    "SELECT id, pay IN (5, NULL), pay NOT IN (1, 5) FROM emp", "SELECT id, NULL AND 0, NULL OR 1, NOT NULL FROM emp",
    "SELECT id FROM emp WHERE pay BETWEEN 0 AND 5 AND dept = 1", "SELECT id, pay NOT BETWEEN 0 AND NULL FROM emp",
    "SELECT id, pay / 5, pay % 5, pay / 0, pay % 0, -pay / 2 FROM emp", "SELECT id, 2 + 3 * 4 - 1, (2 + 3) * 4 FROM emp",
    "SELECT id, 10 - 3 - 2, 100 / 7 / 2, - 3 + 5 FROM emp",
    "SELECT id FROM emp WHERE name LIKE 'b%'", "SELECT id FROM emp WHERE name LIKE '_Y'",
    "SELECT id FROM emp WHERE name NOT LIKE '%a%'", "SELECT id FROM dept WHERE title LIKE 'a_b'",
    "SELECT id FROM emp WHERE name = 'O''Hara'", "SELECT name || '-' || id FROM emp",
    "SELECT id, (1 + 2) || 3 FROM emp",
    "SELECT id, CASE WHEN pay > 5 THEN 'hi' WHEN pay > -1 THEN 'mid' END FROM emp",
    "SELECT id, CASE dept WHEN 1 THEN 'one' WHEN NULL THEN 'null' ELSE 'other' END FROM emp",
    "SELECT COALESCE(pay, dept, -1), NULLIF(pay, 5), ABS(pay), LENGTH(name), UPPER(name), lower(name) FROM emp",
    "SELECT COUNT(*), COUNT(pay), COUNT(DISTINCT pay), SUM(pay), MIN(pay), MAX(name) FROM emp",
    "SELECT SUM(DISTINCT pay) + COUNT(*) * 2 FROM emp", "SELECT COUNT(*) FROM emp WHERE id > 1000",
    "SELECT SUM(pay) FROM emp WHERE id > 1000", "SELECT dept, COUNT(*) FROM emp WHERE id > 1000 GROUP BY dept",
    "SELECT dept, COUNT(*), SUM(pay) FROM emp GROUP BY dept",
    "SELECT dept AS k, MAX(pay) FROM emp GROUP BY k HAVING COUNT(*) > 1", "SELECT pay % 2, COUNT(*) FROM emp GROUP BY 1",
    "SELECT dept FROM emp GROUP BY dept HAVING SUM(pay) > 4 OR SUM(pay) IS NULL",
    "SELECT COUNT(*) FROM emp HAVING COUNT(*) > 3", "SELECT DISTINCT dept, pay FROM emp",
    "SELECT d.title, COUNT(e.id) FROM dept d LEFT JOIN emp e ON e.dept = d.id GROUP BY d.id, d.title",
    "SELECT id = 1 = 1, id < 2 = 1, 1 <> 2 FROM emp", "SELECT id FROM emp WHERE pay",
    "SELECT id FROM emp WHERE NOT pay IS NULL AND NOT dept = 1 OR id = 2",
    "SELECT id IS NOT NULL, name IS NULL FROM emp",
])
def test_same_rows_as_sqlite(sql):
    same(sql)


@pytest.mark.parametrize("sql", [
    "SELECT id, pay FROM emp ORDER BY pay, id", "SELECT id, pay FROM emp ORDER BY pay DESC, id DESC",
    "SELECT id, -pay AS pay FROM emp ORDER BY pay, id", "SELECT pay, id FROM emp ORDER BY 1 DESC, 2",
    "SELECT id FROM emp ORDER BY dept, pay % 3 DESC, id LIMIT 4 OFFSET 2", "SELECT id FROM emp ORDER BY id LIMIT 0",
    "SELECT dept, SUM(pay) s FROM emp GROUP BY dept ORDER BY s DESC, dept", "SELECT DISTINCT dept FROM emp ORDER BY dept DESC",
    "SELECT dept FROM emp GROUP BY dept ORDER BY COUNT(*) DESC, dept", "SELECT id FROM emp ORDER BY name, id LIMIT 3",
    "SELECT e.id, d.id FROM emp e JOIN dept d ON d.id >= e.dept ORDER BY e.id, d.id DESC",
])
def test_same_order_as_sqlite(sql):
    same(sql, ordered=True)


def expr(r, depth):
    if not depth or r.random() < 0.2:
        return r.choice(["id", "dept", "pay", "0", "1", "3", "NULL", "-2"])
    a, b, c = (expr(r, depth - 1) for _ in range(3))
    return r.choice([
        f"{a} + {b}", f"{a} - {b}", f"{a} * {b}", f"{a} / {b}", f"{a} % {b}", f"({a} = {b})", f"({a} < {b})",
        f"({a} AND {b})", f"({a} OR {b})", f"(NOT {a})", f"({a} IS NULL)", f"({a} IN ({b}, {c}))",
        f"({a} BETWEEN {b} AND {c})", f"({a})", f"CASE WHEN {a} THEN {b} ELSE {c} END", f"COALESCE({a}, {b})",
        f"NOT {a} = {b}" if r.random() < 0 else f"({a} <> {b})"])


@pytest.mark.parametrize("seed", range(30))
def test_random_expressions(seed):
    r = random.Random(seed)
    for _ in range(10):
        same(f"SELECT id, {expr(r, 3)} FROM emp WHERE {expr(r, 2)}", ts=tables(r, 8))


@pytest.mark.parametrize("sql", [
    "SELECT", "SELECT id emp", "SELECT id FROM nope", "SELECT nope FROM emp", "SELECT NOPE(id) FROM emp",
    "SELECT id FROM emp JOIN dept ON emp.dept = dept.id", "SELECT id FROM emp WHERE COUNT(*) > 1",
    "SELECT SUM(COUNT(*)) FROM emp", "SELECT id FROM emp WHERE", "SELECT id FROM emp LIMIT", "SELECT id, FROM emp",
    "SELECT id FROM emp extra junk", "SELECT 'open FROM emp", "SELECT (id FROM emp", "SELECT x.id FROM emp e",
    "SELECT emp.id FROM emp e", "SELECT CASE WHEN 1 THEN 2 FROM emp", "SELECT id FROM emp GROUP dept",
])
def test_errors(sql):
    for size in (0, 4):
        with pytest.raises(QueryError):
            query(tables(random.Random(1), size), sql)


def test_no_borrowed_engine():
    for f in pathlib.Path(sqlmini.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not {"sqlite3", "_sqlite3", "sqlparse", "duckdb", "pandas"} & {n.split(".")[0] for n in names}
'''

_SQL_SOLUTION = r'''"""SELECT over lists of tuples."""

import re


class QueryError(ValueError):
    pass


TOKEN = re.compile(r"\s*(?:(\d+)|'((?:[^']|'')*)'|([A-Za-z_]\w*)|(<>|!=|<=|>=|\|\||[-+*/%(),.=<>]))")
RESERVED = set("select distinct from as join inner left on where group by having order asc desc limit offset and or "
               "not is null in between like case when then else end".split())
AGGREGATES = {"count", "sum", "min", "max"}
ARITY = {"coalesce": (2, 99), "nullif": (2, 2), "abs": (1, 1), "length": (1, 1), "upper": (1, 1), "lower": (1, 1)}


def tokens(sql):
    out, i = [], 0
    sql = sql.rstrip()
    while i < len(sql):
        m = TOKEN.match(sql, i)
        if not m:
            raise QueryError(f"bad syntax at {sql[i:i + 10]!r}")
        i = m.end()
        num, text, word, op = m.groups()
        if num is not None:
            out.append(("num", int(num)))
        elif text is not None:
            out.append(("str", text.replace("''", "'")))
        elif word is not None:
            low = word.lower()
            out.append(("key" if low in RESERVED else "name", low))
        else:
            out.append(("op", op))
    return [*out, ("end", None)]


class Parser:
    def __init__(self, sql):
        self.t, self.i = tokens(sql), 0

    def at(self, *values):
        kind, v = self.t[self.i]
        return kind in ("key", "op") and v in values

    def take(self, *values):
        if self.at(*values):
            self.i += 1
            return self.t[self.i - 1][1]
        return None

    def need(self, value):
        if not self.take(value):
            raise QueryError(f"expected {value}")

    def name(self):
        kind, v = self.t[self.i]
        if kind != "name":
            raise QueryError("expected a name")
        self.i += 1
        return v

    def number(self):
        kind, v = self.t[self.i]
        if kind != "num":
            raise QueryError("expected a number")
        self.i += 1
        return v

    def listed(self, one):
        out = [one()]
        while self.take(","):
            out.append(one())
        return out

    def alias(self):
        if self.take("as") or self.t[self.i][0] == "name":
            return self.name()
        return None

    def select(self):
        q = {"joins": [], "where": None, "group": [], "having": None, "order": [], "limit": None, "offset": 0}
        self.need("select")
        q["distinct"] = bool(self.take("distinct"))
        q["items"] = self.listed(self.item)
        self.need("from")
        q["from"] = self.source()
        while self.at("join", "inner", "left"):
            kind = self.take("left", "inner")
            self.need("join")
            src = self.source()
            self.need("on")
            q["joins"].append((kind == "left", src, self.expr()))
        if self.take("where"):
            q["where"] = self.expr()
        if self.take("group"):
            self.need("by")
            q["group"] = self.listed(self.expr)
        if self.take("having"):
            q["having"] = self.expr()
        if self.take("order"):
            self.need("by")
            q["order"] = self.listed(lambda: (self.expr(), self.take("asc", "desc") == "desc"))
        if self.take("limit"):
            q["limit"] = self.number()
            if self.take("offset"):
                q["offset"] = self.number()
        if self.t[self.i][0] != "end":
            raise QueryError("unexpected text after the query")
        return q

    def source(self):
        table = self.name()
        return table, self.alias() or table

    def item(self):
        if self.take("*"):
            return ("star", None), None
        if self.t[self.i][0] == "name" and self.t[self.i + 1:self.i + 3] == [("op", "."), ("op", "*")]:
            who = self.name()
            self.i += 2
            return ("star", who), None
        return self.expr(), self.alias()

    def expr(self):
        left = self.conj()
        while self.take("or"):
            left = ("or", left, self.conj())
        return left

    def conj(self):
        left = self.neg()
        while self.take("and"):
            left = ("and", left, self.neg())
        return left

    def neg(self):
        return ("not", self.neg()) if self.take("not") else self.equality()

    def equality(self):
        left = self.binary(0)
        while True:
            op = self.take("=", "<>", "!=")
            if op:
                left = ("bin", "=" if op == "=" else "<>", left, self.binary(0))
                continue
            if self.take("is"):
                no = self.take("not")
                self.need("null")
                left = ("isnull", left)
            else:
                no = self.take("not")
                if self.take("in"):
                    self.need("(")
                    left = ("in", left, self.listed(self.expr))
                    self.need(")")
                elif self.take("between"):
                    low = self.binary(0)
                    self.need("and")
                    high = self.binary(0)
                    left = ("and", ("bin", ">=", left, low), ("bin", "<=", left, high))
                elif self.take("like"):
                    left = ("bin", "like", left, self.binary(0))
                elif no:
                    raise QueryError("misplaced NOT")
                else:
                    return left
            if no:
                left = ("not", left)

    LEVELS = (("<", "<=", ">", ">="), ("+", "-"), ("*", "/", "%"), ("||",))

    def binary(self, level):
        if level == len(self.LEVELS):
            return self.unary()
        left = self.binary(level + 1)
        while True:
            op = self.take(*self.LEVELS[level])
            if not op:
                return left
            left = ("bin", op, left, self.binary(level + 1))

    def unary(self):
        if self.take("-"):
            return ("neg", self.unary())
        kind, v = self.t[self.i]
        if kind in ("num", "str"):
            self.i += 1
            return ("lit", v)
        if self.take("null"):
            return ("lit", None)
        if self.take("("):
            e = self.expr()
            self.need(")")
            return e
        if self.take("case"):
            base = None if self.at("when") else self.expr()
            whens = []
            while self.take("when"):
                test = self.expr()
                self.need("then")
                whens.append((test if base is None else ("bin", "=", base, test), self.expr()))
            other = self.expr() if self.take("else") else ("lit", None)
            self.need("end")
            if not whens:
                raise QueryError("CASE needs WHEN")
            return ("case", whens, other)
        name = self.name()
        if self.take("("):
            return self.call(name)
        if self.take("."):
            return ("col", name, self.name())
        return ("col", None, name)

    def call(self, name):
        if name in AGGREGATES:
            if name == "count" and self.take("*"):
                self.need(")")
                return ("agg", "count", False, None)
            distinct = bool(self.take("distinct"))
            arg = self.expr()
            self.need(")")
            return ("agg", name, distinct, arg)
        if name not in ARITY:
            raise QueryError(f"no function {name}")
        args = self.listed(self.expr)
        self.need(")")
        if not ARITY[name][0] <= len(args) <= ARITY[name][1]:
            raise QueryError(f"wrong number of arguments to {name}")
        return ("fn", name, args)


def children(e):
    kind = e[0]
    if kind == "case":
        return [x for w in e[1] for x in w] + [e[2]]
    if kind == "in":
        return [e[1], *e[2]]
    if kind == "fn":
        return e[2]
    if kind == "agg":
        return [] if e[3] is None else [e[3]]
    return [x for x in e[1:] if isinstance(x, tuple)] if kind not in ("lit", "col", "slot") else []


def has_aggregate(e):
    return e[0] == "agg" or any(map(has_aggregate, children(e)))


def truth(v):
    if v is None:
        return None
    if isinstance(v, str):
        m = re.match(r"\s*[-+]?\d+", v)
        return bool(m and int(m.group()))
    return v != 0


def as_int(v):
    return None if v is None else int(v)


def like(text, pattern):
    rx = "".join(".*" if c == "%" else "." if c == "_" else re.escape(c) for c in str(pattern))
    return re.fullmatch(rx, str(text), re.I | re.S) is not None


def binary(op, a, b):
    if a is None or b is None:
        return None
    if op == "||":
        return f"{a}{b}"
    if op == "like":
        return int(like(a, b))
    if op in ("/", "%"):
        if b == 0:
            return None
        q = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
        return q if op == "/" else a - q * b
    if op in ("+", "-", "*"):
        return a + b if op == "+" else a - b if op == "-" else a * b
    if isinstance(a, str) != isinstance(b, str):
        a, b = isinstance(a, str), isinstance(b, str)
    return int({"=": a == b, "<>": a != b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op])


def evaluate(e, row, group=None):
    kind = e[0]
    if kind == "lit":
        return e[1]
    if kind == "slot":
        return row[e[1]]
    ev = lambda x: evaluate(x, row, group)  # noqa: E731
    if kind == "bin":
        return binary(e[1], ev(e[2]), ev(e[3]))
    if kind == "neg":
        v = ev(e[1])
        return None if v is None else -v
    if kind == "not":
        v = truth(ev(e[1]))
        return None if v is None else int(not v)
    if kind in ("and", "or"):
        a, b = truth(ev(e[1])), truth(ev(e[2]))
        decides = kind == "or"
        if a is decides or b is decides:
            return int(decides)
        return None if a is None or b is None else int(not decides)
    if kind == "isnull":
        return int(ev(e[1]) is None)
    if kind == "in":
        v, found = ev(e[1]), 0
        for x in e[2]:
            hit = binary("=", v, ev(x))
            if hit:
                return 1
            if hit is None:
                found = None
        return found
    if kind == "case":
        for test, then in e[1]:
            if truth(ev(test)):
                return ev(then)
        return ev(e[2])
    if kind == "fn":
        args = [ev(x) for x in e[2]]
        if e[1] == "coalesce":
            return next((a for a in args if a is not None), None)
        if e[1] == "nullif":
            return None if binary("=", *args) else args[0]
        if args[0] is None:
            return None
        return {"abs": lambda v: abs(v), "length": lambda v: len(str(v)), "upper": lambda v: str(v).upper(),
                "lower": lambda v: str(v).lower()}[e[1]](args[0])
    _, name, distinct, arg = e
    if arg is None:
        return len(group)
    values = [v for v in (evaluate(arg, r) for r in group) if v is not None]
    if distinct:
        values = list(dict.fromkeys(values))
    if name == "count":
        return len(values)
    return {"sum": sum, "min": min, "max": max}[name](values) if values else None


def sort_key(v):
    return (0, 0) if v is None else (2, v) if isinstance(v, str) else (1, v)


def query(tables, sql):
    q = Parser(sql).select()
    known = {name.lower(): t for name, t in tables.items()}
    scope = []

    def add(src):
        if src[0] not in known:
            raise QueryError(f"no table {src[0]}")
        cols, rows = known[src[0]]
        scope.extend((src[1], c.lower()) for c in cols)
        return [tuple(r) for r in rows], len(cols)

    def bind(e, aggregates=True):
        kind = e[0]
        if kind == "col":
            hits = [i for i, (who, c) in enumerate(scope) if c == e[2] and e[1] in (None, who)]
            if len(hits) != 1:
                raise QueryError(f"{'ambiguous' if hits else 'no'} column {e[2]}")
            return ("slot", hits[0])
        if kind == "agg":
            if not aggregates:
                raise QueryError("misplaced aggregate")
            return (*e[:3], None if e[3] is None else bind(e[3], False))
        go = lambda x: bind(x, aggregates)  # noqa: E731
        if kind == "case":
            return ("case", [(go(a), go(b)) for a, b in e[1]], go(e[2]))
        if kind == "in":
            return ("in", go(e[1]), [go(x) for x in e[2]])
        if kind == "fn":
            return ("fn", e[1], [go(x) for x in e[2]])
        return tuple(go(x) if isinstance(x, tuple) else x for x in e)

    rows, _ = add(q["from"])
    for left, src, on in q["joins"]:
        right, width = add(src)
        on = bind(on, False)
        joined = []
        for a in rows:
            hits = [a + b for b in right if truth(evaluate(on, a + b))]
            joined += hits or ([a + (None,) * width] if left else [])
        rows = joined

    items, aliases = [], {}
    for e, alias in q["items"]:
        if e[0] == "star":
            slots = [("slot", i) for i, (who, _) in enumerate(scope) if e[1] in (None, who)]
            if not slots:
                raise QueryError(f"no table {e[1]}")
            items += slots
            continue
        items.append(bind(e))
        if alias:
            aliases.setdefault(alias, items[-1])

    def term(e, alias_first, aggregates=True):
        if e[0] == "lit" and isinstance(e[1], int):
            if not 1 <= e[1] <= len(items):
                raise QueryError("position out of range")
            return items[e[1] - 1]
        if e[0] == "col" and e[1] is None and e[2] in aliases and (
                alias_first or not any(c == e[2] for _, c in scope)):
            return aliases[e[2]]
        return named(e, aggregates)

    def named(e, aggregates=True):
        try:
            return bind(e, aggregates)
        except QueryError:
            return bind(swap(e), aggregates)

    def swap(e):
        if e[0] == "col" and e[1] is None and e[2] in aliases and not any(c == e[2] for _, c in scope):
            return aliases[e[2]]
        if e[0] == "case":
            return ("case", [(swap(a), swap(b)) for a, b in e[1]], swap(e[2]))
        if e[0] == "in":
            return ("in", swap(e[1]), [swap(x) for x in e[2]])
        if e[0] == "fn":
            return ("fn", e[1], [swap(x) for x in e[2]])
        return tuple(swap(x) if isinstance(x, tuple) else x for x in e)

    where = q["where"] and bind(q["where"], False)
    group = [term(e, False, False) for e in q["group"]]
    if any(map(has_aggregate, group)):
        raise QueryError("aggregate in GROUP BY")
    having = q["having"] and named(q["having"])
    order = [(term(e, True), down) for e, down in q["order"]]
    if where:
        rows = [r for r in rows if truth(evaluate(where, r))]
    if group or having or any(map(has_aggregate, [*items, *(e for e, _ in order)])):
        groups = {} if group else {(): []}
        for r in rows:
            groups.setdefault(tuple(evaluate(g, r) for g in group), []).append(r)
        units = [(g[0] if g else (None,) * len(scope), g) for g in groups.values()]
        if having:
            units = [u for u in units if truth(evaluate(having, *u))]
    else:
        units = [(r, None) for r in rows]
    out = [(tuple(evaluate(e, *u) for e in items), [evaluate(e, *u) for e, _ in order]) for u in units]
    if q["distinct"]:
        first = {}
        for row, keys in out:
            first.setdefault(row, keys)
        out = list(first.items())
    for i in reversed(range(len(order))):
        out.sort(key=lambda x: sort_key(x[1][i]), reverse=order[i][1])
    end = None if q["limit"] is None else q["offset"] + q["limit"]
    return [row for row, _ in out][q["offset"]:end]
'''

SQLMINI = Task(
    id="sqlmini",
    files={"SPEC.md": _SQL_SPEC, "sqlmini/__init__.py": '"""See SPEC.md."""\n',
           "tests/test_sqlmini.py": _SQL_VISIBLE, "conftest.py": ""},
    parts=(_ASK,),
    hidden={"tests_hidden/test_sqlmini_hidden.py": _SQL_HIDDEN},
    solution={"sqlmini/__init__.py": _SQL_SOLUTION},
)

# --- a spreadsheet ------------------------------------------------------------

_SHEET_SPEC = r'''# sheet: a spreadsheet model

`sheet/__init__.py` provides `Sheet`. Cells are named `A1` to `ZZ999`, in either case. Use only the standard library,
and not `eval` or `exec`.

- `set(cell, value)`: `value` is an `int`, a `str`, or `None` to clear. A string beginning with `=` is a formula. A
  string that is an optional `-` and digits is stored as that integer. Any other string is text.
- `raw(cell)`: what is stored. Integers and text as they are, formulas in the normal form below, `None` if empty.
- `get(cell)`: the value: an `int`, a `str`, or `None` for an empty cell.
- `insert_rows(at, n=1)`, `delete_rows(at, n=1)`: `at` is the first new or removed row, from 1. Other rows move, and
  every formula on the sheet is rewritten to follow.
- `copy(src, dst)`: copies a cell, moving its relative references by the distance between the two.
- `undo()`, `redo()`: return `True`, or `False` with nothing to do. Every `set`, `copy`, `insert_rows` and `delete_rows`
  is one step. A new change discards what could be redone.

A cell name that is not valid raises `ValueError` and changes nothing.

## Formulas

`expr`, loosest first: comparisons `= <> < <= > >=` (1 or 0; `1<2<3` is not a formula); `&` joins text; `+ -`; `* /`; unary `-`;
numbers, `"text"` (a doubled quote for one inside), references, `(expr)`, and function calls. The same level groups to
the left. `/` rounds toward negative infinity. A reference may fix either part with `$`: `$A1`, `A$1`, `$A$1`.

- An empty cell is 0 in arithmetic and comparisons, and "" when joined or passed to `LEN`. `get("=B1")` with B1
  empty is 0. An integer is joined as its digits.
- `SUM MIN MAX COUNT` take one or more expressions or ranges like `A1:B3`, corners in any order. A range anywhere else
  cannot be parsed. In a range, text and empty
  cells are skipped. `COUNT` counts integers. `MIN` and `MAX` of nothing are 0. A direct argument that is text is `#VALUE!`,
  except that `COUNT` does not count it.
- `IF(test, a, b)` evaluates only the branch it takes, and any integer but 0 is true. `ABS(x)`, `LEN(x)`.
- `IFERROR(x, other)` is `x`, or `other` if `x` is any error.

Errors are values, returned by `get` as text:

- `#ERROR!`: the formula cannot be parsed, or has the wrong number of arguments. `raw` returns it as it was given. It has
  no references, so nothing rewrites it.
- `#NAME?`: an unknown function. `#DIV/0!`: division by zero. `#REF!`: a reference that no longer exists.
- `#VALUE!`: arithmetic on text, `IF` on text, or a comparison between text and an integer.
- `#CYCLE!`: the value depends on itself. Every cell on the cycle has it, and so has a cell that reads one. A branch
  `IF` does not take is not read. `IFERROR` does not hide a cycle its own cell is on.

An error in an operand is the result. With two, the left one wins. An error inside a range is the result of the function
reading it, `COUNT` included, the first in row order (A1, B1, A2, B2). Typed text such as `#REF!` is only text.

## Normal form

`raw` gives a formula in capitals (text aside), with no spaces and only the brackets needed to keep its grouping:
`= ( a1 + b2 )*sum( c1 : a3 )` is `=(A1+B2)*SUM(A1:C3)`, and `=(1+2)+3` is `=1+2+3`, but `=1+(2+3)` stays. Leading zeros
are dropped. Range corners are put top left first; a `$` stays with the row or column it was typed on.

## Moving

Inserting or deleting rows moves references with or without `$`. A reference to a deleted cell becomes `#REF!`, and stays
in the formula as `#REF!`. A range loses its deleted rows, and is `#REF!` only if all are gone. Inserting inside a
range widens it; inserting at its first row moves it. A row pushed past 999 is lost, and a reference to it is `#REF!`.
In `copy`, a relative reference that would leave the sheet is `#REF!`, and a range is if either corner would. A copied
range is put in normal form again.
'''

_SHEET_VISIBLE = r'''from sheet import Sheet


def test_sums_follow_their_cells():
    s = Sheet()
    s.set("A1", 2)
    s.set("A2", "3")
    s.set("B1", "=sum(a1:a2) * 2")
    assert s.get("B1") == 10 and s.raw("B1") == "=SUM(A1:A2)*2"
    s.set("A1", 10)
    assert s.get("B1") == 26


def test_undo():
    s = Sheet()
    s.set("A1", 1)
    s.set("A1", 2)
    assert s.undo() and s.get("A1") == 1
    assert s.redo() and s.get("A1") == 2 and not s.redo()


def test_inserting_a_row_moves_references():
    s = Sheet()
    s.set("A1", 7)
    s.set("B1", "=A1+1")
    s.insert_rows(1)
    assert s.raw("B2") == "=A2+1" and s.get("B2") == 8 and s.get("A1") is None


def test_dividing_by_zero():
    s = Sheet()
    s.set("A1", "=1/0")
    assert s.get("A1") == "#DIV/0!"
'''

_SHEET_HIDDEN = r'''import ast
import pathlib
import random

import pytest

import sheet
from sheet import Sheet


def made(**cells):
    s = Sheet()
    for k, v in cells.items():
        s.set(k, v)
    return s


@pytest.mark.parametrize("typed, normal", [
    ("= ( a1 + b2 )*sum( c1 : a3 )", "=(A1+B2)*SUM(A1:C3)"), ("=(1+2)+3", "=1+2+3"), ("=1+(2+3)", "=1+(2+3)"),
    ("=((A1))", "=A1"), ("=(2*3)+1", "=2*3+1"), ("=-(1+2)", "=-(1+2)"), ("=-(a1)", "=-A1"), ("=1-(-2)", "=1--2"),
    ('="a ""b"" c" & "D"', '="a ""b"" c"&"D"'), ("=(1=2)=0", "=(1=2)=0"), ("=1&(2+3)", "=1&2+3"), ("=(1&2)+3", "=(1&2)+3"),
    ("=if(a1>0,(1),(2+3))", "=IF(A1>0,1,2+3)"), ("=$c$3:a1", "=$c$3:a1"), ("=sum($c3:a$1)", "=SUM(A$1:$C3)"),
    ("=007+1", "=7+1"), ("=6/(2*3)", "=6/(2*3)"), ("=(6/2)*3", "=6/2*3"), ("=-(2*3)", "=-(2*3)"), ("=(-2)*3", "=-2*3"),
    ("=foo( 1 , 2 )", "=FOO(1,2)"), ("=1+", "=1+"), ("=zzz1", "=zzz1"),
])
def test_normal_form(typed, normal):
    s = made(E9=typed)
    assert s.raw("E9") == normal
    s.set("F9", normal)
    assert s.raw("F9") == normal


@pytest.mark.parametrize("formula, value", [
    ("=7/2", 3), ("=-7/2", -4), ("=2+3*4", 14), ("=10-3-2", 5), ("=1&2+3", "15"), ("=1<2", 1), ("=\"a\"=\"a\"", 1),
    ("=\"a\"=1", "#VALUE!"), ("=B1", 0), ("=B1=0", 1), ("=\"x\"&B1", "x"), ("=LEN(B1)", 0), ("=LEN(123)", 3), ("=ABS(-4)", 4),
    ("=1+\"2\"", "#VALUE!"), ("=1/0+\"a\"", "#DIV/0!"), ("=\"a\"*1+1/0", "#VALUE!"), ("=1/0+foo(1)", "#DIV/0!"),
    ("=foo(1)", "#NAME?"), ("=SUM()", "#ERROR!"), ("=IF(1,2)", "#ERROR!"), ("=ABS(1,2)", "#ERROR!"), ("=1+", "#ERROR!"),
    ("=1<2<3", "#ERROR!"), ("=A1000", "#ERROR!"), ("=A0", "#ERROR!"), ("=AAA1", "#ERROR!"), ("=A1:B2", "#ERROR!"), ("=", "#ERROR!"),
    ("=IF(0,1/0,5)", 5), ("=IF(\"a\",1,2)", "#VALUE!"), ("=IFERROR(1/0,9)", 9), ("=IFERROR(foo(1),8)", 8),
    ("=IFERROR(3,1/0)", 3), ("=SUM(1,\"a\")", "#VALUE!"), ("=COUNT(1,\"a\",2)", 2), ("=MIN(C1:C3)", 0), ("=MAX(-5,-2)", -2),
    ("=SUM(D1:D4)", 7), ("=COUNT(D1:D4)", 2), ("=MIN(D1:D4,9)", 3), ("=D3+1", "#VALUE!"), ("=--3", 3), ("=\"#REF!\"&1", "#REF!1"),
    ("=IFERROR(E1,3)", "#REF!"), ("=B1<1", 1), ("=B1=\"\"", "#VALUE!"), ("=zz999", 0),
])
def test_values(formula, value):
    s = made(D1=3, D2="4", D3="word", E1="#REF!", A9=formula)
    assert s.get("A9") == value


def test_what_is_stored():
    s = made(A1="-12", A2="1 2", A3="007", A4="-", A5="+3", A6="")
    assert [s.raw(f"A{i}") for i in range(1, 7)] == [-12, "1 2", 7, "-", "+3", ""]
    s.set("a1", None)
    assert s.raw("A1") is None and s.get("A1") is None


def test_errors_in_a_range_come_in_row_order():
    s = made(B1="=foo(1)", A2="=1/0", C1="=SUM(A1:B2)", C2="=COUNT(A2:B2)", C3="=IFERROR(SUM(A1:B2),1)")
    assert (s.get("C1"), s.get("C2"), s.get("C3")) == ("#NAME?", "#DIV/0!", 1)


def test_cycles():
    s = made(A1="=B1", B1="=C1+1", C1="=A1", D1="=A1+1", E1="=IFERROR(A1,5)", F1="=IFERROR(F1,1)", G1="=IF(1,2,G1)")
    assert [s.get(f"{c}1") for c in "ABCDEFG"] == ["#CYCLE!"] * 4 + [5, "#CYCLE!", 2]
    assert made(A1="=SUM(A1:A3)").get("A1") == "#CYCLE!"
    s.set("C1", 1)
    assert [s.get(f"{c}1") for c in "ABDE"] == [2, 2, 3, 2]


def test_every_cell_on_a_cycle_whatever_is_read_first():
    cells = {"A1": "=IFERROR(B1,1)", "B1": "=A1+1", "C1": "=IFERROR(B1,7)"}
    for first in cells:
        s = made(**cells)
        s.get(first)
        assert [s.get(c) for c in cells] == ["#CYCLE!", "#CYCLE!", 7]


def test_a_long_chain():
    s = Sheet()
    s.set("A1", 1)
    for i in range(2, 1000):
        s.set(f"A{i}", f"=A{i - 1}+1")
    for i in range(1, 1000):
        s.set(f"B{i}", f"=A{i}+B{i - 1}" if i > 1 else "=A999")
    assert s.get("A999") == 999 and s.get("B999") == 999 + sum(range(2, 1000))


def test_a_long_chain_of_shared_parts():
    s = made(A1=1)
    for i in range(2, 200):
        s.set(f"A{i}", f"=A{i - 1}+A{i - 1}-A{i - 1}")
    assert s.get("A199") == 1


def test_inserting():
    s = made(A5=1, B1="=A5+$A$5", B2="=SUM(A2:A5)", B3="=SUM(A3:A5)", B4="=A2")
    s.insert_rows(3, 2)
    assert [s.raw(c) for c in ("B1", "B2", "B5", "B6")] == ["=A7+$A$7", "=SUM(A2:A7)", "=SUM(A5:A7)", "=A2"]
    assert s.raw("A7") == 1 and s.raw("B3") is None


def test_deleting():
    s = made(A1=1, A2=2, A3=3, A4=4, C9="=SUM(A1:A4)", D9="=A2+A$4", E9="=SUM(A2:A3)", F9="=SUM(A3:A4)", G9="=A1", H9="=1+")
    s.delete_rows(2, 2)
    assert [s.raw(f"{c}7") for c in "CDEFGH"] == [
        "=SUM(A1:A2)", "=#REF!+A$2", "=SUM(#REF!)", "=SUM(A2:A2)", "=A1", "=1+"]
    assert [s.get(f"{c}7") for c in "CDEFGH"] == [5, "#REF!", "#REF!", 4, 1, "#ERROR!"]
    s.set("A9", "=iferror(#REF!,3)")
    assert s.get("A9") == 3 and s.raw("A9") == "=IFERROR(#REF!,3)"


def test_rows_pushed_off_the_end():
    s = made(A998=1, A999=2, B1="=A999", B2="=A998", B3="=SUM(A998:A999)", B4="=SUM(A999:A999)")
    s.insert_rows(500)
    assert [s.raw(f"B{i}") for i in range(1, 5)] == ["=#REF!", "=A999", "=SUM(A999:A999)", "=SUM(#REF!)"]
    assert s.get("A999") == 1 and s.undo() and s.get("A999") == 2 and s.get("B3") == 3


def test_copying():
    s = made(B2="=A1+$A1+A$1+$A$1&\"a1\"", C5="=SUM(A4:$B$5)", D1=4, D2="=1+")
    s.copy("B2", "C4")
    assert s.raw("C4") == "=B3+$A3+B$1+$A$1&\"a1\""
    s.copy("B2", "A1")
    assert s.raw("A1") == "=#REF!+#REF!+#REF!+$A$1&\"a1\""
    s.copy("C5", "E8")
    assert s.raw("E8") == "=SUM($B$5:C7)"
    s.copy("D1", "D9")
    s.copy("D2", "D8")
    s.copy("Z9", "D1")
    assert (s.raw("D9"), s.raw("D8"), s.raw("D1")) == (4, "=1+", None)
    s.copy("C5", "C1")
    assert s.raw("C1") == "=SUM(#REF!)"


@pytest.mark.parametrize("bad", ["", "A", "1", "A0", "A1000", "AAA1", "$A1", "A01x", "A1:B2", " A1"])
def test_bad_names_change_nothing(bad):
    s = made(A1=1)
    for call in (lambda: s.set(bad, 2), lambda: s.get(bad), lambda: s.raw(bad), lambda: s.copy("A1", bad)):
        with pytest.raises(ValueError):
            call()
    assert s.undo() and not s.undo()


def look(s):
    return [(s.raw(f"{c}{r}"), s.get(f"{c}{r}")) for r in range(1, 13) for c in "ABCD"]


@pytest.mark.parametrize("seed", range(25))
def test_undo_and_redo_give_back_every_state(seed):
    r = random.Random(seed)
    s, seen = Sheet(), []
    seen.append(look(s))
    cell = lambda: f"{r.choice('ABCD')}{r.randint(1, 9)}"  # noqa: E731
    for _ in range(25):
        roll = r.random()
        if roll < 0.6:
            s.set(cell(), r.choice([r.randint(-5, 5), None, "t", f"={cell()}+{cell()}", f"=SUM({cell()}:{cell()})",
                                    f"=IF({cell()}>1,{cell()},${cell()})", f"=IFERROR({cell()}/{cell()},2)"]))
        elif roll < 0.75:
            s.copy(cell(), cell())
        elif roll < 0.88:
            s.insert_rows(r.randint(1, 9), r.randint(1, 2))
        else:
            s.delete_rows(r.randint(1, 9), r.randint(1, 2))
        seen.append(look(s))
    for want in reversed(seen[:-1]):
        assert s.undo() and look(s) == want
    assert not s.undo()
    for want in seen[1:]:
        assert s.redo() and look(s) == want
    assert not s.redo() and s.undo()
    s.set("A1", 99)
    assert not s.redo()


def test_no_eval():
    """A call to the builtin. A method of that name, or the word in a comment, is fine."""
    for f in pathlib.Path(sheet.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            called = isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id
            assert called not in ("eval", "exec")
'''

_SHEET_SOLUTION = r'''"""A spreadsheet model. Formulas are stored as trees and printed when asked for."""

import re

ROWS, COLS = 999, 26 * 27
NAME = re.compile(r"([A-Za-z]{1,2})([1-9]\d{0,2})")
TOKEN = re.compile(r'\s*(?:(\d+)|"((?:[^"]|"")*)"|(#[Rr][Ee][Ff]!)|(\$?[A-Za-z]{1,2}\$?[1-9]\d{0,2}(?![\w$]))'
                   r'|([A-Za-z]+)|(<>|<=|>=|[-+*/&=<>(),:]))')
ARITY = {"IF": (3, 3), "IFERROR": (2, 2), "ABS": (1, 1), "LEN": (1, 1),
         "SUM": (1, 999), "MIN": (1, 999), "MAX": (1, 999), "COUNT": (1, 999)}
LEVEL = {op: i for i, ops in enumerate((("=", "<>", "<", "<=", ">", ">="), ("&",), ("+", "-"), ("*", "/"))) for op in ops}
REF = ("ref!",)


class Err(str):
    """An error value, told apart from text that reads the same."""


class Bad(Exception):
    pass


def col_number(letters):
    n = 0
    for c in letters.upper():
        n = n * 26 + ord(c) - 64
    return n


def col_name(n):
    out = ""
    while n:
        n, r = divmod(n - 1, 26)
        out = chr(65 + r) + out
    return out


def address(cell):
    m = NAME.fullmatch(cell) if isinstance(cell, str) else None
    if not m:
        raise ValueError(f"not a cell: {cell!r}")
    return int(m[2]), col_number(m[1])


class Parser:
    def __init__(self, text):
        self.t, i, text = [], 0, text.rstrip()
        while i < len(text):
            m = TOKEN.match(text, i)
            if not m:
                raise Bad
            i = m.end()
            kind = m.lastindex
            self.t.append((("num", "str", "gone", "cell", "name", "op")[kind - 1], m[kind]))
        self.t.append(("end", ""))
        self.i = 0

    def take(self, *ops):
        kind, v = self.t[self.i]
        if kind == "op" and v in ops:
            self.i += 1
            return v
        return None

    def need(self, op):
        if not self.take(op):
            raise Bad

    def formula(self):
        e = self.level(0)
        if self.t[self.i][0] != "end":
            raise Bad
        return e

    def level(self, n):
        if n == 4:
            return ("neg", self.level(4)) if self.take("-") else self.atom()
        left = self.level(n + 1)
        while True:
            op = self.take(*(o for o, at in LEVEL.items() if at == n))
            if not op:
                return left
            left = ("bin", op, left, self.level(n + 1))
            if n == 0:
                return left

    def ref(self):
        m = re.fullmatch(r"(\$?)([A-Za-z]+)(\$?)(\d+)", self.t[self.i][1])
        self.i += 1
        return ("ref", int(m[4]), col_number(m[2]), bool(m[3]), bool(m[1]))

    def atom(self):
        kind, v = self.t[self.i]
        if kind == "cell":
            return self.ref()
        self.i += 1
        if kind == "num":
            return ("num", int(v))
        if kind == "str":
            return ("str", v.replace('""', '"'))
        if kind == "gone":
            return REF
        if (kind, v) == ("op", "("):
            e = self.level(0)
            self.need(")")
            return e
        if kind != "name":
            raise Bad
        name, args = v.upper(), []
        self.need("(")
        if not self.take(")"):
            args.append(self.argument(name))
            while self.take(","):
                args.append(self.argument(name))
            self.need(")")
        low, high = ARITY.get(name, (0, 999))
        if not low <= len(args) <= high:
            raise Bad
        return ("call", name, args)

    def argument(self, name):
        if name in ("SUM", "MIN", "MAX", "COUNT") and [k for k, _ in self.t[self.i:self.i + 3:2]] == ["cell", "cell"] and (
                self.t[self.i + 1] == ("op", ":")):
            a = self.ref()
            self.i += 1
            return ordered(a, self.ref())
        return self.level(0)


def ordered(a, b):
    """A range with its corners put top left first."""
    r1, r2 = sorted([(a[1], a[3]), (b[1], b[3])], key=lambda x: x[0])
    c1, c2 = sorted([(a[2], a[4]), (b[2], b[4])], key=lambda x: x[0])
    return ("range", ("ref", r1[0], c1[0], r1[1], c1[1]), ("ref", r2[0], c2[0], r2[1], c2[1]))


def show(e, level=0):
    kind = e[0]
    if kind == "num":
        return str(e[1])
    if kind == "str":
        return '"' + e[1].replace('"', '""') + '"'
    if kind == "ref!":
        return "#REF!"
    if kind == "ref":
        return f"{'$' * e[4]}{col_name(e[2])}{'$' * e[3]}{e[1]}"
    if kind == "range":
        return f"{show(e[1])}:{show(e[2])}"
    if kind == "call":
        return f"{e[1]}({','.join(map(show, e[2]))})"
    if kind == "neg":
        return "-" + show(e[1], 4)
    at = LEVEL[e[1]]
    text = show(e[2], at + (at == 0)) + e[1] + show(e[3], at + 1)
    return f"({text})" if at < level else text


def rewrite(e, one, span):
    kind = e[0]
    if kind == "ref":
        return one(e)
    if kind == "range":
        return span(e)
    if kind == "call":
        return ("call", e[1], [rewrite(x, one, span) for x in e[2]])
    return tuple(rewrite(x, one, span) if isinstance(x, tuple) else x for x in e)


class Sheet:
    def __init__(self):
        self._cells, self._done, self._undone, self._values = {}, [], [], {}

    def _change(self, cells):
        self._done.append(self._cells)
        self._undone = []
        self._cells, self._values = cells, {}

    def set(self, cell, value):
        at = address(cell)
        cells = dict(self._cells)
        if value is None:
            cells.pop(at, None)
        elif isinstance(value, str) and value.startswith("="):
            try:
                cells[at] = ("formula", Parser(value[1:]).formula())
            except Bad:
                cells[at] = ("broken", value)
        elif isinstance(value, str) and re.fullmatch(r"-?[0-9]+", value):
            cells[at] = ("value", int(value))
        else:
            cells[at] = ("value", value)
        self._change(cells)

    def raw(self, cell):
        kind, v = self._cells.get(address(cell), ("value", None))
        return "=" + show(v) if kind == "formula" else v

    def undo(self):
        return self._step(self._done, self._undone)

    def redo(self):
        return self._step(self._undone, self._done)

    def _step(self, source, target):
        if not source:
            return False
        target.append(self._cells)
        self._cells, self._values = source.pop(), {}
        return True

    def _move(self, row_of, span_of):
        def one(e):
            row = row_of(e[1])
            return ("ref", row, *e[2:]) if row else REF

        def span(e):
            rows = span_of(e[1][1], e[2][1])
            if not rows:
                return REF
            return ("range", ("ref", rows[0], *e[1][2:]), ("ref", rows[1], *e[2][2:]))

        cells = {}
        for (row, col), (kind, v) in self._cells.items():
            if row_of(row):
                cells[row_of(row), col] = (kind, rewrite(v, one, span) if kind == "formula" else v)
        self._change(cells)

    def insert_rows(self, at, n=1):
        def row_of(r):
            r = r + n if r >= at else r
            return r if r <= ROWS else None

        def span_of(a, b):
            a = row_of(a)
            return a and (a, row_of(b) or ROWS)

        self._move(row_of, span_of)

    def delete_rows(self, at, n=1):
        def row_of(r):
            return r if r < at else r - n if r >= at + n else None

        def span_of(a, b):
            a = a if a < at else max(a, at + n) - n
            b = b if b < at else at - 1 if b < at + n else b - n
            return (a, b) if a <= b else None

        self._move(row_of, span_of)

    def copy(self, src, dst):
        a, b = address(src), address(dst)
        down, right = b[0] - a[0], b[1] - a[1]

        def one(e):
            row, col = e[1] + (0 if e[3] else down), e[2] + (0 if e[4] else right)
            return ("ref", row, col, *e[3:]) if 1 <= row <= ROWS and 1 <= col <= COLS else REF

        def span(e):
            ends = one(e[1]), one(e[2])
            return REF if REF in ends else ordered(*ends)

        cells = dict(self._cells)
        if a not in cells:
            cells.pop(b, None)
        else:
            kind, v = cells[a]
            cells[b] = (kind, rewrite(v, one, span) if kind == "formula" else v)
        self._change(cells)

    # Values. Evaluation is a generator that yields the cells it needs, so a long
    # chain costs no recursion; `_solve` keeps the stack, and finds cycles on it.

    def get(self, cell):
        at = address(cell)
        v = self._solve(at)
        if v is None:
            kind = self._cells.get(at, ("value", None))[0]
            return 0 if kind == "formula" else None
        return str(v) if isinstance(v, Err) else v

    def _solve(self, at):
        done = self._values
        stack, where = [], {}

        def push(a):
            where[a] = len(stack)
            stack.append([a, self._cell(a), None, False])

        if at not in done:
            push(at)
        while stack:
            top = stack[-1]
            try:
                need = top[1].send(top[2])
            except StopIteration as stop:
                a = top[0]
                stack.pop()
                del where[a]
                done[a] = Err("#CYCLE!") if top[3] else stop.value
                if stack:
                    stack[-1][2] = done[a]
                continue
            if need in done:
                top[2] = done[need]
            elif need in where:
                for frame in stack[where[need]:]:
                    frame[3] = True
                top[2] = Err("#CYCLE!")
            else:
                push(need)
                stack[-1][2] = None
        return done[at]

    def _cell(self, at):
        kind, v = self._cells.get(at, ("value", None))
        if kind == "broken":
            return Err("#ERROR!")
        if kind == "value":
            return v
        got = yield from self._tree(v)
        return 0 if got is None else got

    def _tree(self, e):
        kind = e[0]
        if kind in ("num", "str"):
            return e[1]
        if kind == "ref!":
            return Err("#REF!")
        if kind == "ref":
            return (yield (e[1], e[2]))
        if kind == "neg":
            v = yield from self._tree(e[1])
            return v if isinstance(v, Err) else Err("#VALUE!") if isinstance(v, str) else -(v or 0)
        if kind == "bin":
            a = yield from self._tree(e[2])
            b = yield from self._tree(e[3])
            return combine(e[1], a, b)
        name, args = e[1], e[2]
        if name not in ARITY:
            return Err("#NAME?")
        if name in ("SUM", "MIN", "MAX", "COUNT"):
            return (yield from self._many(name, args))
        v = yield from self._tree(args[0])
        if name == "IFERROR":
            return (yield from self._tree(args[1])) if isinstance(v, Err) else v
        if isinstance(v, Err):
            return v
        if name == "LEN":
            return len("" if v is None else str(v))
        if isinstance(v, str):
            return Err("#VALUE!")
        if name == "ABS":
            return abs(v or 0)
        return (yield from self._tree(args[1] if v else args[2]))

    def _many(self, name, args):
        numbers = []
        for a in args:
            if a[0] == "range":
                for row in range(a[1][1], a[2][1] + 1):
                    for col in range(a[1][2], a[2][2] + 1):
                        v = yield (row, col)
                        if isinstance(v, Err):
                            return v
                        if isinstance(v, int):
                            numbers.append(v)
                continue
            v = yield from self._tree(a)
            if isinstance(v, Err):
                return v
            if isinstance(v, str):
                if name != "COUNT":
                    return Err("#VALUE!")
                continue
            numbers.append(v or 0)
        if name == "COUNT":
            return len(numbers)
        return sum(numbers) if name == "SUM" else (min if name == "MIN" else max)(numbers, default=0)


def combine(op, a, b):
    for v in (a, b):
        if isinstance(v, Err):
            return v
    if op == "&":
        return "".join("" if v is None else str(v) for v in (a, b))
    a, b = (0 if v is None else v for v in (a, b))
    if op in "+-*/":
        if isinstance(a, str) or isinstance(b, str):
            return Err("#VALUE!")
        if op == "/":
            return a // b if b else Err("#DIV/0!")
        return a + b if op == "+" else a - b if op == "-" else a * b
    if isinstance(a, str) != isinstance(b, str):
        return Err("#VALUE!")
    return int({"=": a == b, "<>": a != b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op])
'''

SHEET = Task(
    id="sheet",
    files={"SPEC.md": _SHEET_SPEC, "sheet/__init__.py": '"""See SPEC.md."""\n',
           "tests/test_sheet.py": _SHEET_VISIBLE, "conftest.py": ""},
    parts=(_ASK,),
    hidden={"tests_hidden/test_sheet_hidden.py": _SHEET_HIDDEN},
    solution={"sheet/__init__.py": _SHEET_SOLUTION},
)

HARD: tuple[Task, ...] = (RX, SQLMINI, SHEET)
