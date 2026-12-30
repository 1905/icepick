#!/usr/bin/env python3
"""Check the verdicts and the flags of prefill_ab.py without an engine."""
import contextlib
import io

import prefill_ab as ab

TOP = [[1, -0.1], [2, -2.5]]


def rows(change=None, top=TOP):
    out = []
    for engine, rnd, first in (("main", 1, True), ("branch", 1, True), ("branch", 2, False), ("main", 2, True), ("main", 3, False), ("branch", 3, True)):
        out.append({"engine": engine, "round": rnd, "n": 1000, "prompt_ms": 100.0, "token": 1, "top": top})
        out.append({"engine": engine, "round": rnd, "first": first, "gen_ms": 1000.0, "gen_n": 200, "draft_n": 9, "draft_n_accepted": 5, "text": "a"})
        if engine == "branch" and change:
            change(out[-2], out[-1])
    return out


def verdict(r, same_flags=True):
    with contextlib.redirect_stdout(io.StringIO()) as text:
        same, compared = ab.report(r, [1000], same_flags)
    return same, compared, text.getvalue()


assert verdict(rows())[:2] == (True, True)
assert verdict(rows(lambda p, g: p.update(token=2)))[0] is False
assert verdict(rows(lambda p, g: p.update(top=[[1, -0.1], [2, -2.4]])))[0] is False
assert verdict(rows(lambda p, g: p.update(top=[[1, -0.1], [3, -2.5]])))[0] is False
assert verdict(rows(lambda p, g: g.update(text="b")))[0] is False
assert verdict(rows(lambda p, g: g.update(draft_n=8)))[0] is False
# missing lists are not equal lists, on both sides or on one
for r in (rows(top=None), rows(lambda p, g: p.update(top=None))):
    same, compared, text = verdict(r)
    assert same and not compared and "INCOMPLETE" in text
assert verdict(rows(lambda p, g: p.update(token=2), top=None))[0] is False
# other flags: text and drafts do not decide, the first token does
assert verdict(rows(lambda p, g: g.update(text="b", draft_n=8)), False)[:2] == (True, True)
assert verdict(rows(lambda p, g: p.update(token=2)), False)[0] is False

flags = ab.with_flags(ab.FLAGS, "--spec-draft-n-max 4 --spec-draft-n-base 2".split())
assert flags.count("--spec-draft-n-max") == 1 and flags[flags.index("--spec-draft-n-max") + 1] == "4"
assert flags[-2:] == ["--spec-draft-n-base", "2"] and len(flags) == len(ab.FLAGS) + 2
assert ab.with_flags(ab.FLAGS, []) == ab.FLAGS
print("ok")
