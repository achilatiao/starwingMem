"""Offline check of the Graphevidence selector (no network, no model).

Run: python tests/test_graph_selection.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "service"))
import graphev


class _M:
    def __init__(self, idx, sid, text, ts, role="user"):
        self.idx = idx
        self.session_id = sid
        self.ts = ts
        self.role = role
        self.content = text
        self.tokens = max(8, len(text.split()))
        self.pos = 0


class _U:
    pass


class _Cfg:
    graph_head = 64
    graph_lambda_cov = 0.25
    graph_lambda_red = 0.35
    graph_swaps = 2
    graph_max_swaps = 10


msgs = [
    _M(0, "sa", "I moved to Uppsala in March 2022.", 100),
    _M(1, "sa", "That sounds nice, how is Uppsala?", 200, "assistant"),
    _M(2, "sb", "I painted a sunrise last year.", 300),
    _M(3, "sa", "The weather in Uppsala is cold.", 400, "assistant"),
    _M(4, "sb", "My favorite café is called Mellqvist in Stockholm.", 500),
    _M(5, "sc", "My favorite café is called Mellqvist in Stockholm.", 500),
]
u = _U()
u.msgs = msgs
order = [0, 1, 2, 3, 4, 5]

# deterministic and a permutation of the input order
a = graphev.select_order(u, "What is my favorite café?", order, 10, 16000, _Cfg())
b = graphev.select_order(u, "What is my favorite café?", order, 10, 16000, _Cfg())
assert a == b, (a, b)
assert sorted(a) == sorted(order), a

# a query-term-covering candidate outranks a non-covering one when the rank gap is moderate
u2 = _U()
u2.msgs = [_M(i, "sa", f"filler message number {i} about nothing in particular", 100 + i) for i in range(9)]
u2.msgs.append(_M(9, "sb", "My favorite café is called Mellqvist in Stockholm.", 500))
order2 = list(range(10))
order2.remove(9)
order2.insert(6, 9)          # café at rank 6 of 10, fillers elsewhere
promoted = graphev.select_order(u2, "What is my favorite café?", order2, 10, 16000, _Cfg())
assert promoted[0] == 9, promoted

# a near-duplicate of an already selected node is not selected ahead of the rest
u3 = _U()
u3.msgs = [_M(0, "sa", "My favorite café is Mellqvist.", 100),
           _M(1, "sa", "My favorite café is Mellqvist.", 100),
           _M(2, "sb", "I painted a sunrise last year.", 300)]
dup = graphev.select_order(u3, "What is my favorite café?", [0, 1, 2], 10, 16000, _Cfg())
assert dup[0] == 0 and 1 not in dup[:1], dup
assert sorted(dup) == [0, 1, 2], dup

# a tiny budget only bounds the selected portion, never loses candidates
small = graphev.select_order(u, "What is my favorite café?", order, 10, 8, _Cfg())
assert sorted(small) == sorted(order), small
assert len(set(small)) == len(small)

# empty query terms must not crash
assert sorted(graphev.select_order(u, "???", order, 10, 16000, _Cfg())) == sorted(order)

# abstention gate: weak top-1 support keeps the baseline order untouched
class _GateCfg(_Cfg):
    graph_gate = True
    graph_gate_min_s = 0.99


gated = graphev.select_order(u2, "What is my favorite café?", order2, 10, 16000, _GateCfg())
assert gated == order2, gated
assert graphev.select_order(u2, "What is my favorite café?", order2, 10, 16000, _Cfg()) != order2

print("graph evidence selection: deterministic, permutation, head promoted, budget-safe, gate")
