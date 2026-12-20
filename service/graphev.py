"""GraphMemix-inspired evidence selection for starwingMem's text path.

Deterministic, no LLM, no extra model: it only reorders (and softly filters) the
ranked candidate head produced by rank_messages, before pack() spends the
16k-token budget.

The three mechanisms borrowed from GraphMemix:

1. bounded candidate graph: the head of the fused ranking is the node set; the
   edges we can derive cheaply (same-session adjacency, shared query terms,
   temporal proximity) are used as an anchor bonus, never required.
2. separated verification: a node's *direct support* s(u) (rank + query-term
   overlap + type match) is computed first; an *incremental value* g(u|A)
   (new query terms it covers beyond the already selected set) minus a
   redundancy penalty against the selected set is computed second.
3. budget selection: greedy by gain/token cost followed by bounded 1-swap local
   search, under the same token budget and top_k as the baseline packer.

If anything raises, the caller keeps the baseline order (see search_user).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_CJK = re.compile(r"[\u4e00-\u9fff]")
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b", re.IGNORECASE)
_COUNT_Q = re.compile(r"\bhow\s+(?:many|much|often|long)\b|\btotal\s+number\b|\bthe\s+number\s+of\b", re.IGNORECASE)

_STOP = set("""a an the is are was were be been being do does did doing have has had having i you he she it we they
me him her us them my your his its our their this that these those what which who whom when where why how and or but
if then than so of in on at to for with about into over after before from by as not no nor too very can could should
would may might will just also there here any all some more most other such only own same please tell me""".split())
_STOP_Q = _STOP | {"did", "does", "do", "was", "were", "has", "had", "whats", "what's", "happen", "happened"}


def terms(text: str, stop: set[str] | None = None) -> set[str]:
    """Lowercased word tokens (length > 1) plus CJK unigrams, minus stopwords."""
    stop = _STOP if stop is None else stop
    head = text[:4000]
    out = {w for w in _WORD.findall(head.lower()) if len(w) > 1 and w not in stop}
    out.update(_CJK.findall(head))
    return out


def query_terms(query: str) -> set[str]:
    return terms(query, _STOP_Q)


@dataclass
class Node:
    idx: int
    rank: int
    s: float            # direct support, 0..1
    terms: set[str]
    tokens: int
    session_id: str


def _direct_support(msg, query: str, query_t: set[str], rank_pos: int, rank_len: int, is_count: bool,
                    w_rank: float = 0.40, w_ov: float = 0.40, w_type: float = 0.20) -> tuple[float, set[str]]:
    rank_norm = 1.0 - (rank_pos / (rank_len - 1)) if rank_len > 1 else 1.0
    m_terms = terms(str(msg.content))
    if not query_t:
        return max(0.0, w_rank * rank_norm), m_terms
    q_hit = m_terms & query_t
    overlap = len(q_hit) / len(query_t)
    type_match = 0.0
    if is_count and _NUMBER.search(str(msg.content)):
        type_match = 1.0
    s = w_rank * rank_norm + w_ov * overlap + w_type * type_match
    return s, m_terms


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _objective(sel: list[Node], s_map: dict[int, float], lam_cov: float, lam_red: float, qn: int) -> float:
    if not sel:
        return 0.0
    base = sum(s_map[n.idx] for n in sel)
    covered: set[str] = set()
    for n in sel:
        covered |= (n.terms & _CUR_Q)
    cov = len(covered) / qn if qn else 0.0
    red = 0.0
    for i, n in enumerate(sel):
        best = 0.0
        for j, m in enumerate(sel):
            if i != j:
                best = max(best, _jaccard(n.terms, m.terms))
        red += best
    red /= len(sel)
    return base + lam_cov * cov - lam_red * red


# set by select_order for _objective (kept module-local to stay stateless per call)
_CUR_Q: set[str] = set()


def select_order(user, query: str, order: list[int], top_k: int, budget: int, cfg, trace: dict | None = None) -> list[int]:
    """Return a new order whose head is the graph-selected evidence set.

    If `trace` is a dict, fills it with the candidate features and selection for offline calibration
    (no effect on the returned order).
    """
    global _CUR_Q
    head_len = max(1, min(len(order), int(getattr(cfg, "graph_head", 64))))
    head = order[:head_len]
    tail = order[head_len:]
    q_t = query_terms(query)
    _CUR_Q = q_t
    qn = max(1, len(q_t))
    is_count = bool(_COUNT_Q.search(query))
    w_rank = float(getattr(cfg, "graph_w_rank", 0.40))
    w_ov = float(getattr(cfg, "graph_w_overlap", 0.40))
    w_type = float(getattr(cfg, "graph_w_type", 0.20))
    gate_on = bool(getattr(cfg, "graph_gate", False))
    gate_min_s = float(getattr(cfg, "graph_gate_min_s", 0.62))

    nodes: list[Node] = []
    trace_nodes: list[dict] = []
    for pos, i in enumerate(head):
        m = user.msgs[i]
        s, m_terms = _direct_support(m, query, q_t, pos, head_len, is_count, w_rank, w_ov, w_type)
        nodes.append(Node(idx=i, rank=pos, s=s, terms=m_terms, tokens=max(32, int(m.tokens)), session_id=str(m.session_id)))
        if trace is not None:
            q_hit = m_terms & q_t
            rank_norm = 1.0 - (pos / (head_len - 1)) if head_len > 1 else 1.0
            overlap = (len(q_hit) / len(q_t)) if q_t else 0.0
            type_match = 1.0 if (is_count and _NUMBER.search(str(m.content))) else 0.0
            trace_nodes.append({
                "i": int(i),
                "sid": str(m.session_id),
                "pos": int(getattr(m, "pos", -1)),
                "rank": pos,
                "rank_norm": round(rank_norm, 6),
                "overlap": round(overlap, 6),
                "type_match": type_match,
                "s": round(s, 6),
                "tokens": int(m.tokens),
                "ts": m.ts,
                "role": m.role,
            })

    # abstention gate: if even the best-ranked candidate has weak direct support, keep the baseline order
    if gate_on and nodes and nodes[0].s < gate_min_s:
        if trace is not None:
            trace["candidates"] = trace_nodes
            trace["selected"] = []
            trace["gate"] = "off"
            trace["head_len"] = head_len
            trace["is_count"] = bool(is_count)
            trace["n_query_terms"] = len(q_t)
        return order

    budget = max(0, int(budget))
    max_items = max(1, int(top_k))
    lam_cov = float(getattr(cfg, "graph_lambda_cov", 0.25))
    lam_red = float(getattr(cfg, "graph_lambda_red", 0.35))

    # --- greedy: pick by (s + new-coverage - redundancy) / token cost ---
    selected: list[Node] = []
    covered: set[str] = set()
    selected_ids: set[int] = set()
    remaining = list(nodes)
    used = 0
    while remaining and len(selected) < max_items:
        best = None
        best_value = -1.0
        for n in remaining:
            cost = n.tokens
            if used + cost > budget:
                continue
            q_hit = n.terms & q_t
            new_cov = len(q_hit - covered) / qn
            red = 0.0
            if selected:
                red = max(_jaccard(n.terms, m.terms) for m in selected)
            gain = n.s + lam_cov * new_cov - lam_red * red
            value = gain / (cost + 8.0)
            if value > best_value:
                best_value = value
                best = n
        if best is None or best_value <= 0.0:
            break
        selected.append(best)
        selected_ids.add(best.idx)
        covered |= (best.terms & q_t)
        used += best.tokens
        remaining.remove(best)

    # --- bounded 1-swap local search ---
    s_map = {n.idx: n.s for n in nodes}
    node_by_idx = {n.idx: n for n in nodes}
    rounds = max(0, int(getattr(cfg, "graph_swaps", 2)))
    max_swaps = max(0, int(getattr(cfg, "graph_max_swaps", 10)))
    swaps_done = 0
    current = _objective(selected, s_map, lam_cov, lam_red, qn)
    while rounds > 0 and swaps_done < max_swaps:
        rounds -= 1
        improved = False
        outside = [n for n in nodes if n.idx not in {x.idx for x in selected}]
        for out_node in list(outside):
            for pos, in_node in enumerate(list(selected)):
                cand = [n for n in selected if n.idx != in_node.idx] + [out_node]
                cost = sum(n.tokens for n in cand)
                if cost > budget or len(cand) > max_items:
                    continue
                val = _objective(cand, s_map, lam_cov, lam_red, qn)
                if val > current + 1e-9:
                    selected = cand
                    current = val
                    swaps_done += 1
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    chosen = [n.idx for n in sorted(selected, key=lambda n: (-n.s, node_by_idx[n.idx].rank))]
    rest = [i for i in head if i not in set(chosen)]
    if trace is not None:
        trace["candidates"] = trace_nodes
        trace["selected"] = [int(x) for x in chosen]
        trace["head_len"] = head_len
        trace["is_count"] = bool(is_count)
        trace["n_query_terms"] = len(q_t)
        trace["gate"] = "on" if gate_on else "off_disabled"
    return chosen + rest + tail
