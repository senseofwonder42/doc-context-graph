"""Flatten PageIndex trees into sections with stable ids and best-effort text."""

from __future__ import annotations

import bisect
import hashlib
import re
import unicodedata
from typing import Any

from doc_context.models import Section
from doc_context.text import normalize, words


def _as_int(value: Any, default: int) -> int:  # noqa: ANN401
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def stable_section_id(doc_id: str, title: str, start: int, end: int, level: int, taken: set[str]) -> str:
    """Id derived from content (doc, title, pages, depth), not from tree position.

    Re-indexing a document that yields the same section keeps the same id, so rules and
    annotations of the diagnostic tool referencing it stay valid.
    """
    digest = hashlib.sha1(f"{normalize(title)}|{start}|{end}|{level}".encode()).hexdigest()[:8]
    base = f"{doc_id}:{digest}"
    sid, n = base, 2
    while sid in taken:
        sid, n = f"{base}-{n}", n + 1
    taken.add(sid)
    return sid


def _fold(text: str) -> tuple[str, list[int]]:
    """Lowercase, accent-free, ligature-expanded copy of `text` + map to original offsets."""
    out: list[str] = []
    mapping: list[int] = []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize("NFKD", ch):
            if unicodedata.combining(c):
                continue
            out.append(c.lower())
            mapping.append(i)
    mapping.append(len(text))
    return "".join(out), mapping


def _title_regexes(title: str) -> list[re.Pattern[str]]:
    """Heading at line start (optionally numbered) first, then anywhere."""
    toks = words(_fold(title)[0])[:8]
    if not toks:
        return []
    body = r"\W*".join(re.escape(t) for t in toks)
    return [
        re.compile(r"(?m)^[ \t]*(?:[\divxlc]+(?:\.\d+)*[.)]?[ \t]*)?" + body),
        re.compile(body),
    ]


def flatten_structure(
    doc_id: str,
    structure: list[dict[str, Any]],
    pages: list[str],
) -> list[Section]:
    """Turn a PageIndex tree into pre-ordered `Section`s with text slices.

    Text slicing: a section starts where its title is found on its start page (fallback:
    beginning of the page) and ends where the next non-descendant section starts (fallback:
    end of its end page). `own_text` stops at the first child.
    """
    n_pages = len(pages)
    offsets: list[int] = []
    pos = 0
    for p in pages:
        offsets.append(pos)
        pos += len(p) + 1
    full = "\n".join(pages)
    folded, fmap = _fold(full)
    # inverse map: original offset -> first folded offset
    inv = [0] * (len(full) + 1)
    j = 0
    for i in range(len(full) + 1):
        while j < len(fmap) - 1 and fmap[j] < i:
            j += 1
        inv[i] = j

    def page_start(page: int) -> int:
        return offsets[min(max(page, 1), n_pages) - 1] if n_pages else 0

    def page_end(page: int) -> int:
        idx = min(max(page, 1), n_pages) - 1
        return offsets[idx] + len(pages[idx]) if n_pages else 0

    sections: list[Section] = []
    taken: set[str] = set()
    subtree_end: dict[str, int] = {}  # section id -> order of last descendant

    def visit(node: dict[str, Any], level: int, parent: Section | None, path: list[str]) -> None:
        title = str(node.get("title", "")).strip() or "(untitled)"
        start = _as_int(node.get("start_index"), parent.start_page if parent else 1)
        end = max(start, _as_int(node.get("end_index"), start))
        sid = stable_section_id(doc_id, title, start, end, level, taken)
        sec = Section(
            id=sid,
            doc_id=doc_id,
            node_id=node.get("node_id"),
            title=title,
            level=level,
            parent_id=parent.id if parent else None,
            path=[*path, title],
            start_page=start,
            end_page=end,
            order=len(sections),
            summary=node.get("summary") or node.get("prefix_summary"),
        )
        sections.append(sec)
        if parent:
            parent.children.append(sid)
        for child in node.get("nodes", []) or []:
            visit(child, level + 1, sec, sec.path)
        subtree_end[sid] = len(sections) - 1

    for root in structure:
        visit(root, 0, None, [])

    if not n_pages:
        return sections

    # 1) start offsets, monotonic in pre-order. PageIndex page numbers can be off by one,
    #    so a line-start heading is searched from the previous page to the next one;
    #    a loose (anywhere) match is only accepted on the announced start page.
    starts: list[int] = []
    cursor = 0
    for sec in sections:
        default = max(page_start(sec.start_page), cursor)
        windows = [
            (max(page_start(sec.start_page - 1), cursor), page_end(min(sec.start_page + 1, n_pages))),
            (default, page_end(sec.start_page)),
        ]
        found = None
        for rx, (lo, hi) in zip(_title_regexes(sec.title), windows, strict=False):
            if lo >= hi:
                continue
            m = rx.search(folded, inv[lo], inv[hi])
            if m:
                k = m.start()
                while k < m.end() and folded[k].isspace():
                    k += 1
                found = fmap[k]
                break
        start_off = found if found is not None else default
        if found is not None:
            # trust the detected heading over PageIndex's page number
            real_page = bisect.bisect_right(offsets, found)
            if real_page != sec.start_page:
                sec.start_page = real_page
                sec.end_page = max(sec.end_page, real_page)
        starts.append(start_off)
        cursor = start_off

    # 2) end offsets
    for i, sec in enumerate(sections):
        hard_end = page_end(sec.end_page)
        nxt = subtree_end[sec.id] + 1
        end_off = hard_end
        if nxt < len(sections) and starts[i] < starts[nxt] <= hard_end:
            end_off = starts[nxt]
        sec.text = full[starts[i] : max(end_off, starts[i])].strip()
        own_end = end_off
        if sec.children and i + 1 < len(sections) and starts[i] < starts[i + 1] <= end_off:
            own_end = starts[i + 1]
        sec.own_text = full[starts[i] : max(own_end, starts[i])].strip()
    return sections
