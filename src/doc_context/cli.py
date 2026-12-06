"""`doc-context` command line: build a collection and inspect it."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from loguru import logger
from rich.console import Console
from rich.markup import escape
from rich.table import Table

_console = Console()


def _setup_logging(level: str) -> None:
    logger.remove()
    logger.add(sys.stderr, level=level, format="{time:HH:mm:ss} | {level: <8} | {message}")


def _collect_pdfs(paths: list[Path]) -> list[Path]:
    pdfs: list[Path] = []
    for p in paths:
        if p.is_dir():
            pdfs.extend(sorted(x for x in p.rglob("*") if x.suffix.lower() == ".pdf"))
        elif p.suffix.lower() == ".pdf":
            pdfs.append(p)
    return pdfs


def _cmd_build(args: argparse.Namespace) -> int:
    from doc_context.build import build
    from doc_context.core.config import settings
    from doc_context.indexing.llm.factory import get_default_client

    pdfs = _collect_pdfs(args.inputs)
    if not pdfs:
        _console.print("[red]No PDF found.[/red]")
        return 1
    collection = args.collection or settings.collection_dir
    llm = get_default_client(settings)

    def progress(name: str, status: str) -> None:
        _console.print(f"  {status:<9} {name}")

    _console.print(f"Indexing {len(pdfs)} PDF(s) into [bold]{collection}[/bold] with {llm.model}")
    report, stats = asyncio.run(
        build(
            pdfs,
            collection,
            llm=llm,
            settings=settings,
            force=args.force,
            prune=args.prune,
            graph=not args.no_graph,
            llm_relations=True if args.llm_relations else None,
            on_progress=progress,
        )
    )
    _console.print(
        f"indexed={len(report.indexed)} skipped={len(report.skipped)} failed={len(report.failed)} "
        f"removed={len(report.removed)}"
    )
    for doc_id, err in report.failed.items():
        _console.print(f"[red]  {doc_id}: {err}[/red]")
    _console.print(stats)
    return 1 if report.failed else 0


def _cmd_derive(args: argparse.Namespace) -> int:
    from doc_context.build import derive
    from doc_context.collection.store import CollectionStore
    from doc_context.core.config import settings

    llm = None
    if args.llm_relations:
        from doc_context.indexing.llm.factory import get_default_client

        llm = get_default_client(settings)
    store = CollectionStore(args.collection or settings.collection_dir)
    stats = asyncio.run(
        derive(
            store,
            settings=settings,
            graph=not args.no_graph,
            llm=llm,
            llm_relations=True if args.llm_relations else None,
        )
    )
    _console.print(stats)
    return 0


def _open(args: argparse.Namespace):  # noqa: ANN202
    from doc_context.context import DocContext
    from doc_context.core.config import settings

    return DocContext(args.collection or settings.collection_dir)


def _cmd_info(args: argparse.Namespace) -> int:
    ctx = _open(args)
    table = Table("doc_id", "title", "pages", "sections", "VLM pages")
    for d in ctx.documents():
        table.add_row(
            d.doc_id,
            d.title,
            str(d.page_count),
            str(len(ctx.sections(d.doc_id))),
            str(len(d.transcribed_pages)),
        )
    _console.print(table)
    _console.print(ctx.stats())
    return 0


def _cmd_outline(args: argparse.Namespace) -> int:
    ctx = _open(args)
    print(ctx.outline_text(args.doc_id, max_depth=args.depth, summaries=args.summaries))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    ctx = _open(args)
    for h in ctx.search(args.query, k=args.k):
        line = f"{h.score:6.2f} [{h.section.id}] {h.section.path} (p.{h.section.pages})"
        _console.print(escape(line), style="bold")
        _console.print(escape(f"        {h.snippet}"))
    return 0


def _cmd_section(args: argparse.Namespace) -> int:
    ctx = _open(args)
    print(ctx.format_sections([args.section_id], text="own", max_chars=args.max_chars, terms=15))
    return 0


def _cmd_gap(args: argparse.Namespace) -> int:
    ctx = _open(args)
    print(
        json.dumps(ctx.term_gap(args.query, args.section_ids).model_dump(), ensure_ascii=False, indent=2)
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="doc-context", description=__doc__)
    parser.add_argument("--collection", type=Path, help="collection directory (default: settings)")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build", help="index PDFs (incremental) and build sections, vocab, graph")
    p.add_argument("inputs", nargs="+", type=Path, help="PDF files or directories")
    p.add_argument("--force", action="store_true", help="re-index already indexed documents")
    p.add_argument("--prune", action="store_true", help="drop documents not in the inputs")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--llm-relations", action="store_true", help="type candidate links with the LLM")
    p.set_defaults(func=_cmd_build)

    p = sub.add_parser("derive", help="rebuild sections, vocab and graph without re-indexing")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--llm-relations", action="store_true")
    p.set_defaults(func=_cmd_derive)

    sub.add_parser("info", help="documents and graph statistics").set_defaults(func=_cmd_info)

    p = sub.add_parser("outline", help="print a document outline")
    p.add_argument("doc_id")
    p.add_argument("--depth", type=int)
    p.add_argument("--summaries", action="store_true")
    p.set_defaults(func=_cmd_outline)

    p = sub.add_parser("search", help="BM25 search over sections")
    p.add_argument("query")
    p.add_argument("-k", type=int, default=10)
    p.set_defaults(func=_cmd_search)

    p = sub.add_parser("section", help="show a section as injected in prompts")
    p.add_argument("section_id")
    p.add_argument("--max-chars", type=int, default=2000)
    p.set_defaults(func=_cmd_section)

    p = sub.add_parser("gap", help="vocabulary gap between a query and target sections")
    p.add_argument("query")
    p.add_argument("section_ids", nargs="+")
    p.set_defaults(func=_cmd_gap)

    args = parser.parse_args(argv)
    _setup_logging(args.log_level)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
