"""
Write the Rappi market-intelligence brief (research edition) from the command line, without Jupyter.

    python run.py                                   # defaults: Gemini Flash-Lite and Llama 3.2 write the brief
    python run.py --models "Claude Haiku 5.5" "DeepSeek V3 (chat)"
    python run.py --fast-model "Claude Haiku 5.5"   # another model for the research step
    python run.py --no-research --days 7 --only-new # the plain brief, no follow-up searches or article reading
    python run.py --check                           # which models are ready, and the estimated cost; no API calls
    python run.py --list-models

Every default lives in rappi_brief.Config; the flags below only override it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import rappi_brief as brief


def parse_args(argv=None):
    d = brief.Config()
    p = argparse.ArgumentParser(description="Rappi market-intelligence brief, research edition",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--models", nargs="+", default=d.models, metavar="LABEL",
                   help="models that write a brief (labels from --list-models)")

    news = p.add_argument_group("news")
    news.add_argument("--days", type=int, default=d.max_age_days, help="how many days of news")
    news.add_argument("--max-per-source", type=int, default=d.max_per_source,
                      help="most stories kept from each source (default: no cap)")
    news.add_argument("--only-new", action="store_true", help="only stories not seen in earlier runs")
    news.add_argument("--compact-items", type=int, default=d.compact_items, help="headlines given to local models")

    res = p.add_argument_group("research step")
    res.add_argument("--fast-model", default=d.fast_model, metavar="LABEL",
                     help="cheap model that plans the searches and reads the articles")
    res.add_argument("--queries", type=int, default=d.deep_dive_queries, help="follow-up searches per round (0 = off)")
    res.add_argument("--rounds", type=int, default=d.deep_dive_rounds,
                     help="deep-dive rounds: round 1 from headlines, rounds 2+ on identifiers from the articles")
    res.add_argument("--per-query", type=int, default=d.deep_dive_per_query, help="most stories kept per search")
    res.add_argument("--max-articles", type=int, default=d.max_articles, help="most articles read by the fast model")
    res.add_argument("--no-read", action="store_true", help="don't read the articles with the fast model (raw text)")
    res.add_argument("--no-research", action="store_true", help="no follow-up searches and no article reading")
    res.add_argument("--no-cache", action="store_true", help="fetch pages and ask the fast model again")

    out = p.add_argument_group("output")
    out.add_argument("--structured", action="store_true", help="ask the models for JSON (also saved as .json)")
    out.add_argument("--retries", type=int, default=d.retries, help="extra tries on an empty or failed answer")
    out.add_argument("--out", type=Path, default=d.out_dir, help="folder for the briefs")
    out.add_argument("--no-save", action="store_true", help="don't write anything to disk")
    out.add_argument("--no-docx", action="store_true", help="don't write the Word documents")
    out.add_argument("--print", dest="print_briefs", action="store_true", help="print the briefs in the terminal")
    out.add_argument("--keep-unavailable", action="store_true",
                     help="try chosen models even when their key is missing (they will fail)")
    out.add_argument("-v", "--verbose", action="store_true", help="show the scraper's warnings")

    p.add_argument("--check", action="store_true", help="show which models are ready and the estimated cost, then exit")
    p.add_argument("--list-models", action="store_true", help="list the model labels and exit")
    return p.parse_args(argv)


def config_from(args) -> brief.Config:
    return brief.Config(
        max_age_days=args.days,
        max_per_source=args.max_per_source,
        only_new=args.only_new,
        compact_items=args.compact_items,
        structured=args.structured,
        models=args.models,
        skip_unavailable=not args.keep_unavailable,
        retries=args.retries,
        fast_model=args.fast_model,
        deep_dive_queries=0 if args.no_research else args.queries,
        deep_dive_rounds=args.rounds,
        deep_dive_per_query=args.per_query,
        read_articles=not (args.no_read or args.no_research),
        max_articles=args.max_articles,
        use_cache=not args.no_cache,
        save=not args.no_save,
        save_docx=not args.no_docx,
        out_dir=args.out,
    )


def print_check(cfg: brief.Config):
    table, chosen = brief.model_table(cfg)
    print(table.to_string(), "\n")
    known = [c for c in table.loc[[m.label for m in chosen], "est_cost_usd"] if c == c and c is not None]
    unpriced = len(chosen) - len(known)
    print(f"{len(chosen)} model(s) will run | estimated ~${sum(known):.2f}"
          + (f" (+{unpriced} without a price)" if unpriced else ""))
    if cfg.read_articles or cfg.deep_dive_queries:
        print(brief.research_status(cfg))


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Spanish headlines on a Windows console
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.verbose else logging.ERROR, format="%(levelname)s %(message)s")

    if args.list_models:
        for m in brief.MODELS:
            print(f"{m.label:24} {m.provider:10} {m.model}")
        return 0

    try:
        cfg = config_from(args)
        if args.check:
            print_check(cfg)
            return 0
        run = brief.run_pipeline(cfg)
    except (ValueError, brief.NothingToDo) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print("\n" + run.table.to_string())
    if args.print_briefs:
        for r in run.results:
            if r.brief:
                print(f"\n{'=' * 80}\n# {r.label}\n\n{r.brief}")
    return 0 if any(r.brief for r in run.results) else 1


if __name__ == "__main__":
    sys.exit(main())
