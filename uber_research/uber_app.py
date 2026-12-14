"""
Uber brief as a web app (Gradio): pick the models, click a button, read the briefs.
Research edition: it also runs the research step of the notebook's section 7b
(follow-up searches and articles read by a fast model, see research.py).

The app has no brief logic of its own. It loads it from uber_deep_research.ipynb (the
model catalogue, provider calls, prompts, scoring), so a change you make in the
notebook (a prompt, a model, a price) shows up here the next time the app starts.
Save the notebook first: the app reads the file on disk.

Run it:
    python uber_app.py            # opens in your browser
    python uber_app.py --share    # also gives a public link for 72 hours (use with care: anyone with it can spend your credits)

Or from a notebook cell (also works in Colab, after the notebook's section 0):
    import uber_app
    uber_app.build_app().launch()
"""

from __future__ import annotations

import ast
import json
import queue
import re
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import gradio as gr
import pandas as pd
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "uber_deep_research.ipynb"
BRIEFS_DIR = HERE / "briefs"


# ---------------------------------------------------------------------------
# Load the brief logic from the notebook
# ---------------------------------------------------------------------------


def _load_env():
    """Load the nearest .env: this folder, or the repository's main folder above it."""
    for folder in (HERE, *HERE.parents):
        if (folder / ".env").exists():
            load_dotenv(folder / ".env", override=True)
            return folder / ".env"
    return None


def _is_definition(node):
    """
    Keep imports, functions, classes, asserts and CONSTANT assignments (MODELS,
    SYSTEM_PROMPT, _CALLERS, ...). Leave out everything that *does* something:
    the cells that collect news, call the models, print or save
    (`result = collect(...)`, `for m in MODELS: ...`, `display(...)`).
    """
    if isinstance(node, ast.Import) and any(a.name == "uber_app" for a in node.names):
        return False  # the notebook's last section imports this app: don't load it twice
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assert)):
        return True
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign):
        targets = [node.target]
    else:
        return False
    names = [t.id for t in targets if isinstance(t, ast.Name)]
    return len(names) == len(targets) and all(n[0].isupper() or n[0] == "_" for n in names)


def load_notebook(path=NOTEBOOK):
    """Run the definition parts of the notebook's code cells; return them as a module."""
    module = types.ModuleType("uber_brief_nb")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module  # dataclasses and pydantic look classes up here
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))       # for `from uber_scraper import ...`
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = re.sub(r"^\s*[%!].*$", "", "".join(cell["source"]), flags=re.MULTILINE)  # drop magics
        tree = ast.parse(source)
        tree.body = [node for node in tree.body if _is_definition(node)]
        exec(compile(tree, path.name, "exec"), module.__dict__)
    return module


_load_env()
nb = load_notebook()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

MODEL_BY_LABEL = {m.label: m for m in nb.MODELS}


def model_status():
    """Table of every model: ready or not (API key / Ollama), and its estimated cost."""
    local = nb.ollama_models()
    rows = []
    for m in nb.MODELS:
        ready, status = nb.check_model(m, local)
        rows.append({"model": m.label, "ready": "✅" if ready else "❌", "status": status,
                     "provider": m.provider, "est_cost_usd": _estimate(m)})
    return pd.DataFrame(rows)


def _estimate(m):
    if m.price_in is None or m.price_out is None:
        return None
    tokens_in, tokens_out = nb.EST_TOKENS[m.digest]
    return round((tokens_in * m.price_in + tokens_out * m.price_out) / 1e6, 4)


def _default_models():
    """The models switched on in the notebook's section 3 that are ready to run."""
    local = nb.ollama_models()
    return [label for label, on in nb.USE_MODELS.items()
            if on and label in MODEL_BY_LABEL and nb.check_model(MODEL_BY_LABEL[label], local)[0]]


def estimate_text(labels):
    if not labels:
        return "No models chosen."
    costs = [_estimate(MODEL_BY_LABEL[label]) for label in labels]
    known = sum(c for c in costs if c is not None)
    unknown = sum(c is None for c in costs)
    return (f"**{len(labels)} model(s)** · estimated cost **~${known:.2f}**"
            + (f" (+{unknown} without a price)" if unknown else ""))


# ---------------------------------------------------------------------------
# The run: a generator, so the page updates as each step finishes
# ---------------------------------------------------------------------------


def run_brief(labels, max_age_days, max_per_source, only_new, structured, save, deep_dive=True, read_articles=True):
    """
    Yields (log, table, brief picker, brief, files, briefs state) after every
    step, the same streaming pattern as yielding partial text in a chat app.
    """
    if not labels:
        raise gr.Error("Choose at least one model.")
    chosen = [MODEL_BY_LABEL[label] for label in labels]
    log = []

    keep = object()  # "leave this output as it is"

    def update(table=keep, picker=keep, brief=keep, files=keep, state=keep):
        values = (table, picker, brief, files, state)
        return ("\n".join(log), *(gr.skip() if v is keep else v for v in values))

    log.append(f"📰 Collecting Uber news from the last {max_age_days} days...")
    yield update(table=pd.DataFrame(), picker=gr.update(choices=[], value=None), brief="", files=None, state={})
    result = nb.collect(max_age_days=int(max_age_days), max_per_source=int(max_per_source) or None)
    items = result.new_items if only_new else result.items
    log.append(f"- {len(result.items)} unique stories, {len(result.new_items)} new"
               + (f" · {len(result.errors)} source(s) failed" if result.errors else ""))
    if not items:
        log.append("\n**No new Uber stories since the last run.** Untick *Only new stories* to brief on all of them.")
        yield update()
        return

    digests = {m.digest for m in chosen}
    research_stats = None
    if deep_dive or (read_articles and "full" in digests):
        log.append(f"🔎 Research step with {nb.FAST_MODEL}: follow-up searches and article reading "
                   "(~1-3 min the first time, seconds when cached)...")
        yield update()
        items, research_stats = nb.research_step(
            items, digests, max_age_days=int(max_age_days), log=lambda line: log.append(f"- {line.strip()}"),
            queries=nb.DEEP_DIVE_QUERIES if deep_dive else 0, read_articles=bool(read_articles))
        yield update()
    if "full" in digests and not (read_articles and research_stats and research_stats["read"]):
        log.append(f"📄 Downloading article text for the paid models, {nb.MAX_ARTICLES} Google News stories included (~1 min)...")
        yield update()
        found = nb.add_article_contents(items, max_gnews=nb.MAX_ARTICLES, rank=nb._priority)
        log.append(f"- Google News links: {found['gnews_resolved']} resolved, {found['gnews_failed']} not")
    inputs = nb.prepare_inputs(items, digests, compact_items=nb.COMPACT_ITEMS)
    sizes = " · ".join(f"{name} digest ~{len(text) // 4:,} tokens" for name, (text, _) in inputs.items())
    log.append(f"- {sizes}")
    log.append(f"✍️ Writing the briefs with {len(chosen)} model(s), as {'JSON' if structured else 'Markdown'}...")
    yield update()

    # compare() runs the models (paid APIs in parallel); on_done reports each one
    # as it finishes, through a queue, so this generator can update the page.
    finished = queue.Queue()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(nb.compare, chosen, inputs, max_age_days=int(max_age_days),
                             structured=bool(structured), on_done=finished.put)
        done = 0
        while done < len(chosen):
            try:
                r = finished.get(timeout=1)
            except queue.Empty:
                if future.done():  # compare() itself failed
                    break
                continue
            done += 1
            outcome = f"❌ {r.error}" if r.error else "✅"
            log.append(f"- **{r.label}** · {r.seconds:.0f} s · {outcome}")
            yield update()
        results = future.result()

    briefs = {r.label: r.brief for r in results if r.brief}
    table = nb.results_table(results).reset_index()
    files = None  # clears the box when nothing was saved
    if save and results:
        folder = nb.save_results(results, BRIEFS_DIR, inputs=inputs, research_stats=research_stats)
        stamp = f"{date.today():%Y-%m-%d}"
        files = [str(p) for p in sorted(Path(folder).glob(f"*{stamp}*"))]
        log.append(f"💾 Saved to `{Path(folder).resolve()}`")
    log.append("\n**Done.** Pick a brief below to read it." if briefs else "\n**No brief was written.** See the errors above.")
    first = next(iter(briefs), None)
    yield update(table=table, picker=gr.update(choices=list(briefs), value=first),
                 brief=briefs.get(first, ""), files=files, state=briefs)


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------


def build_app():
    with gr.Blocks(title="Uber market-intelligence brief") as app:
        gr.Markdown(
            "# 🚗 Uber market-intelligence brief (research edition)\n"
            "Collects the latest Uber news (Mexican and global press, Uber's newsroom) and has each model you pick "
            "write a brief for leadership, with every point linked to its source. Pick the models, then **Run the brief**."
        )
        with gr.Row():
            with gr.Column(scale=2):
                models = gr.CheckboxGroup(
                    choices=[m.label for m in nb.MODELS], value=_default_models(), label="Models",
                    info="Paid APIs need their key in .env; local models need Ollama running with the model pulled.",
                )
                estimate = gr.Markdown(estimate_text(_default_models()))
            with gr.Column(scale=1):
                days = gr.Slider(1, 30, value=nb.MAX_AGE_DAYS, step=1, label="Days of news")
                per_source = gr.Slider(0, 50, value=nb.MAX_PER_SOURCE or 0, step=1, label="Most stories per source (0 = no cap)")
                only_new = gr.Checkbox(value=nb.ONLY_NEW, label="Only new stories (not seen in earlier runs)")
                structured = gr.Checkbox(value=nb.STRUCTURED_OUTPUT, label="Structured output (also save JSON)")
                save = gr.Checkbox(value=True, label="Save the briefs to briefs/")
                deep_dive = gr.Checkbox(value=bool(nb.DEEP_DIVE_QUERIES), label=f"Follow-up searches ({nb.DEEP_DIVE_QUERIES} per round)")
                read_articles = gr.Checkbox(value=nb.READ_ARTICLES, label=f"Read up to {nb.MAX_ARTICLES} articles with {nb.FAST_MODEL}")
        run = gr.Button("▶ Run the brief", variant="primary", size="lg")

        with gr.Accordion("Model status (API keys and Ollama)", open=False):
            status = gr.Dataframe(value=model_status, interactive=False)
            refresh = gr.Button("Refresh status", size="sm")

        progress = gr.Markdown()
        table = gr.Dataframe(label="Comparison (best cited first)", interactive=False, wrap=True)
        picker = gr.Dropdown(label="Read the brief from", choices=[], interactive=True)
        brief = gr.Markdown()
        files = gr.File(label="Saved files", file_count="multiple", interactive=False)
        briefs = gr.State({})

        models.change(estimate_text, inputs=models, outputs=estimate)
        refresh.click(model_status, outputs=status)
        picker.change(lambda label, b: b.get(label, ""), inputs=[picker, briefs], outputs=brief)
        run.click(
            run_brief,
            inputs=[models, days, per_source, only_new, structured, save, deep_dive, read_articles],
            outputs=[progress, table, picker, brief, files, briefs],
        )
    return app


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Uber market-intelligence brief, as a web app")
    parser.add_argument("--share", action="store_true", help="also create a public link (72 h)")
    parser.add_argument("--port", type=int, default=None, help="port to serve on (default: Gradio's 7860)")
    args = parser.parse_args()
    build_app().launch(inbrowser=True, share=args.share, server_port=args.port)
