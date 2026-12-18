"""
Rappi brief as a web app (Gradio): pick the models, click a button, read the briefs.
Research edition: it also runs the research step (follow-up searches, articles read into a
claims ledger, identifier searches, original reports vs copies, contradictions; see research.py).

The app has no brief logic of its own: it uses rappi_brief.py (the model catalogue, provider
calls, prompts, research step, scoring), the same module as the notebook and run.py. A change
you make there (a prompt, a model, a price) shows up here the next time the app starts.

Run it:
    python rappi_app.py            # opens in your browser
    python rappi_app.py --share    # also gives a public link for 72 hours (use with care: anyone with it can spend your credits)

Or from a notebook cell (also works in Colab):
    import rappi_app
    rappi_app.build_app().launch()
"""

from __future__ import annotations

import queue
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path

import gradio as gr
import pandas as pd

import rappi_brief as brief

DEFAULTS = brief.Config()
MODEL_BY_LABEL = {m.label: m for m in brief.MODELS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def model_status():
    """Table of every model: ready or not (API key / Ollama), and its estimated cost."""
    local = brief.ollama_models()
    rows = []
    for m in brief.MODELS:
        ready, status = brief.check_model(m, local)
        rows.append({"model": m.label, "ready": "✅" if ready else "❌", "status": status,
                     "provider": m.provider, "est_cost_usd": brief.estimate(m)})
    return pd.DataFrame(rows)


def _default_models():
    """The models in Config.models that are ready to run."""
    local = brief.ollama_models()
    return [label for label in DEFAULTS.models
            if label in MODEL_BY_LABEL and brief.check_model(MODEL_BY_LABEL[label], local)[0]]


def estimate_text(labels):
    if not labels:
        return "No models chosen."
    costs = [brief.estimate(MODEL_BY_LABEL[label]) for label in labels]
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

    cfg = replace(DEFAULTS, models=list(labels), max_age_days=int(max_age_days),
                  max_per_source=int(max_per_source) or None, only_new=bool(only_new), structured=bool(structured),
                  deep_dive_queries=DEFAULTS.deep_dive_queries if deep_dive else 0, read_articles=bool(read_articles),
                  save=bool(save))
    log.append(f"📰 Collecting Rappi news from the last {max_age_days} days, then the research step with "
               f"{cfg.fast_model} (~1-3 min the first time, seconds when cached)...")
    yield update(table=pd.DataFrame(), picker=gr.update(choices=[], value=None), brief="", files=None, state={})
    try:
        run = brief.prepare_run(cfg, log=lambda line: log.append(f"- {line.strip()}"), chosen=chosen)
    except brief.NothingToDo as e:
        log.append(f"\n**{e}** Untick *Only new stories* to brief on all of them." if only_new else f"\n**{e}**")
        yield update()
        return
    log.append(f"✍️ Writing the briefs with {len(chosen)} model(s), as {'JSON' if structured else 'Markdown'}...")
    yield update()

    # compare() runs the models (paid APIs in parallel); on_done reports each one
    # as it finishes, through a queue, so this generator can update the page.
    finished = queue.Queue()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(brief.compare, chosen, run.inputs, max_age_days=cfg.max_age_days,
                             structured=cfg.structured, retries=cfg.retries, on_done=finished.put)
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
        run.results = results = future.result()

    briefs = {r.label: r.brief for r in results if r.brief}
    table = brief.results_table(results).reset_index()
    files = None  # clears the box when nothing was saved
    if save and results:
        folder = brief.save_all(run, log=lambda line: log.append(f"💾 {line}"))
        stamp = f"{date.today():%Y-%m-%d}"
        files = [str(p) for p in sorted(Path(folder).glob(f"*{stamp}*"))]
    log.append("\n**Done.** Pick a brief below to read it." if briefs else "\n**No brief was written.** See the errors above.")
    first = next(iter(briefs), None)
    yield update(table=table, picker=gr.update(choices=list(briefs), value=first),
                 brief=briefs.get(first, ""), files=files, state=briefs)


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------


def build_app():
    with gr.Blocks(title="Rappi market-intelligence brief") as app:
        gr.Markdown(
            "# 🛵 Rappi market-intelligence brief (research edition)\n"
            "Collects the latest Rappi news (Mexican, Colombian and global press, plus Rappi's promotion terms) and has each model you pick "
            "write a brief for leadership, with every point linked to its source. Pick the models, then **Run the brief**."
        )
        with gr.Row():
            with gr.Column(scale=2):
                models = gr.CheckboxGroup(
                    choices=[m.label for m in brief.MODELS], value=_default_models(), label="Models",
                    info="Paid APIs need their key in .env; local models need Ollama running with the model pulled.",
                )
                estimate = gr.Markdown(estimate_text(_default_models()))
            with gr.Column(scale=1):
                days = gr.Slider(1, 30, value=DEFAULTS.max_age_days, step=1, label="Days of news")
                per_source = gr.Slider(0, 50, value=DEFAULTS.max_per_source or 0, step=1, label="Most stories per source (0 = no cap)")
                only_new = gr.Checkbox(value=DEFAULTS.only_new, label="Only new stories (not seen in earlier runs)")
                structured = gr.Checkbox(value=DEFAULTS.structured, label="Structured output (also save JSON)")
                save = gr.Checkbox(value=True, label="Save the briefs to briefs/")
                deep_dive = gr.Checkbox(value=bool(DEFAULTS.deep_dive_queries), label=f"Follow-up searches ({DEFAULTS.deep_dive_queries} per round, {DEFAULTS.deep_dive_rounds} rounds)")
                read_articles = gr.Checkbox(value=DEFAULTS.read_articles, label=f"Read up to {DEFAULTS.max_articles} articles with {DEFAULTS.fast_model}")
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

    parser = argparse.ArgumentParser(description="Rappi market-intelligence brief, as a web app")
    parser.add_argument("--share", action="store_true", help="also create a public link (72 h)")
    parser.add_argument("--port", type=int, default=None, help="port to serve on (default: Gradio's 7860)")
    args = parser.parse_args()
    build_app().launch(inbrowser=True, share=args.share, server_port=args.port)
