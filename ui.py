"""Model FOMO: Gradio UI.

A separate frontend that talks to the FastAPI backend only through its HTTP API
(API_URL), so the two can run, scale and deploy independently.

    API_URL=http://localhost:8080 python ui.py      # or ./run.sh to start both

Flow: pick models → POST /api/compare/stream (Server-Sent Events) → each answer fills
one of 6 slots as it arrives → analysis (scores, recommendation, cost) → combined
answer. Votes go to /api/vote; the leaderboard comes from /api/leaderboard.
"""

import html
import json
import os
import random
import time

import gradio as gr
import httpx

API_URL = os.getenv("API_URL", "http://localhost:8080").rstrip("/")
SLOTS = 6   # the backend allows at most MAX_MODELS (6) models per comparison
PRIORITY = {"cost": "Lowest cost", "speed": "Fastest", "balanced": "Balanced"}   # second criterion after quality
CUT_OFF = ("The model was still writing when it reached the length limit this app sets for each answer, "
           "so the end is missing. Rare with the current limits; a very long request can still reach it.")


# ---------- talking to the backend ----------

def get_catalog(wait_s: float = 30) -> dict:
    """GET /api/models, retrying while the backend starts up."""
    deadline = time.time() + wait_s
    while True:
        try:
            r = httpx.get(f"{API_URL}/api/models", timeout=30)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError:
            if time.time() > deadline:
                raise
            time.sleep(1)


def model_groups(cat: dict) -> dict:
    """Split the chat models into Recommended / Task routers / Other; drop unavailable ones."""
    na = cat.get("unavailable") or {}
    labels = {m["id"]: m["label"] for m in cat["curated"]}
    price = {m["id"]: f"${m['input_price']:.2f} / ${m['output_price']:.2f}" for m in cat["curated"] if m["priced"]}
    router = cat["router_model"]
    all_ids = [i for i in dict.fromkeys([m["id"] for m in cat["curated"]] + cat["live"]) if i != router]

    def choice(i):
        return (f"{labels.get(i, i)} · {price[i]}" if i in price else labels.get(i, i), i)

    rec = [m["id"] for m in cat["curated"] if m["default"] and m["id"] not in na]
    routers = [i for i in all_ids if i.startswith("router:") and i not in na]
    others = [i for i in all_ids if i not in rec and i not in routers and i not in na]
    note = "Prices are USD per 1M input / output tokens."
    if na:
        note += f" **{len(na)} models are not available on your plan** and are not listed."
    if cat.get("hidden"):
        note += (f" {len(cat['hidden'])} embedding, image, speech and video models are hidden: "
                 "they cannot answer a prompt.")
    return {"labels": labels, "router": router, "max": cat["max_models"], "note": note,
            "na": na, "rec": [choice(i) for i in rec], "rec_default": rec,
            "routers": [choice(i) for i in routers], "others": [choice(i) for i in others]}


CAT = model_groups(get_catalog())


def name(model_id: str | None) -> str:
    return CAT["labels"].get(model_id, model_id) if model_id else "–"


def money(v) -> str:
    return "n/a" if v is None else f"${v:.5f}" if v < 0.01 else f"${v:.3f}"


# ---------- rendering ----------

def fresh_state(blind: bool) -> dict:
    return {"models": [], "results": {}, "analysis": None, "synthesis": None, "cost": None,
            "run_id": None, "blind": blind, "revealed": not blind, "voted": None, "display": []}


def hidden(s: dict) -> bool:
    return s["blind"] and not s["revealed"]


def display_order(s: dict) -> list[str]:
    """Blind: the shuffled order. Revealed: best quality score first."""
    order = list(s["models"])
    pm = (s["analysis"] or {}).get("judge", {}).get("per_model") or {}
    if not hidden(s) and pm:
        order.sort(key=lambda m: -(pm.get(m, {}).get("avg") or -1))
    return order


def card_head(s: dict, model: str) -> str:
    """Title, score, badges and stats for one answer card (HTML)."""
    res = s["results"].get(model)
    if hidden(s):
        title = f"Response {chr(65 + s['models'].index(model))}"
        return f'<div class="head"><h3>{title}</h3></div>' + ("" if res else '<p class="muted">waiting…</p>')
    if not res:
        return f'<div class="head"><h3>{html.escape(name(model))}</h3></div><p class="muted">waiting…</p>'
    a = s["analysis"] or {}
    pm = (a.get("judge") or {}).get("per_model", {}).get(model)
    score = ""
    if pm:
        cls = "good" if pm["avg"] >= 4 else "warn" if pm["avg"] >= 3 else "bad"
        tip = "Quality score: mean of correctness, completeness, instruction following and clarity"
        score = f'<span class="score {cls}" title="{tip}">{pm["avg"]}/5</span>'
    badges = []
    if (a.get("summary") or {}).get("recommended") == model:
        badges.append('<span class="badge good">recommended</span>')
    if (a.get("judge") or {}).get("best_model") == model:
        badges.append('<span class="badge good">top score</span>')
    if s["voted"] == model:
        badges.append('<span class="badge good">your pick</span>')
    if res.get("note"):
        badges.append(f'<span class="badge warn" title="{html.escape(res["note"])}">'
                      "answered on retry · low reasoning effort</span>")
    if res.get("ok") and res.get("truncated"):
        badges.append(f'<span class="badge warn" title="{html.escape(CUT_OFF)}">'
                      "incomplete: reached the length limit</span>")
    routed = (f" · routed to <b>{html.escape(name(res['served_by']))}</b>"
              if res.get("served_by") and res["served_by"] != model else "")
    per_k = (f' ({res["latency_ms"] / res["output_tokens"]:.1f} s per 1k tokens)' if res["output_tokens"] else "")
    meta = (f'<div class="meta"><b>{res["latency_ms"] / 1000:.1f} s</b>{per_k} · {res["output_tokens"]} tokens · '
            f'<b>{money(res.get("cost_usd"))}</b>{routed}</div>')
    return (f'<div class="head"><h3>{html.escape(name(model))}</h3>{score}</div>'
            f'<div class="badges">{"".join(badges)}</div>{meta}')


def card_body(s: dict, model: str) -> str:
    res = s["results"].get(model)
    if not res:
        return ""
    return res["text"] if res["ok"] else f"**Error:** {res['error']}"


def tile(label: str, value: str, sub: str = "") -> str:
    return f'<div class="tile"><p class="label">{label}</p><b>{value}</b><span>{sub}</span></div>'


def summary_html(s: dict) -> str:
    a = s["analysis"]
    if not a:
        return ""
    if hidden(s):
        return ("<h2>Analysis ready. Which answer is best?</h2><p class='muted'>Model names, costs and the "
                "scores are hidden so your vote isn't influenced. Vote below, or reveal without voting.</p>")
    j, g, sm, c = a.get("judge") or {}, a["agreement"], a["summary"], s["cost"] or {}
    res = s["results"]

    def scored(m):
        pm = (j.get("per_model") or {}).get(m)
        r = res.get(m, {})
        return f"{pm['avg']}/5 · {money(r.get('cost_usd'))} · {r.get('latency_ms', 0) / 1000:.1f} s" if pm else ""

    parts = [f"models {money(c.get('models_usd'))}"]
    if "judge_usd" in c:
        parts.append(f"scoring {money(c['judge_usd'])}")
    if "synthesis_usd" in c:
        parts.append(f"combined {money(c['synthesis_usd'])}")
    total = money(c.get("total_usd")) + ("" if c.get("complete", True) else " (partial)")
    cheap_g = res.get(sm.get("cheapest_good") or "", {})
    fast_g = res.get(sm.get("fastest_good") or "", {})

    def score_of(m):
        pm = (j.get("per_model") or {}).get(m)
        return f"{pm['avg']}/5 · " if pm else ""
    pct = round((g.get("score") or 0) * 100)
    out = [f"<h2>{html.escape(sm['recommendation'])}</h2>", '<div class="tiles">',
           tile(f"Recommended · {PRIORITY.get(sm.get('optimise'), 'lowest cost').lower()}",
                html.escape(name(sm.get("recommended"))), scored(sm.get("recommended"))),
           tile("Top score", html.escape(name(sm.get("judge_best"))), scored(sm.get("judge_best"))),
           tile("Cheapest good-enough", html.escape(name(sm.get("cheapest_good"))),
                score_of(sm.get("cheapest_good")) + money(cheap_g.get("cost_usd")) if cheap_g
                else "prices not configured"),
           tile("Fastest good-enough", html.escape(name(sm.get("fastest_good"))),
                score_of(sm.get("fastest_good")) + f"{fast_g['latency_ms'] / 1000:.1f} s" if fast_g else ""),
           tile("This comparison cost", total, " + ".join(parts)), "</div>",
           f'<div class="agree"><span>Answers agree {pct if g.get("score") is not None else "–"}%</span>'
           f'<div class="bar"><div style="width:{pct}%"></div></div></div>'
           f'<p class="muted">{html.escape(g["label"])}</p>']
    if j.get("ok"):
        if j.get("self_judging"):
            out.append('<p class="err">Note: the scoring model is also a candidate (or a router chose it), '
                       "so its verdict may favour itself.</p>")
        if j.get("scored_all") is False:
            out.append('<p class="err">Note: not every answer was scored.</p>')
        out.append(f"<p><b>Where they agree:</b> {html.escape(j.get('agreement', ''))}</p>")
        out.append(f"<p><b>Where they differ:</b> {html.escape(j.get('differences', ''))}</p>")
    else:
        out.append(f"<p class='muted'>Quality scores: {html.escape(j.get('error') or 'skipped')}</p>")
    return "".join(out)


def view(s: dict, status: str, running: bool = False) -> dict:
    """Every output of the page, rebuilt from the state (one place to reason about the UI)."""
    s["display"] = display_order(s)
    can_vote = bool(s["run_id"]) and not s["voted"]
    out = {status_md: status, state: s, go: gr.update(interactive=not running)}
    out[summary] = gr.update(value=summary_html(s), visible=bool(s["analysis"]))
    out[reveal_btn] = gr.update(visible=bool(s["analysis"]) and hidden(s))
    syn = s["synthesis"]
    show_syn = bool(s["analysis"]) and not hidden(s) and syn is not None
    out[combined_acc] = gr.update(visible=show_syn,
                                  label="Combined best answer" + (f" (by {name(syn.get('model'))})" if syn else "")
                                  + (" · incomplete: reached the length limit" if syn and syn.get("truncated") else ""))
    out[combined_md] = (syn.get("text") or f"Combined answer: {syn.get('error')}") if syn else ""
    for i in range(SLOTS):
        model = s["display"][i] if i < len(s["display"]) else None
        res = s["results"].get(model) if model else None
        out[cols[i]] = gr.update(visible=model is not None,
                                 elem_classes=["card", "best"] if model and (
                                     s["voted"] == model or (not hidden(s) and (s["analysis"] or {}).get(
                                         "summary", {}).get("recommended") == model)) else ["card"])
        out[heads[i]] = card_head(s, model) if model else ""
        out[bodies[i]] = card_body(s, model) if model else ""
        out[votes[i]] = gr.update(visible=bool(model and res and res["ok"] and can_vote))
    return out


# ---------- actions ----------

def plan(rec, routers, others, router_on):
    """Compare button label: how many models will be called."""
    n = len(set(rec) | set(routers) | set(others)) + (1 if router_on else 0)
    warn = (f"{n} selected: the limit is {CAT['max']}." if n > CAT["max"]
            else "Select at least one model." if n == 0 else "")
    return gr.update(value=f"Compare {n} model{'s' if n != 1 else ''}" if n else "Compare",
                     interactive=0 < n <= CAT["max"]), warn


async def compare(prompt, rec, routers, others, router_on, judge_on, synth_on, blind_on, optimise):
    """Stream one comparison from the backend and update the page as each event arrives."""
    s = fresh_state(blind_on)
    if not prompt.strip():
        yield view(s, "Enter a prompt first.")
        return
    models = list(dict.fromkeys(list(rec) + list(routers) + list(others)))
    yield view(s, "Running…", running=True)
    body = {"prompt": prompt, "models": models, "include_router": router_on,
            "run_judge": judge_on, "run_synthesis": synth_on, "optimise": optimise}
    try:
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", f"{API_URL}/api/compare/stream", json=body) as resp:
                if resp.status_code != 200:
                    detail = json.loads(await resp.aread()).get("detail", resp.reason_phrase)
                    yield view(s, f"**Error:** {detail}")
                    return
                event = None
                async for line in resp.aiter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        data = json.loads(line[6:])
                        status = handle(s, event, data)
                        if status is not None:
                            yield view(s, status, running=event != "done")
    except httpx.HTTPError as exc:
        yield view(s, f"**Error:** could not reach the backend at {API_URL} ({exc})")


def handle(s: dict, event: str, data: dict) -> str | None:
    """Apply one server event to the state; return the status line to show."""
    if event == "start":
        s["models"] = data["models"][:]
        if s["blind"]:
            random.shuffle(s["models"])
        return "Running…"
    if event == "result":
        s["results"][data["model"]] = data
        left = len(s["models"]) - len(s["results"])
        return (f"{len(s['results'])} of {len(s['models'])} answered… waiting for "
                + ("the slowest model" if left == 1 else f"{left} models") if left else "All answered. Judging…")
    if event == "analysis":
        s["analysis"], s["run_id"], s["cost"] = data, data["run_id"], data["cost"]
        return ("Pick the best answer, or reveal without voting." if s["blind"]
                else "Done. Vote for the best answer to train the leaderboard.")
    if event == "synthesis":
        s["synthesis"], s["cost"] = data["synthesis"], data["cost"]
        return None
    if event == "done":
        return ("Pick the best answer, or reveal without voting." if hidden(s)
                else "Done. Vote for the best answer to train the leaderboard.")
    return None


def vote(i: int, s: dict):
    model = s["display"][i]
    blind = hidden(s)
    r = httpx.post(f"{API_URL}/api/vote", json={"run_id": s["run_id"], "model": model, "blind": blind}, timeout=30)
    if r.status_code != 200:
        return view(s, f"**Error:** {r.json().get('detail', r.reason_phrase)}")
    s["voted"], s["revealed"] = model, True
    return view(s, f"Vote recorded for {name(model)}{' (blind)' if blind else ''}.")


def reprioritise(optimise: str, s: dict):
    """Recompute the recommendation of the current run for another priority (no new model calls)."""
    if not s.get("run_id") or not s.get("analysis"):
        return view(s, "")
    r = httpx.get(f"{API_URL}/api/runs/{s['run_id']}/summary", params={"optimise": optimise}, timeout=30)
    if r.status_code != 200:
        return view(s, f"**Error:** {r.json().get('detail', r.reason_phrase)}")
    s["analysis"]["summary"] = r.json()["summary"]
    return view(s, f"Recommendation updated: {PRIORITY[optimise].lower()} among the good-enough answers.")


def reveal(s: dict):
    s["revealed"] = True
    return view(s, "Revealed without a vote.")


def refresh_models():
    """Re-read the model list, e.g. after a model turned out to be unavailable."""
    global CAT
    CAT = model_groups(get_catalog(wait_s=5))
    return (gr.update(choices=CAT["rec"]), gr.update(choices=CAT["routers"]),
            gr.update(choices=CAT["others"]), CAT["note"])


def leaderboard(blind_only: bool):
    rows = httpx.get(f"{API_URL}/api/leaderboard", params={"blind_only": blind_only}, timeout=30).json()["leaderboard"]
    return [[name(r["model"]), f"{r['win_rate'] * 100:.0f}%", r["votes"], r["appeared"]] for r in rows]


# ---------- layout ----------

CSS = """
.head { display:flex; justify-content:space-between; gap:8px; align-items:baseline; }
.head h3 { margin:0; font-size:15px; }
.score { font-weight:700; } .score.good, .badge.good { color:#2fbf71; } .score.warn, .badge.warn { color:#e0a43a; }
.score.bad, .err { color:#ef5b5b; }
.badges { display:flex; flex-wrap:wrap; gap:4px; margin:4px 0; }
.badge { border:1px solid currentColor; border-radius:6px; padding:0 6px; font-size:12px; }
.meta, .muted { color:var(--body-text-color-subdued); font-size:13px; }
.card { border:1px solid var(--border-color-primary); border-radius:10px; padding:12px; }
.card.best { border-color:#2fbf71; box-shadow:0 0 0 1px #2fbf71 inset; }
.answer { max-height:340px; overflow:auto; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(160px, 1fr)); gap:8px; margin:10px 0; }
.tile { background:var(--background-fill-secondary); border-radius:8px; padding:8px 10px; }
.tile b { display:block; } .tile span { font-size:12px; color:var(--body-text-color-subdued); }
.label { font-size:11px; text-transform:uppercase; letter-spacing:.06em; margin:0 0 2px;
         color:var(--body-text-color-subdued); }
.agree { display:grid; grid-template-columns:auto 1fr; gap:10px; align-items:center; font-size:13px; }
.bar { height:6px; background:var(--background-fill-secondary); border-radius:3px; overflow:hidden; }
.bar > div { height:100%; background:var(--color-accent); }
"""

with gr.Blocks(title="Model FOMO") as demo:
    gr.Markdown("# Model FOMO\nRun one prompt on several DigitalOcean models and see which one is good enough.")
    state = gr.State(fresh_state(True))

    prompt = gr.Textbox(label="Prompt", lines=3,
                        placeholder="e.g. Explain the difference between a mutex and a semaphore "
                                    "with a short Python example.")
    rec_cb = gr.CheckboxGroup(CAT["rec"], value=CAT["rec_default"], label="Recommended")
    routers_cb = gr.CheckboxGroup(CAT["routers"], label="Task routers")
    with gr.Accordion(f"Other models ({len(CAT['others'])})", open=False):
        others_cb = gr.CheckboxGroup(CAT["others"], show_label=False)
    note_md = gr.Markdown(CAT["note"], elem_classes=["muted"])

    with gr.Row(equal_height=True):
        router_on = gr.Checkbox(True, label=f"General router ({CAT['router']})",
                                info="What the platform would pick by default")
        judge_on = gr.Checkbox(True, label="Quality scores", info="Score answers and recommend one")
        synth_on = gr.Checkbox(True, label="Combined answer", info="Merge the answers")
        blind_on = gr.Checkbox(True, label="Blind vote", info="Hide names until you vote")
        optimise = gr.Radio([(v, k) for k, v in PRIORITY.items()], value="cost", label="Then optimise for",
                            info="Among answers within 0.5 of the best score")
        with gr.Column(min_width=180):
            go = gr.Button("Compare", variant="primary")
            warn_md = gr.Markdown(elem_classes=["err"])
    status_md = gr.Markdown()

    summary = gr.HTML(visible=False)
    reveal_btn = gr.Button("Reveal without voting", visible=False, size="sm")
    with gr.Accordion("Combined best answer", open=False, visible=False) as combined_acc:
        combined_md = gr.Markdown()

    cols, heads, bodies, votes = [], [], [], []
    for _ in range(SLOTS // 3):
        with gr.Row(equal_height=False):
            for _ in range(3):
                with gr.Column(visible=False, elem_classes=["card"]) as col:
                    heads.append(gr.HTML())
                    bodies.append(gr.Markdown(elem_classes=["answer"]))
                    votes.append(gr.Button("This one is best", size="sm", visible=False))
                cols.append(col)

    with gr.Accordion("Leaderboard from user votes", open=False):
        lb_blind = gr.Checkbox(True, label="Blind votes only")
        lb_btn = gr.Button("Refresh", size="sm")
        lb_table = gr.Dataframe(headers=["Model", "Win rate", "Votes", "Compared"], interactive=False)

    # ---------- wiring ----------
    OUTPUTS = [status_md, state, go, summary, reveal_btn, combined_acc, combined_md, *cols, *heads, *bodies, *votes]
    pickers = [rec_cb, routers_cb, others_cb, router_on]
    for c in pickers:
        c.change(plan, pickers, [go, warn_md])
    demo.load(plan, pickers, [go, warn_md])

    run = dict(fn=compare, inputs=[prompt, rec_cb, routers_cb, others_cb, router_on, judge_on, synth_on, blind_on,
                                   optimise],
               outputs=OUTPUTS)
    for trigger in (go.click, prompt.submit):   # button, or Enter in the prompt
        trigger(**run).then(refresh_models, None, [rec_cb, routers_cb, others_cb, note_md]).then(
            plan, pickers, [go, warn_md])
    for i, b in enumerate(votes):
        b.click(lambda s, i=i: vote(i, s), [state], OUTPUTS)
    reveal_btn.click(reveal, [state], OUTPUTS)
    optimise.change(reprioritise, [optimise, state], OUTPUTS)
    lb_btn.click(leaderboard, [lb_blind], [lb_table])


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=10).launch(
        server_name=os.getenv("UI_HOST", "127.0.0.1"), server_port=int(os.getenv("UI_PORT", "7860")),
        css=CSS, theme=gr.themes.Soft())
