"""Model FOMO: run one prompt on several DigitalOcean-hosted models and compare.

Endpoints
- GET  /api/models              curated catalog + models the account can call
- POST /api/compare/stream      fan-out with Server-Sent Events: each model as it finishes,
                                then the analysis (scores, recommendation), then the combined answer
- POST /api/compare             same, as one JSON response (scripts, tests, batch use)
- POST /api/vote                record the user's preferred answer (one per run; blind or not)
- GET  /api/leaderboard         win rate per model from votes
- GET  /api/preferences/export  preference pairs for router personalization / DPO (roadmap phase 3)
"""

import asyncio
import json
import random
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .adapter import InferenceClient, ModelResult
from .agreement import agreement
from .config import Settings, is_chat_model, load_settings
from .judge import judge, synthesize
from .store import Store

STATIC = Path(__file__).resolve().parent.parent / "static"
LABELS: dict[str, str] = {}   # model id -> display name from models.yaml, used in recommendation text


class CompareRequest(BaseModel):
    """A comparison request from the UI or API."""

    prompt: str = Field(min_length=1, max_length=8000)
    models: list[str] = Field(min_length=1)
    include_router: bool = True          # add DigitalOcean Inference Router as a candidate
    system: str | None = Field(default=None, max_length=2000)
    # A ceiling, not a target: billing is per token actually written, so a generous limit avoids cut-off
    # answers without raising the cost of normal ones
    max_tokens: int = Field(default=4096, ge=16, le=8192)
    run_judge: bool = True
    run_synthesis: bool = True           # write a combined answer (separate call from the judge)
    # Second criterion after the quality gate: the cheapest, the fastest, or the best balance of both
    optimise: Literal["cost", "speed", "balanced"] = "cost"


class VoteRequest(BaseModel):
    """The user's choice of best answer for a run."""

    run_id: str
    model: str
    blind: bool = True                   # names, costs and judge verdict were hidden when voting


def create_app(settings: Settings | None = None, client: InferenceClient | None = None) -> FastAPI:
    """App factory; tests inject settings and a client with a mocked transport."""
    settings = settings or load_settings()
    LABELS.update({m.id: m.label for m in settings.models})

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.client = client or InferenceClient(settings)
        app.state.store = Store(settings.db_path)
        app.state.access_check = None
        if settings.check_access:   # runs in the background, so the app starts at once
            app.state.access_check = asyncio.create_task(check_access())
        yield
        if app.state.access_check and not app.state.access_check.done():
            app.state.access_check.cancel()
        await app.state.client.aclose()

    async def check_access() -> None:
        """Probe every chat model once, so blocked ones are greyed out before anyone picks them."""
        try:
            live = await app.state.client.list_models()
        except Exception:
            return  # the UI still works; blocked models are then found on first use
        await app.state.client.check_access([m for m in live if is_chat_model(m)])

    app = FastAPI(title="Model FOMO", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def candidates(req: CompareRequest) -> list[str]:
        """Deduplicated model list, router appended, capped to limit cost per request."""
        models = list(dict.fromkeys(req.models))
        not_chat = [m for m in models if not is_chat_model(m)]
        if not_chat:
            raise HTTPException(400, f"{', '.join(not_chat)}: not a chat model (embedding, image, speech or video), "
                                     "so it cannot answer a prompt")
        if req.include_router and settings.router_model not in models:
            models.append(settings.router_model)
        if len(models) > settings.max_models:
            raise HTTPException(400, f"at most {settings.max_models} models per comparison")
        return models

    def start_analysis(req: CompareRequest, results: list[ModelResult]) -> tuple:
        """Start judge, agreement and synthesis concurrently; return their tasks."""
        seed = random.randrange(1 << 30)  # per-request shuffle seed for the judge
        c = app.state.client
        judge_t = asyncio.create_task(judge(c, settings.judge_model, req.prompt, results, seed)
                                      if req.run_judge else asyncio.sleep(0, result=None))
        agree_t = asyncio.create_task(agreement(c, results))
        synth_model = settings.synthesis_model or settings.judge_model
        synth_t = asyncio.create_task(
            synthesize(c, synth_model, req.prompt, results, seed, min(req.max_tokens * 2, 8192))
            if req.run_synthesis else asyncio.sleep(0, result=None))
        return judge_t, agree_t, synth_t

    async def finish_analysis(req, models, results, judge_t, agree_t) -> dict:
        """Wait for scores and agreement, then build the summary and persist the run."""
        verdict, agree = await asyncio.gather(judge_t, agree_t)
        run_id = app.state.store.save_run(req.prompt, models, [r.to_dict() for r in results], verdict, agree)
        return {"run_id": run_id, "judge": verdict, "agreement": agree,
                "summary": summarise(results, verdict, agree, settings.quality_margin, req.optimise),
                "cost": cost_breakdown(results, verdict, None)}

    @app.get("/")
    async def index():
        """Single-page UI."""
        return FileResponse(STATIC / "index.html")

    @app.get("/healthz")
    async def healthz():
        """Liveness probe for App Platform."""
        return {"ok": True, "api_key_configured": bool(settings.api_key),
                "judge_model": settings.judge_model or None}

    @app.get("/api/models")
    async def models():
        """Chat models only: the curated catalog merged with what the account can call.

        Embedding, image, speech and video models are listed under `hidden`, because they cannot
        answer a prompt. `unavailable` lists models that returned 403/404 for this account or key.
        """
        task = app.state.access_check
        if task and not task.done():   # first page load right after startup: wait briefly for the check
            await asyncio.wait([task], timeout=15)
        try:
            live = await app.state.client.list_models()
            live_error = None
        except Exception as exc:  # the UI still works from the curated list
            live, live_error = [], str(exc)
        curated = [{"id": m.id, "label": m.label, "family": m.family, "default": m.default,
                    "input_price": m.input_price, "output_price": m.output_price,
                    "priced": m.input_price is not None and m.output_price is not None}
                   for m in settings.models if is_chat_model(m.id)]
        return {"curated": curated, "live": [m for m in live if is_chat_model(m)],
                "hidden": [m for m in live if not is_chat_model(m)],
                "unavailable": app.state.client.unavailable, "live_error": live_error,
                "access_checked": bool(task and task.done()),
                "router_model": settings.router_model, "max_models": settings.max_models}

    @app.post("/api/compare")
    async def compare(req: CompareRequest):
        """Fan out, wait for all, analyse, return one JSON document."""
        models = candidates(req)
        results = list(await asyncio.gather(*(app.state.client.complete(m, req.prompt, req.system, req.max_tokens)
                                              for m in models)))
        judge_t, agree_t, synth_t = start_analysis(req, results)
        analysis = await finish_analysis(req, models, results, judge_t, agree_t)
        synthesis = await synth_t
        if synthesis:
            app.state.store.save_synthesis(analysis["run_id"], synthesis)
        analysis["cost"] = cost_breakdown(results, analysis["judge"], synthesis)
        return {"results": [r.to_dict() for r in results], **analysis, "synthesis": synthesis}

    @app.post("/api/compare/stream")
    async def compare_stream(req: CompareRequest):
        """Stream each model's result as it lands, then the analysis, then the combined answer."""
        models = candidates(req)

        async def events():
            tasks = [asyncio.create_task(app.state.client.complete(m, req.prompt, req.system, req.max_tokens))
                     for m in models]
            try:
                yield sse("start", {"models": models})
                results: list[ModelResult] = []
                for fut in asyncio.as_completed(tasks):   # slow models never block fast ones
                    res = await fut
                    results.append(res)
                    yield sse("result", res.to_dict())

                judge_t, agree_t, synth_t = start_analysis(req, results)
                tasks += [judge_t, agree_t, synth_t]
                analysis = await finish_analysis(req, models, results, judge_t, agree_t)
                yield sse("analysis", analysis)          # scores arrive without waiting for the synthesis

                synthesis = await synth_t
                if synthesis:
                    app.state.store.save_synthesis(analysis["run_id"], synthesis)
                yield sse("synthesis", {"synthesis": synthesis,
                                        "cost": cost_breakdown(results, analysis["judge"], synthesis)})
                yield sse("done", {})
            finally:
                # Client went away (or an error): stop paying for calls nobody will see
                for t in tasks:
                    if not t.done():
                        t.cancel()

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/vote")
    async def vote(req: VoteRequest):
        """Store the user's preferred answer (the learning-loop signal); one vote per run."""
        status = app.state.store.add_vote(req.run_id, req.model, req.blind)
        if status == "unknown":
            raise HTTPException(404, "unknown run or model")
        if status == "duplicate":
            raise HTTPException(409, "this run already has a vote")
        return {"ok": True}

    @app.get("/api/runs/{run_id}/summary")
    async def run_summary(run_id: str, optimise: Literal["cost", "speed", "balanced"] = "cost"):
        """Recompute a saved run's recommendation for another priority. No new model calls."""
        run = app.state.store.get_run(run_id)
        if not run:
            raise HTTPException(404, "unknown run")
        results = [ModelResult(**r) for r in run["results"]]
        return {"summary": summarise(results, run["judge"], run["agreement"] or {}, settings.quality_margin, optimise)}

    @app.get("/api/leaderboard")
    async def leaderboard(blind_only: bool = False):
        """Per-model win rate from user votes."""
        return {"leaderboard": app.state.store.leaderboard(blind_only)}

    @app.get("/api/preferences/export")
    async def export_preferences(blind_only: bool = True):
        """Preference pairs from votes (blind only by default), for router personalization or DPO."""
        return {"pairs": app.state.store.export_preferences(blind_only)}

    return app


def sse(event: str, data: dict) -> str:
    """Format one Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _name(r: ModelResult) -> str:
    """Display name; for the router, include the model it actually used."""
    label = LABELS.get(r.model, r.model)
    return f"{label} (routed to {LABELS.get(r.served_by, r.served_by)})" if r.served_by and r.served_by != r.model \
        else label


def _usd(v: float | None) -> str:
    return "n/a" if v is None else f"${v:.4f}" if v < 0.01 else f"${v:.3f}"


def _secs(r: ModelResult) -> str:
    return f"{r.latency_ms / 1000:.1f} s"


def _ratio(a: float | None, b: float | None) -> float | None:
    """a / b when both are known and positive."""
    return a / b if a and b and a > 0 and b > 0 else None


def summarise(results: list[ModelResult], verdict: dict | None, agree: dict, margin: float = 0.5,
              optimise: str = "cost") -> dict:
    """The 'so what': among the answers that are good enough, recommend by cost, speed or both.

    Step 1, the quality gate: an answer is "good enough" when its average judge score is within
    `margin` points of the best. Step 2, the customer's priority (`optimise`): the cheapest, the
    fastest, or the best balance of the two. Latency is measured, not judged: the judge scores
    quality only. The agreement score is only a fallback when there is no judge verdict, because
    similar-looking answers can still differ on the facts that matter.
    """
    ok = [r for r in results if r.ok]
    if not ok:
        return {"recommendation": "No model answered successfully.", "basis": "none"}
    fastest = min(ok, key=lambda r: r.latency_ms)
    priced = [r for r in ok if r.cost_usd is not None]
    cheapest = min(priced, key=lambda r: r.cost_usd) if priced else None
    out = {"fastest": fastest.model, "cheapest": cheapest.model if cheapest else None,
           "judge_best": None, "recommended": None, "near_best": [], "quality_margin": margin,
           "optimise": optimise, "cheapest_good": None, "fastest_good": None}

    per = (verdict.get("per_model") or {}) if verdict and verdict.get("ok") else {}
    scored = [r for r in ok if r.model in per]
    if scored:
        avg = {r.model: per[r.model]["avg"] for r in scored}
        top = max(avg.values())
        by_model = {r.model: r for r in scored}
        best = by_model.get(verdict.get("best_model")) or max(scored, key=lambda r: avg[r.model])
        near = [r for r in scored if avg[r.model] >= top - margin]
        near_priced = [r for r in near if r.cost_usd is not None]
        # The two criteria among the good-enough answers; ties broken by higher score
        cheapest_good = min(near_priced, key=lambda r: (r.cost_usd, -avg[r.model])) if near_priced else None
        fastest_good = min(near, key=lambda r: (r.latency_ms, -avg[r.model]))
        out.update(cheapest_good=cheapest_good.model if cheapest_good else None, fastest_good=fastest_good.model,
                   judge_best=best.model, near_best=[r.model for r in near])

        if optimise == "speed" or (optimise == "balanced" and not near_priced):
            rec = fastest_good
            text = _speed_text(rec, best, near, avg, margin)
            if cheapest_good and cheapest_good.model != rec.model:
                ratio = _ratio(rec.cost_usd, cheapest_good.cost_usd)
                text += (f" For cost instead: {_name(cheapest_good)} ({_usd(cheapest_good.cost_usd)}"
                         + (f", {ratio:.1f}× cheaper" if ratio else "") + f", {_secs(cheapest_good)}).")
            out.update(recommended=rec.model, basis="judge+speed", recommendation=text)
            return out
        if optimise == "balanced":
            # Each answer's cost and time relative to the best of the good-enough ones; lowest sum wins
            c0 = min(r.cost_usd for r in near_priced) or 1e-9
            t0 = min(r.latency_ms for r in near_priced) or 1e-9
            rec = min(near_priced, key=lambda r: (r.cost_usd / c0 + r.latency_ms / t0, -avg[r.model]))
            text = (f"{_name(rec)} is the best balance of cost and speed among the {len(near)} good-enough answers: "
                    f"{avg[rec.model]}/5, {_usd(rec.cost_usd)}, {_secs(rec)}.")
            others = [f"cheapest {_name(cheapest_good)} ({_usd(cheapest_good.cost_usd)})"
                      if cheapest_good and cheapest_good.model != rec.model else "",
                      f"fastest {_name(fastest_good)} ({_secs(fastest_good)})"
                      if fastest_good.model != rec.model else ""]
            if any(others):
                text += " Alternatives: " + "; ".join(o for o in others if o) + "."
            out.update(recommended=rec.model, basis="judge+balanced", recommendation=text)
            return out

        rec = cheapest_good or best
        if rec.model != best.model:
            ratio = _ratio(best.cost_usd, rec.cost_usd)
            cost_txt = f" and costs {ratio:.1f}× less" if ratio else " and is the cheapest of those"
            text = (f"{_name(rec)} is enough for this prompt: it scores {avg[rec.model]}/5, within {margin} of "
                    f"the best ({_name(best)}, {avg[best.model]}/5){cost_txt}.")
        else:
            cheaper = [r for r in scored if r.cost_usd is not None and rec.cost_usd is not None
                       and r.cost_usd < rec.cost_usd]
            if cheaper:
                alt = min(cheaper, key=lambda r: r.cost_usd)
                ratio = _ratio(rec.cost_usd, alt.cost_usd)
                more = f"{ratio:.1f}× more" if ratio else "more"
                if len(near) == 1:   # nothing else comes close: paying more buys real quality
                    text = (f"{_name(rec)} is clearly best ({avg[rec.model]}/5 vs {avg[alt.model]}/5 for "
                            f"{_name(alt)}). It costs {more} than the cheapest answer, so pay for it only when "
                            "quality matters.")
                else:                # others are close, but this is both top-scoring and the cheapest of them
                    text = (f"{_name(rec)} is the best choice: top score ({avg[rec.model]}/5) and the cheapest of the "
                            f"{len(near)} answers within {margin} of it. The cheaper {_name(alt)} "
                            f"({avg[alt.model]}/5) falls short.")
            elif rec.cost_usd is not None:
                text = f"{_name(rec)} is the best answer ({avg[rec.model]}/5) and the cheapest of the strong ones."
            else:
                text = (f"{_name(rec)} is the best answer ({avg[rec.model]}/5). "
                        "Prices are not configured, so cost was not compared.")
        if fastest_good.model != rec.model:
            ratio = _ratio(rec.latency_ms, fastest_good.latency_ms)
            text += (f" For speed instead: {_name(fastest_good)} ({_secs(fastest_good)}"
                     + (f", {ratio:.1f}× faster" if ratio else "") + f", {_usd(fastest_good.cost_usd)}).")
        out.update(recommended=rec.model, basis="judge+cost", recommendation=text)
        return out

    # Fallback without a judge verdict: agreement is a weak signal, so say so
    score, method = agree.get("score"), agree.get("method")
    high = score is not None and score >= (0.85 if method == "embedding" else 0.45)
    if high and cheapest:
        text = (f"Answers look similar, so {_name(cheapest)}, the cheapest, is probably enough "
                "(no judge verdict: similar wording does not guarantee the same facts).")
        out.update(recommended=cheapest.model, basis="agreement")
    else:
        text = f"Compare the answers yourself; {_name(fastest)} was fastest (no judge verdict)."
        out.update(basis="none")
    out["recommendation"] = text
    return out


def _speed_text(rec: ModelResult, best: ModelResult, near: list, avg: dict, margin: float) -> str:
    """Recommendation sentence when speed is the priority."""
    if rec.model != best.model:
        ratio = _ratio(best.latency_ms, rec.latency_ms)
        return (f"{_name(rec)} is the fastest good-enough answer: {avg[rec.model]}/5 in {_secs(rec)}, within {margin} "
                f"of the best ({_name(best)}, {avg[best.model]}/5)" + (f", {ratio:.1f}× faster." if ratio else "."))
    if len(near) == 1:
        return (f"{_name(rec)} is clearly best ({avg[rec.model]}/5) and no other answer comes within {margin}, "
                f"so speed does not change the pick ({_secs(rec)}).")
    return (f"{_name(rec)} is the best choice: top score ({avg[rec.model]}/5) and the fastest of the {len(near)} "
            f"answers within {margin} of it ({_secs(rec)}).")


def cost_breakdown(results: list[ModelResult], verdict: dict | None, synthesis: dict | None) -> dict:
    """Full cost of this comparison: candidates + judge + synthesis. `complete` is False if any part is unpriced.

    Includes calls that failed after using tokens (e.g. an empty answer from a reasoning model), because
    those tokens are billed. Calls rejected before running (HTTP errors) use no tokens and are skipped.
    """
    billed = [r for r in results if r.ok or r.output_tokens or r.input_tokens]
    model_costs = [r.cost_usd for r in billed]
    parts = {"models_usd": None if None in model_costs else round(sum(model_costs), 6)}
    complete = parts["models_usd"] is not None
    if verdict and "judge_model" in verdict:
        parts["judge_usd"] = verdict.get("judge_cost_usd")
        complete = complete and parts["judge_usd"] is not None
    if synthesis and "model" in synthesis:
        parts["synthesis_usd"] = synthesis.get("cost_usd")
        complete = complete and parts["synthesis_usd"] is not None
    known = [v for v in parts.values() if v is not None]
    return {**parts, "total_usd": round(sum(known), 6) if known else None, "complete": complete}


app = create_app()
