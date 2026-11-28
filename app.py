"""Authenticated private Oblique classification API."""
import asyncio
import hmac
import json
from contextlib import asynccontextmanager
from time import monotonic
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from config import Config
from contract import validate_labels
from services import ApertusHTTP, ModelFailure, decode_input, json_object


class NativeApertus:
    def __init__(self, config):
        from native.predictor import load_predictor

        self.predict = load_predictor(config.checkpoint, config.adapter, config.device, model_id=config.model)
        self.lock = asyncio.Lock()

    async def ready(self):
        return True

    async def classify(self, image, metadata, helper):
        await self.lock.acquire()
        # A worker thread outlives a disconnected client. Release the model only when it exits.
        loop = asyncio.get_running_loop()
        try:
            worker = loop.run_in_executor(None, self.predict.with_scores, image)
        except BaseException:
            self.lock.release()
            raise

        def finished(future):
            self.lock.release()
            if not future.cancelled():
                future.exception()

        worker.add_done_callback(finished)
        labels, heads = await asyncio.shield(worker)
        return validate_labels(labels), heads

    async def close(self):
        pass


def response(data, status=200):
    return JSONResponse(data, status_code=status, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


def authenticated(request, config):
    bearer = request.headers.getlist("authorization")
    return len(bearer) == 1 and hmac.compare_digest(bearer[0].encode(), ("Bearer " + config.api_key).encode())


def training_status(path):
    idle = {"phase": "idle", "step": 0, "total_steps": 0, "elapsed_seconds": 0.0, "updated_at": None}
    if path is None:
        return idle
    try:
        from native.progress import read_progress
        value = read_progress(path)
    except FileNotFoundError:
        return idle
    phases = {
        "preparing_data": "training", "loading_model": "training", "validation_prefill": "evaluating",
        "fit_prefill": "training", "fitting": "training", "saving_adapter": "training",
        "postfit_prefill": "evaluating", "evaluating": "evaluating", "publishing": "evaluating",
        "completed": "completed", "failed": "failed",
    }
    return {"phase": phases[value["phase"]], **{k: value[k] for k in ("step", "total_steps", "elapsed_seconds", "updated_at")}}


def create_app(settings=None, upstream=None):
    @asynccontextmanager
    async def lifespan(app):
        config = settings or Config.from_env()
        app.state.config = config
        app.state.model = upstream or (NativeApertus(config) if config.checkpoint else ApertusHTTP(config))
        app.state.capacity = asyncio.Semaphore(config.parallel)
        app.state.probe = None
        if config.probe:
            if config.checkpoint:
                raise ValueError("native adapters use their own fixed prompt; use the probe with the upstream HTTP model")
            from features import load_probe
            app.state.probe = load_probe(config.probe)
        try:
            yield
        finally:
            await app.state.model.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/healthz")
    async def health():
        return response({"status": "ok"})

    @app.get("/readyz")
    async def ready():
        ok = await app.state.model.ready()
        return response({"ready": ok}, 200 if ok else 503)

    @app.get("/v1/training/status")
    async def status(request: Request):
        config = app.state.config
        if not authenticated(request, config):
            return response({"error": "valid bearer credential required"}, 401)
        try:
            return response(await asyncio.to_thread(training_status, config.status_file))
        except (ValueError, OSError, KeyError):
            return response({"error": "training status unavailable"}, 503)

    @app.post("/v1/classify")
    async def classify(request: Request):
        config = app.state.config
        if not authenticated(request, config):
            return response({"error": "valid bearer credential required"}, 401)
        if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return response({"error": "send application/json"}, 415)
        if app.state.capacity.locked():
            return response({"error": "classifier is at capacity"}, 429)
        async with app.state.capacity:
            started = monotonic()
            body = bytearray()
            try:
                async with asyncio.timeout(config.timeout):
                    async for chunk in request.stream():
                        if len(body) + len(chunk) > config.request_bytes:
                            return response({"error": "request exceeds the size limit"}, 413)
                        body.extend(chunk)
                payload = json.loads(body, object_pairs_hook=json_object)
                image, metadata, source_digest = await asyncio.to_thread(decode_input, payload, config)
            except (ValueError, RecursionError):
                return response({"error": "invalid image or metadata"}, 422)
            except TimeoutError:
                return response({"error": "request body timeout"}, 408)
            trace = [{"step": "decode_image", "duration_ms": round((monotonic() - started) * 1000)}]
            helper = None
            if app.state.probe is not None:
                from features import evidence

                started = monotonic()
                helper = await asyncio.to_thread(evidence, app.state.probe, image)
                trace.append({"step": "visual_probe", "duration_ms": round((monotonic() - started) * 1000)})
            started = monotonic()
            try:
                prediction = await app.state.model.classify(image, metadata, helper)
                labels, heads = prediction if isinstance(prediction, tuple) else (prediction, None)
                labels = validate_labels(labels)
            except (ModelFailure, ValueError, RuntimeError):
                return response({"error": "Apertus could not return six valid labels"}, 502)
            trace.append({"step": "apertus_classify", "duration_ms": round((monotonic() - started) * 1000)})
            result = {"labels": labels, "model": config.model, "trace": trace,
                      "trace_id": str(uuid4()), "image_sha256": source_digest}
            if isinstance(app.state.model, NativeApertus):
                result.update(app.state.model.predict.provenance)
            if heads is not None:
                result["heads"] = heads
            if helper is not None:
                result["helper_evidence"] = helper
            return response(result)

    return app


app = create_app()
