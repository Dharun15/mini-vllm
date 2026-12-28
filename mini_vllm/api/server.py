"""OpenAI-compatible HTTP server.

    python -m mini_vllm.api.server --port 8000

Endpoints: POST /v1/completions, POST /v1/chat/completions (both support
"stream": true), GET /v1/models, GET /health.

Design: TWO processes, like vLLM V1.
  * Engine process: owns the GPU. Loops forever: take new requests, run one
    step, send that step's tokens back, all as ONE message per step.
  * API process (this one): HTTP, tokenizing, detokenizing, JSON.
Python only runs one thread at a time per process (the GIL), so putting
both in one process made them take turns: with 32 streams the HTTP work
slowed every GPU step from ~13 ms to ~33 ms. Separate processes work in
parallel.
"""

import argparse
import asyncio
import json
import multiprocessing as mp
import queue
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer

from mini_vllm.engine import SamplingParams

# ---------------------------------------------------------------------------
# Engine process
# ---------------------------------------------------------------------------


def engine_main(engine_kwargs: dict, requests: mp.Queue, results: mp.Queue):
    """Runs in its own process. Messages:
    in : (rid, prompt_ids, SamplingParams)
    out: ("ready",) once, then per step a list of
         (rid, token_id, finish_reason | None, prompt_len, output_len)
         or ("error", rid, message)."""
    from mini_vllm.engine import LLMEngine  # import torch only in this process

    engine = LLMEngine(**engine_kwargs)
    results.put(("ready",))
    rid_of = {}  # seq_id -> request id
    while True:
        block = not engine.has_work()  # sleep only when idle
        while True:
            try:
                rid, prompt_ids, params = requests.get(block=block)
            except queue.Empty:
                break
            block = False
            try:
                rid_of[engine.add_request(prompt_ids, params).seq_id] = rid
            except ValueError as e:
                results.put(("error", rid, str(e)))

        events = []
        for seq, tok in engine.step():
            rid = rid_of[seq.seq_id]
            events.append((rid, tok, seq.finish_reason, len(seq.prompt_token_ids),
                           len(seq.output_token_ids)))
            if seq.is_finished:
                del rid_of[seq.seq_id]
        if events:
            results.put(events)


class EngineClient:
    """API-process handle to the engine process."""

    def __init__(self, engine_kwargs: dict):
        ctx = mp.get_context("spawn")
        self.requests, self.results = ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(target=engine_main, daemon=True,
                                args=(engine_kwargs, self.requests, self.results))
        self.listeners: dict[str, asyncio.Queue] = {}
        self.loop = None

    def start(self):
        self.proc.start()
        msg = self.results.get()  # wait until the model is loaded
        assert msg == ("ready",), msg

    def attach(self, loop):
        self.loop = loop
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        """Background thread: one wake-up of the event loop per engine step."""
        while True:
            msg = self.results.get()
            self.loop.call_soon_threadsafe(self._deliver, msg)

    def _deliver(self, msg):
        if msg[0] == "error":
            _, rid, text = msg
            q = self.listeners.pop(rid, None)
            if q:
                q.put_nowait(("error", text))
            return
        for rid, tok, finish, plen, olen in msg:
            q = self.listeners.get(rid)
            if q is None:
                continue
            q.put_nowait(("token", tok))
            if finish:
                q.put_nowait(("done", {"finish_reason": finish, "prompt_tokens": plen,
                                       "completion_tokens": olen}))
                del self.listeners[rid]

    async def generate(self, prompt_ids, params):
        """Async iterator of ("token", id) ... ("done", info)."""
        rid = uuid.uuid4().hex
        q: asyncio.Queue = asyncio.Queue()
        self.listeners[rid] = q
        self.requests.put((rid, prompt_ids, params))
        while True:
            kind, payload = await q.get()
            if kind == "error":
                raise HTTPException(400, payload)
            yield kind, payload
            if kind == "done":
                return


class Detokenizer:
    """Turns a growing list of token ids into text deltas in O(1) per token.

    Decoding the whole output every time is O(n^2). Instead we decode only a
    short window: the text of ids[prefix:] minus the text of ids[prefix:read].
    (Tokenizers can merge characters across token boundaries, so we keep a
    little context.) Output is held back while it ends in a half-finished
    multi-byte character.
    """

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.ids = []
        self.prefix = 0
        self.read = 0

    def add(self, token_id) -> str:
        self.ids.append(token_id)
        before = self.tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=True)
        after = self.tok.decode(self.ids[self.prefix:], skip_special_tokens=True)
        if len(after) > len(before) and not after.endswith("�"):
            self.prefix, self.read = self.read, len(self.ids)
            return after[len(before):]
        return ""


# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str | list[int]
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    stream: bool = False
    ignore_eos: bool = False
    stream_options: dict | None = None


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[dict]
    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    stream: bool = False
    ignore_eos: bool = False
    stream_options: dict | None = None


def build_app(client: EngineClient, tokenizer, model_name: str) -> FastAPI:
    app = FastAPI(title="mini-vllm")

    @app.on_event("startup")
    async def _start():
        client.attach(asyncio.get_running_loop())

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    def params_of(req) -> SamplingParams:
        return SamplingParams(max_tokens=req.max_tokens, temperature=req.temperature,
                              top_p=req.top_p, ignore_eos=req.ignore_eos)

    def usage(info):
        p, c = info["prompt_tokens"], info["completion_tokens"]
        return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}

    async def respond(req, prompt_ids, chat: bool):
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:16]
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"
        gen = client.generate(prompt_ids, params_of(req))

        def choice(text, finish):
            if chat:
                key = "delta" if req.stream else "message"
                return {"index": 0, key: {"role": "assistant", "content": text},
                        "finish_reason": finish}
            return {"index": 0, "text": text, "finish_reason": finish}

        if not req.stream:
            ids = []
            async for kind, payload in gen:
                if kind == "token":
                    ids.append(payload)
                else:
                    text = tokenizer.decode(ids, skip_special_tokens=True)
                    return {"id": rid, "object": obj, "created": created, "model": model_name,
                            "choices": [choice(text, payload["finish_reason"])],
                            "usage": usage(payload)}

        include_usage = bool((req.stream_options or {}).get("include_usage"))

        async def sse():
            detok = Detokenizer(tokenizer)
            chunk_obj = obj + (".chunk" if chat else "")
            async for kind, payload in gen:
                if kind == "token":
                    body = {"id": rid, "object": chunk_obj, "created": created,
                            "model": model_name, "choices": [choice(detok.add(payload), None)]}
                else:  # done
                    body = {"id": rid, "object": chunk_obj, "created": created,
                            "model": model_name,
                            "choices": [choice("", payload["finish_reason"])]}
                    if include_usage:
                        body["usage"] = usage(payload)
                yield f"data: {json.dumps(body)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        prompt_ids = req.prompt if isinstance(req.prompt, list) else tokenizer(req.prompt).input_ids
        return await respond(req, prompt_ids, chat=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest):
        text = tokenizer.apply_chat_template(req.messages, add_generation_prompt=True,
                                             tokenize=False)
        return await respond(req, tokenizer(text).input_ids, chat=True)

    return app


def main():
    ap = argparse.ArgumentParser(description="mini-vllm OpenAI-compatible server")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--kv-cache-gb", type=float, default=2.0)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--no-cuda-graph", action="store_true")
    args = ap.parse_args()

    client = EngineClient(dict(model_name=args.model, kv_cache_gb=args.kv_cache_gb,
                               max_num_seqs=args.max_num_seqs,
                               max_model_len=args.max_model_len,
                               use_cuda_graph=not args.no_cuda_graph))
    client.start()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    uvicorn.run(build_app(client, tokenizer, args.model), host=args.host, port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
