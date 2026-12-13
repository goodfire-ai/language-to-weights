#!/usr/bin/env python3
"""Insight-injecting HTTP proxy between the verifiers interception endpoint and SGLang.

Routes (the eval's --client.base-url points at one of these, verifiers appends /chat/completions):
  /e/{engine}/b/{block}/v1/...   -> upstream engine `engine` (index into --upstreams), insight
                                    block `block` injected
  /e/{engine}/v1/...             -> same engine, NO injection (base / bare evaluations)
Control:
  POST /_core/block  {"id": "...", "text": "..."}   register/replace a block (the rendered
                                                    "LESSONS ..." text)
  GET  /_core/stats                                  counters
Injection rule (one mechanism for every env): if the first message is a system message, the block is
appended to it; otherwise the block is appended to the FIRST user message. The env loops resend the
whole conversation every turn, so the block stays in context for the episode. The rest of the
request (sampling, tools, prior turns) is forwarded as received and the response is returned as
received, except that --extra-instruction appends a fixed paragraph before the block and
--harmony-repair converts raw harmony tool calls in a response into tool_calls. Every request is
logged as one JSONL row (session id = verifiers' X-Session-ID header,
block id, message count, injected flag, upstream status, usage); with --dump-dir the full rewritten
request body and the response are written per call. With --expect-sampling every chat request is
compared with the given sampling settings: the row records the result and /_core/stats counts the
requests that differ.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import aiohttp
from aiohttp import web

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harmony_lenient import repair_chat_completion, tool_names_from_request  # noqa: E402

HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive", "accept-encoding"}


def carries(seen, expected) -> bool:
    """True if a request value equals the expected one; for a table, if it holds every expected
    entry."""
    if isinstance(expected, dict):
        return isinstance(seen, dict) and all(carries(seen.get(k), v) for k, v in expected.items())
    return seen == expected


def inject(body: dict, block: str) -> bool:
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs or not block:
        return False
    target = None
    if isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
        target = msgs[0]
    else:
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "user":
                target = m
                break
    if target is None:
        return False
    c = target.get("content")
    if isinstance(c, str):
        target["content"] = c.rstrip() + "\n\n" + block
    elif isinstance(c, list):
        c.append({"type": "text", "text": "\n\n" + block})
    else:
        target["content"] = block
    return True


class Proxy:
    def __init__(
        self,
        upstreams: list[str],
        log_path: str,
        dump_dir: str | None,
        harmony_repair: bool = False,
        extra: str | None = None,
        expect_sampling: dict | None = None,
    ):
        self.upstreams = [u.rstrip("/") for u in upstreams]
        # optional fixed paragraph appended to EVERY episode call (system msg, else first user msg),
        # BEFORE any insight block
        self.extra = (extra or "").strip() or None
        # gpt-oss only: lenient harmony parse of raw tool calls (OFF by default)
        self.harmony_repair = harmony_repair
        # sampling settings every chat request is expected to carry (the config's [sampling] table)
        self.expect_sampling = expect_sampling or {}
        self.blocks: dict[str, str] = {}
        self.log = open(log_path, "a", buffering=1)
        self.dump_dir = dump_dir
        self.stats = {
            "requests": 0,
            "injected": 0,
            "errors": 0,
            "repaired": 0,
            "unrepaired": 0,
            "sampling_checked": 0,
            "sampling_differs": 0,
            "by_block": {},
        }
        self.n = 0
        self.session: aiohttp.ClientSession | None = None

    async def start(self):
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_read=None),
            connector=aiohttp.TCPConnector(limit=0),
        )

    def _log(self, row: dict):
        self.log.write(json.dumps(row) + "\n")

    async def set_block(self, request: web.Request):
        d = await request.json()
        self.blocks[str(d["id"])] = str(d.get("text") or "")
        self._log(
            {
                "type": "block",
                "id": d["id"],
                "chars": len(self.blocks[str(d["id"])]),
                "ts": time.time(),
            }
        )
        return web.json_response({"ok": True, "blocks": len(self.blocks)})

    async def get_stats(self, request: web.Request):
        return web.json_response(self.stats)

    async def forward(self, request: web.Request):
        eng = int(request.match_info["engine"])
        block_id = request.match_info.get("block")
        tail = request.match_info["tail"]
        if eng < 0 or eng >= len(self.upstreams):
            return web.json_response({"error": f"no engine {eng}"}, status=404)
        url = f"{self.upstreams[eng]}/{tail}"
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
        raw = await request.read()
        injected, body, n_msgs = False, None, None
        if request.method == "POST" and raw:
            try:
                body = json.loads(raw)
            except Exception:
                body = None
        if isinstance(body, dict):
            n_msgs = len(body.get("messages") or [])
            if self.extra:
                # extra paragraph first, so the order is task prompt -> extra paragraph
                # -> insight block
                inject(body, self.extra)
            if block_id is not None:
                text = self.blocks.get(block_id)
                if text is None:
                    return web.json_response({"error": f"unknown block {block_id}"}, status=404)
                injected = inject(body, text)
            raw = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        self.n += 1
        seq = self.n
        sid = request.headers.get("X-Session-ID")
        row = {
            "type": "call",
            "seq": seq,
            "ts": time.time(),
            "engine": eng,
            "block": block_id,
            "session": sid,
            "extra": bool(self.extra),
            "n_msgs": n_msgs,
            "injected": injected,
            "path": tail,
            "stream": bool(isinstance(body, dict) and body.get("stream")),
        }
        if self.expect_sampling and isinstance(body, dict) and body.get("messages"):
            row["sampling_ok"] = all(
                carries(body.get(k), v) for k, v in self.expect_sampling.items()
            )
            self.stats["sampling_checked"] += 1
            if not row["sampling_ok"]:
                self.stats["sampling_differs"] += 1
                row["sampling_seen"] = {k: body.get(k) for k in self.expect_sampling}
        self.stats["requests"] += 1
        self.stats["injected"] += int(injected)
        if block_id is not None:
            self.stats["by_block"][block_id] = self.stats["by_block"].get(block_id, 0) + 1
        if self.dump_dir and isinstance(body, dict):
            with open(os.path.join(self.dump_dir, f"req_{seq:07d}.json"), "w") as f:
                json.dump({"session": sid, "block": block_id, "engine": eng, "body": body}, f)
        try:
            async with self.session.request(request.method, url, data=raw, headers=headers) as up:
                row["status"] = up.status
                resp_headers = {k: v for k, v in up.headers.items() if k.lower() not in HOP}
                if row["stream"] or up.headers.get("Content-Type", "").startswith(
                    "text/event-stream"
                ):
                    out = web.StreamResponse(status=up.status, headers=resp_headers)
                    await out.prepare(request)
                    async for chunk in up.content.iter_any():
                        await out.write(chunk)
                    await out.write_eof()
                    self._log(row)
                    return out
                data = await up.read()
                try:
                    j = json.loads(data)
                    if self.harmony_repair and up.status == 200 and isinstance(body, dict):
                        j, actions = repair_chat_completion(j, tool_names_from_request(body))
                        if actions:
                            row["repair"] = actions
                            n_rep = sum(1 for x in actions if x.get("action") == "repaired")
                            self.stats["repaired"] += n_rep
                            self.stats["unrepaired"] += len(actions) - n_rep
                            data = json.dumps(j).encode()
                            resp_headers.pop("Content-Length", None)
                            resp_headers.pop("content-length", None)
                    row["usage"] = j.get("usage")
                    row["finish"] = [c.get("finish_reason") for c in (j.get("choices") or [])]
                    row["tool_calls"] = [
                        len((c.get("message") or {}).get("tool_calls") or [])
                        for c in (j.get("choices") or [])
                    ]
                    if self.dump_dir:
                        with open(os.path.join(self.dump_dir, f"res_{seq:07d}.json"), "w") as f:
                            f.write(data.decode("utf-8", "replace"))
                except Exception:
                    pass
                if up.status >= 400:
                    self.stats["errors"] += 1
                    row["error_body"] = data[:500].decode("utf-8", "replace")
                self._log(row)
                return web.Response(status=up.status, body=data, headers=resp_headers)
        except Exception as e:  # upstream unreachable etc.
            self.stats["errors"] += 1
            row["status"] = 502
            row["exc"] = f"{type(e).__name__}: {e}"[:300]
            self._log(row)
            return web.json_response({"error": row["exc"]}, status=502)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument(
        "--upstreams", required=True, help="comma-separated engine base URLs ending in /v1"
    )
    ap.add_argument("--log", required=True)
    ap.add_argument("--dump-dir", default=None)
    ap.add_argument("--ready-file", default=None)
    ap.add_argument(
        "--harmony-repair",
        action="store_true",
        help="gpt-oss: convert raw harmony tool calls in responses into tool_calls (logged per call)",
    )
    ap.add_argument(
        "--extra-instruction",
        default=None,
        help="file whose text is appended to every episode prompt (off by default)",
    )
    ap.add_argument(
        "--expect-sampling",
        default=None,
        help="JSON object of sampling settings every chat request must carry (checked and logged)",
    )
    a = ap.parse_args()
    if a.dump_dir:
        os.makedirs(a.dump_dir, exist_ok=True)
    extra = open(a.extra_instruction).read() if a.extra_instruction else None
    p = Proxy(
        [u for u in a.upstreams.split(",") if u.strip()],
        a.log,
        a.dump_dir,
        harmony_repair=a.harmony_repair,
        extra=extra,
        expect_sampling=json.loads(a.expect_sampling) if a.expect_sampling else None,
    )
    app = web.Application(client_max_size=1024**3)
    app.on_startup.append(lambda _app: p.start())
    app.router.add_post("/_core/block", p.set_block)
    app.router.add_get("/_core/stats", p.get_stats)
    app.router.add_route("*", "/e/{engine:\\d+}/b/{block}/v1/{tail:.*}", p.forward)
    app.router.add_route("*", "/e/{engine:\\d+}/v1/{tail:.*}", p.forward)

    async def on_ready(_app):
        if a.ready_file:
            with open(a.ready_file, "w") as f:
                f.write(f"http://127.0.0.1:{a.port}\n")

    app.on_startup.append(on_ready)
    web.run_app(app, host="0.0.0.0", port=a.port, print=lambda *x: None, access_log=None)


if __name__ == "__main__":
    main()
