"""Local HTTP + WebSocket daemon for `latent_voice` live audio I/O.

Serves the single-file live visual studio UI at `/` and exposes a clean JSON/WS
API at `/api/*` and `/ws` for both the browser UI and external MCP/LLM bridges.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from .audio import AudioConfig, DuplexAudioStream
from .cortex import AutoReplyCortex
from .mesh import MeshBridge
from .runtime import LiveLatentEngine, load_pcn_checkpoint

_UI_HTML_PATH = Path(__file__).with_name("ui.html")


def create_app(
    engine: LiveLatentEngine,
    manage_lifecycle: bool = True,
    cortex: AutoReplyCortex | None = None,
    mesh: MeshBridge | None = None,
) -> Starlette:
    """Create the Starlette ASGI app bound to `engine`, `AutoReplyCortex`, and optional `MeshBridge`."""
    cortex = cortex or AutoReplyCortex(engine, mode="off")
    clients: set[asyncio.Queue[dict[str, Any]]] = set()
    loop_holder: dict[str, asyncio.AbstractEventLoop | None] = {"loop": None}

    def _on_mesh_message(msg: dict[str, Any]) -> None:
        sender = f"{msg['sender_repo']} ({msg['sender_session_id'][:8]})"
        text = f"[mesh from {sender}] {msg['content']}"
        if cortex.mode == "llm":
            try:
                reply = cortex.chat(text)
                if mesh_bridge.connected and reply.get("text"):
                    mesh_bridge.send(
                        to=msg["sender_session_id"],
                        content=reply["text"],
                        original_message_id=msg["message_id"],
                    )
            except Exception:
                cortex._append_chat(role="user", kind="mesh", text=text)
        else:
            cortex._append_chat(role="user", kind="mesh", text=text)

    mesh_bridge = mesh if mesh is not None else MeshBridge(on_message=_on_mesh_message)
    cortex.mesh_bridge = mesh_bridge

    def _on_event(payload: dict[str, Any]) -> None:
        loop = loop_holder["loop"]
        if loop is None or loop.is_closed():
            return

        def _dispatch() -> None:
            for q in list(clients):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(payload)
                except asyncio.QueueFull:
                    pass

        loop.call_soon_threadsafe(_dispatch)

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        loop_holder["loop"] = asyncio.get_running_loop()
        engine.subscribe(_on_event)
        engine.subscribe(cortex.on_event)
        if manage_lifecycle:
            engine.start()
            mesh_bridge.start()
        try:
            yield
        finally:
            engine.unsubscribe(cortex.on_event)
            engine.unsubscribe(_on_event)
            if manage_lifecycle:
                mesh_bridge.stop()
                engine.stop()

    async def index(_request: Request) -> HTMLResponse:
        return HTMLResponse(_UI_HTML_PATH.read_text(encoding="utf-8"))

    async def api_state(_request: Request) -> JSONResponse:
        st = engine.get_state()
        st["cortex"] = cortex.get_status()
        st["mesh"] = mesh_bridge.get_status()
        return JSONResponse(st)

    async def api_mesh(request: Request) -> JSONResponse:
        if request.method == "GET":
            return JSONResponse(mesh_bridge.get_status())
        body = await request.json() if await request.body() else {}
        to = str(body.get("to") or "").strip()
        content = str(body.get("content") or "").strip()
        priority = str(body.get("priority") or "normal")
        if not to or not content:
            return JSONResponse({"error": "to and content are required"}, status_code=400)
        res = await asyncio.to_thread(mesh_bridge.send, to=to, content=content, priority=priority)
        if "error" in res:
            return JSONResponse(res, status_code=400)
        return JSONResponse(res)

    async def api_cortex(request: Request) -> JSONResponse:
        body = await request.json() if await request.body() else {}
        try:
            status = cortex.configure(
                mode=body.get("mode"),
                llm_url=body.get("llm_url"),
                llm_model=body.get("llm_model"),
                token_cmd=body.get("token_cmd"),
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({"cortex": status})

    async def api_utterances(request: Request) -> JSONResponse:
        limit = int(request.query_params.get("limit", "20"))
        return JSONResponse({"utterances": engine.recent_utterances(limit=limit)})

    async def api_ptt(request: Request) -> JSONResponse:
        body = await request.json()
        active = bool(body.get("active", False))
        state = await asyncio.to_thread(engine.set_ptt, active)
        return JSONResponse(state)

    async def api_vad(request: Request) -> JSONResponse:
        body = await request.json()
        enabled = bool(body.get("enabled", False))
        thresh = body.get("threshold_db")
        state = await asyncio.to_thread(
            engine.set_vad, enabled, float(thresh) if thresh is not None else None
        )
        return JSONResponse(state)

    async def api_listen(request: Request) -> JSONResponse:
        body = await request.json() if await request.body() else {}
        timeout_s = float(body.get("timeout_s", 15.0))
        after_id = body.get("after_id")
        rec = await asyncio.to_thread(
            engine.wait_for_utterance,
            timeout_s,
            int(after_id) if after_id is not None else None,
        )
        if rec is None:
            return JSONResponse({"utterance": None, "timeout": True})
        return JSONResponse({"utterance": rec.to_dict(), "timeout": False})

    async def api_speak(request: Request) -> JSONResponse:
        body = await request.json()
        x_knots = body.get("x_knots", [])
        duration_s = float(body.get("duration_s", 1.5))
        settle_steps = int(body.get("settle_steps", 0))
        learn_weights = bool(body.get("learn_weights", False))
        try:
            rec = await asyncio.to_thread(
                engine.speak_knots,
                x_knots,
                duration_s,
                settle_steps,
                learn_weights,
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({"utterance": rec.to_dict()})

    async def api_chat(request: Request) -> JSONResponse:
        body = await request.json()
        text = str(body.get("text") or "").strip()
        if not text:
            return JSONResponse({"error": "text is required"}, status_code=400)
        try:
            reply = await asyncio.to_thread(cortex.chat, text)
        except (ValueError, RuntimeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=502)
        return JSONResponse({"reply": reply, "cortex": cortex.get_status()})

    async def api_imitate(request: Request) -> JSONResponse:
        body = await request.json() if await request.body() else {}
        steps = int(body.get("steps", 5))
        use_jacobian = bool(body.get("use_jacobian", True))
        try:
            rec = await asyncio.to_thread(engine.imitate_last, steps, use_jacobian)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({"utterance": rec.to_dict()})

    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
        clients.add(q)
        st = engine.get_state()
        st["cortex"] = cortex.get_status()
        await ws.send_json(
            {
                "kind": "init",
                "state": st,
                "utterances": engine.recent_utterances(limit=12),
            }
        )

        async def _sender() -> None:
            while True:
                msg = await q.get()
                await ws.send_json(msg)

        sender_task = asyncio.create_task(_sender())
        try:
            while True:
                cmd = await ws.receive_json()
                ctype = cmd.get("type")
                if ctype == "ptt":
                    await asyncio.to_thread(engine.set_ptt, bool(cmd.get("active", False)))
                elif ctype == "vad":
                    thresh = cmd.get("threshold_db")
                    await asyncio.to_thread(
                        engine.set_vad,
                        bool(cmd.get("enabled", False)),
                        float(thresh) if thresh is not None else None,
                    )
                elif ctype == "imitate":
                    steps = int(cmd.get("steps", 5))
                    try:
                        await asyncio.to_thread(engine.imitate_last, steps, True)
                    except ValueError as exc:
                        await ws.send_json({"kind": "error", "message": str(exc)})
                elif ctype == "speak":
                    try:
                        await asyncio.to_thread(
                            engine.speak_knots,
                            cmd.get("x_knots", []),
                            float(cmd.get("duration_s", 1.2)),
                            int(cmd.get("settle_steps", 0)),
                            bool(cmd.get("learn_weights", False)),
                        )
                    except ValueError as exc:
                        await ws.send_json({"kind": "error", "message": str(exc)})
                elif ctype == "cortex":
                    try:
                        status = cortex.configure(
                            mode=cmd.get("mode"),
                            llm_url=cmd.get("llm_url"),
                            llm_model=cmd.get("llm_model"),
                        )
                        await ws.send_json({"kind": "cortex", "cortex": status})
                    except ValueError as exc:
                        await ws.send_json({"kind": "error", "message": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            sender_task.cancel()
            clients.discard(q)

    return Starlette(
        routes=[
            Route("/", index, methods=["GET"]),
            Route("/api/state", api_state, methods=["GET"]),
            Route("/api/cortex", api_cortex, methods=["POST"]),
            Route("/api/chat", api_chat, methods=["POST"]),
            Route("/api/mesh", api_mesh, methods=["GET", "POST"]),
            Route("/api/utterances", api_utterances, methods=["GET"]),
            Route("/api/ptt", api_ptt, methods=["POST"]),
            Route("/api/vad", api_vad, methods=["POST"]),
            Route("/api/listen", api_listen, methods=["POST"]),
            Route("/api/speak", api_speak, methods=["POST"]),
            Route("/api/imitate", api_imitate, methods=["POST"]),
            WebSocketRoute("/ws", ws_endpoint),
        ],
        lifespan=lifespan,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run the standalone latent_voice live audio I/O daemon & web UI."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("data/rave/VCTK.ts"),
        help="Path to TorchScript RAVE model (default: data/rave/VCTK.ts)",
    )
    parser.add_argument(
        "--pcn",
        type=Path,
        default=Path("packages/latent_voice/checkpoints/pcn_beat_m1.pt"),
        help="Path to SensorimotorPCN checkpoint",
    )
    parser.add_argument(
        "--acoustic-cortex",
        type=Path,
        default=None,
        help="Path to calibrated GlobalAcousticCortex checkpoint (auto-loads ~/.config/latent-voice/acoustic_cortex.pt if present)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--vad", action="store_true", help="Enable VAD on startup")
    parser.add_argument("--vad-db", type=float, default=-36.0)
    parser.add_argument(
        "--auto-reply",
        choices=("off", "reflex", "imitate", "llm"),
        default="reflex",
        help="Direct zero-harness cortex auto-reply mode (default: reflex)",
    )
    parser.add_argument("--llm-url", default=None, help="OpenAI-compatible / GHE / Ollama chat completions URL")
    parser.add_argument("--llm-model", default=None, help="Model name for --auto-reply=llm")
    parser.add_argument(
        "--token-cmd",
        default=None,
        help="Runtime command printing a bearer token (e.g. 'gh auth token -h your-ghe.example.com')",
    )
    parser.add_argument("--no-stream", action="store_true", help="Disable SSE streaming for --auto-reply=llm")
    parser.add_argument("--dummy-audio", action="store_true", help="Run without PortAudio")
    parser.add_argument("--input-device", default=None)
    parser.add_argument("--output-device", default=None)
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args(argv)

    if args.list_devices:
        for d in DuplexAudioStream.list_devices():
            print(f"[{d['index']:2d}] {d['name']} (in={d['in']}, out={d['out']}, sr={d['sr']:.0f})")
        return

    from latent_voice.acoustic_cortex import DEFAULT_ACOUSTIC_CORTEX_PATH, load_acoustic_cortex
    from latent_voice.codecs.rave import RaveCodec
    import uvicorn

    codec = RaveCodec(args.model, num_threads=args.threads)
    pcn = load_pcn_checkpoint(args.pcn)
    ac_path = args.acoustic_cortex if args.acoustic_cortex is not None else DEFAULT_ACOUSTIC_CORTEX_PATH
    acoustic_cortex = None
    if ac_path and Path(ac_path).exists():
        acoustic_cortex = load_acoustic_cortex(ac_path)
    audio = DuplexAudioStream(
        AudioConfig(
            sr=codec.sr,
            hop=codec.hop,
            input_device=args.input_device,
            output_device=args.output_device,
            dummy=args.dummy_audio,
        )
    )
    engine = LiveLatentEngine(
        codec=codec,
        pcn=pcn,
        audio=audio,
        vad_enabled=args.vad,
        vad_threshold_db=args.vad_db,
        acoustic_cortex=acoustic_cortex,
        acoustic_cortex_path=ac_path if acoustic_cortex is not None else None,
    )
    cortex = AutoReplyCortex(
        engine=engine,
        mode=args.auto_reply,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        token_cmd=args.token_cmd,
        stream=not args.no_stream,
    )
    app = create_app(engine, manage_lifecycle=True, cortex=cortex)
    print(f"latent-voice-live running at http://{args.host}:{args.port} (auto-reply={args.auto_reply})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
