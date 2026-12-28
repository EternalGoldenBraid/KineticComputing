"""Thin MCP (stdio) bridge from any agentic LLM to the `latent-voice-live` daemon.

Talks to the running `latent-voice-live` HTTP server (default `http://127.0.0.1:8765`)
using only stdlib `urllib.request`, keeping `packages/latent_voice/` lightweight and
100% detachable. Supports both `mcp>=2.0` (`MCPServer`) and `mcp 1.x` (`FastMCP`).
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _BaseMCPServer
except ImportError:  # pragma: no cover - fallback for mcp 1.x
    from mcp.server.fastmcp import FastMCP as _BaseMCPServer  # type: ignore[no-redef]


DEFAULT_DAEMON_URL = "http://127.0.0.1:8765"


class DaemonClient:
    """Minimal stdlib HTTP JSON client for the `latent-voice-live` daemon."""

    def __init__(self, base_url: str = DEFAULT_DAEMON_URL, timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(body)
            except json.JSONDecodeError:
                detail = body
            raise RuntimeError(f"latent-voice-live HTTP {exc.code} on {method} {path}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach latent-voice-live daemon at {self.base_url} ({exc.reason}). "
                "Start it first with: uv run latent-voice-live"
            ) from exc

    def get_state(self) -> dict[str, Any]:
        return self._request("GET", "/api/state")

    def list_utterances(self, limit: int = 10) -> dict[str, Any]:
        q = urllib.parse.urlencode({"limit": max(1, int(limit))})
        return self._request("GET", f"/api/utterances?{q}")

    def listen(self, timeout_s: float = 15.0, after_id: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"timeout_s": float(timeout_s)}
        if after_id is not None:
            payload["after_id"] = int(after_id)
        return self._request("POST", "/api/listen", payload, timeout_s=float(timeout_s) + 5.0)

    def speak(
        self,
        x_knots: list[dict[str, Any]],
        duration_s: float = 1.5,
        settle_steps: int = 0,
        learn_weights: bool = False,
    ) -> dict[str, Any]:
        payload = {
            "x_knots": x_knots,
            "duration_s": float(duration_s),
            "settle_steps": int(settle_steps),
            "learn_weights": bool(learn_weights),
        }
        return self._request("POST", "/api/speak", payload, timeout_s=max(20.0, float(duration_s) + 15.0))

    def imitate_last(self, steps: int = 5, use_jacobian: bool = True) -> dict[str, Any]:
        payload = {"steps": int(steps), "use_jacobian": bool(use_jacobian)}
        return self._request("POST", "/api/imitate", payload, timeout_s=30.0)


def create_mcp_server(base_url: str = DEFAULT_DAEMON_URL) -> Any:
    """Create the MCP server exposing live latent audio I/O tools."""
    client = DaemonClient(base_url=base_url)
    mcp = _BaseMCPServer(
        name="latent-voice",
        instructions=(
            "Live latent-space audio I/O over frozen RAVE VCTK.ts (48 kHz, 8D latent, "
            "14-frame / 597 ms reafference) + SensorimotorPCN (16D internal belief x). "
            "Use listen() to hear the user as knot-compressed belief trajectories, "
            "speak() to emit belief knots as live audio with self-hearing feedback, "
            "and imitate_last() to vocally replicate the last human utterance."
        ),
    )

    @mcp.tool()
    def get_state() -> dict[str, Any]:
        """Return live daemon mode, audio/codec/PCN status, and latest utterance summary."""
        return client.get_state()

    @mcp.tool()
    def list_utterances(limit: int = 10) -> dict[str, Any]:
        """Return the most recent recorded human and agent utterances (with knot summaries)."""
        return client.list_utterances(limit=limit)

    @mcp.tool()
    def listen(timeout_s: float = 15.0, after_id: int | None = None) -> dict[str, Any]:
        """Block until the user finishes speaking (via PTT or VAD) and return their belief knots.

        Returns `x_knots` (16D PCN beliefs), `z_knots` (8D RAVE latents), RMS dB, and free energy.
        """
        return client.listen(timeout_s=timeout_s, after_id=after_id)

    @mcp.tool()
    def speak(
        x_knots: list[dict[str, Any]],
        duration_s: float = 1.5,
        settle_steps: int = 0,
        learn_weights: bool = False,
    ) -> dict[str, Any]:
        """Speak live from 16D PCN belief knots `[{"t": 0.0, "x": [16 floats]}, ...]` and self-hear.

        Returns the utterance record including 14-frame-aligned `z_heard_knots`, `pred_error_mse`,
        `cycle_mse`, and `free_energy`.
        """
        return client.speak(
            x_knots=x_knots,
            duration_s=duration_s,
            settle_steps=settle_steps,
            learn_weights=learn_weights,
        )

    @mcp.tool()
    def imitate_last(steps: int = 5, use_jacobian: bool = True) -> dict[str, Any]:
        """Run active-inference vocal imitation on the last heard human utterance and play it live."""
        return client.imitate_last(steps=steps, use_jacobian=use_jacobian)

    return mcp


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="MCP stdio server for latent-voice-live")
    parser.add_argument(
        "--url",
        default=os.environ.get("LATENT_VOICE_URL", DEFAULT_DAEMON_URL),
        help=f"Base URL of running latent-voice-live daemon (default: {DEFAULT_DAEMON_URL})",
    )
    args = parser.parse_args(argv)
    server = create_mcp_server(base_url=args.url)
    server.run(transport="stdio")


if __name__ == "__main__":  # pragma: no cover
    main()
