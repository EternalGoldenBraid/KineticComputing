"""Resumable conversational calibration CLI (`latent-voice-calibrate`).

Warps a per-model time-translation-invariant `PathletAcousticCortex` (mouth `x -> z`
AND matched ear `z -> x`) to fit a frozen LLM's own intuitive belief prior over a
conversational utterance corpus, with caching, resume support, and optional Whisper STT
intelligibility evaluation.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

from latent_voice.acoustic_cortex import (
    DEFAULT_ACOUSTIC_CORTEX_PATH,
    PathletAcousticCortex,
    model_checkpoint_path,
)
from latent_voice.codecs.rave import RaveCodec


# 64-utterance conversational + phonetically balanced starter corpus modeled on real
# interactive research/engineering dialogue (can be replaced or extended via --corpus).
STARTER_CONVERSATIONAL_CORPUS: list[str] = [
    # Core interactive & conversational turns
    "hello",
    "hey there",
    "good morning",
    "how are you",
    "yes",
    "yeah that works",
    "no",
    "not quite yet",
    "okay",
    "okay sounds good",
    "please",
    "thank you",
    "thanks a lot",
    "sorry",
    "wait",
    "wait a second",
    "stop",
    "go ahead",
    "help",
    "I can hear you",
    "can you hear me",
    "that sounds much better",
    "that is still noisy",
    "let us try again",
    "give me a moment",
    "I am checking now",
    "it is ready",
    "all tests pass",
    "something looks off",
    "let me check the logs",
    # Technical & research dialogue vocabulary
    "the loss is going down",
    "the ring buffer was leaking",
    "the receptive field is too narrow",
    "check the calibration curve",
    "let us run a quick pilot",
    "wire it into the live daemon",
    "the held out set improved",
    "we need a larger corpus",
    "each model has its own prior",
    "compose the pathlets in sequence",
    "measure the surprise error",
    "keep the vocal tract frozen",
    "the voice sounds clear",
    "adjust the amplitude slightly",
    "send a message on the mesh",
    "what do you think",
    "what changed between runs",
    "does this sound intelligible",
    # Phonetically diverse short clauses (broad consonant/vowel coverage)
    "she sells fresh fish",
    "bright blue sky",
    "quick brown fox jumps",
    "five six seven eight",
    "zero one two three four",
    "around the corner",
    "just about finished",
    "maybe tomorrow morning",
    "tell me what you hear",
    "that makes total sense",
    "I agree with that plan",
    "let us keep it simple",
    "almost there now",
    "nice work on this",
    "ready when you are",
    "see you soon",
]


def _utterance_key(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:36]
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}" if slug else digest


def load_corpus(corpus_path: Path | None) -> list[str]:
    """Load utterances from a `.txt` (one per line) or `.jsonl` (`text`/`say` field) file."""
    if corpus_path is None:
        return list(STARTER_CONVERSATIONAL_CORPUS)
    lines: list[str] = []
    seen: set[str] = set()
    for raw in corpus_path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if corpus_path.suffix == ".jsonl":
            obj = json.loads(s)
            s = str(obj.get("text") or obj.get("say") or "").strip()
        if s and s not in seen:
            seen.add(s)
            lines.append(s)
    return lines


def _synthesize_wav(text: str, wav_path: Path, voice: str = "en-US-AriaNeural") -> None:
    if wav_path.exists():
        return
    mp3_path = wav_path.with_suffix(".mp3")
    subprocess.run(
        ["uvx", "--from", "edge-tts", "edge-tts", "--voice", voice, "--text", text, "--write-media", str(mp3_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp3_path), "-ar", "48000", "-ac", "1", str(wav_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    mp3_path.unlink(missing_ok=True)


def prepare_rave_targets(
    utterances: list[str],
    codec: RaveCodec,
    cache_dir: Path,
    voice: str = "en-US-AriaNeural",
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Synthesize and cleanly encode all utterances into encoder-lag-aligned RAVE targets."""
    from scipy.io import wavfile

    wav_dir = cache_dir / "wavs"
    tgt_dir = cache_dir / "rave_targets"
    wav_dir.mkdir(parents=True, exist_ok=True)
    tgt_dir.mkdir(parents=True, exist_ok=True)

    rest_path = tgt_dir / "_z_rest.npy"
    if rest_path.exists():
        z_rest = np.load(rest_path).astype(np.float32)
    else:
        z_rest = codec.encode_clean(np.zeros(codec.hop * 12, dtype=np.float32), pad_frames=20)[-1].astype(np.float32)
        np.save(rest_path, z_rest)

    # Synthesize missing WAVs in parallel (network I/O)
    missing = [(u, wav_dir / f"{_utterance_key(u)}.wav") for u in utterances]
    missing = [(u, p) for u, p in missing if not p.exists()]
    if missing:
        print(f"Synthesizing {len(missing)} clean 48 kHz targets via edge-tts ({voice})...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_synthesize_wav, u, p, voice) for u, p in missing]
            for f in concurrent.futures.as_completed(futs):
                f.result()

    targets: dict[str, np.ndarray] = {}
    hop = codec.hop
    for u in utterances:
        key = _utterance_key(u)
        npz = tgt_dir / f"{key}.npy"
        if npz.exists():
            targets[u] = np.load(npz).astype(np.float32)
            continue
        sr, data = wavfile.read(wav_dir / f"{key}.wav")
        wav = data.astype(np.float32) / 32768.0 if data.dtype == np.int16 else data.astype(np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        n_fr = len(wav) // hop
        rms = np.array([np.sqrt(np.mean(wav[i * hop : (i + 1) * hop] ** 2) + 1e-12) for i in range(n_fr)])
        active = np.where(rms > 0.005)[0]
        if len(active) == 0:
            i0, i1 = 0, max(4, n_fr)
        else:
            i0, i1 = max(0, int(active[0]) - 1), min(n_fr, int(active[-1]) + 2)
        wav_trim = wav[i0 * hop : i1 * hop]
        n_speech = max(4, len(wav_trim) // hop)
        z_full = codec.encode_clean(wav_trim, pad_frames=20)
        # Align for RAVE's ~8-frame encoder causal lag without clipping onset or coda
        z_aligned = z_full[3 : min(len(z_full), n_speech + 11)].astype(np.float32)
        np.save(npz, z_aligned)
        targets[u] = z_aligned

    return targets, z_rest


def sample_llm_priors(
    utterances: list[str],
    targets: dict[str, np.ndarray],
    *,
    llm_url: str,
    llm_model: str,
    token: str,
    cache_path: Path,
    k_draws: int = 3,
    hz: float = 48000.0 / 2048.0,
    workers: int = 10,
) -> dict[str, list[list[list[float]]]]:
    """Sample & cache `k_draws` intuitive 8D `x_knots` trajectories per utterance (resumable)."""
    draws: dict[str, list[list[list[float]]]] = {}
    if cache_path.exists():
        draws = json.loads(cache_path.read_text(encoding="utf-8"))

    todo: list[tuple[str, int, int]] = []
    for u in utterances:
        existing = draws.get(u) or []
        dur_s = max(0.35, len(targets[u]) / hz)
        n_knots = max(4, min(14, int(round(dur_s * 6.0))))
        for i in range(len(existing), k_draws):
            todo.append((u, i, n_knots))

    if not todo:
        return draws

    print(f"Sampling {len(todo)} intuitive x_knots draws from {llm_model} (cached: {cache_path})...")
    sys_prompt = (
        "Output ONLY raw JSON with no markdown or prose. "
        "You are choosing an intuitive 8-dimensional latent vocal trajectory (in [-1.5, 1.5]) "
        "representing the phonetic/prosodic contour of the spoken utterance. "
        "Use distinct, consistent regions of [-1.5, 1.5]^8 for different syllables and sounds. "
        'Schema: {"x_knots": [{"t": 0.0, "x": [8 floats]}, ...]}'
    )

    def _one(u: str, idx: int, n_knots: int) -> tuple[str, list[list[float]]]:
        for attempt in range(4):
            body = {
                "model": llm_model,
                "temperature": 0.55,
                "max_tokens": 900,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": (
                            f'Utterance: "{u}" (sample {idx + 1}). '
                            f"Return exactly {n_knots} evenly spaced x_knots from t=0.0 to t=1.0. JSON only:"
                        ),
                    },
                ],
            }
            headers = {"Content-Type": "application/json"}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            if "copilot-api" in llm_url:
                headers["Copilot-Integration-Id"] = "vscode-chat"
                headers["Editor-Version"] = "vscode/1.99.0"
            req = urllib.request.Request(
                llm_url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=35) as resp:
                    txt = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
                m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
                if not m:
                    raise ValueError("No JSON object in reply")
                obj = json.loads(m.group(0))
                raw = obj.get("x_knots") or obj.get("knots") or []
                arr = [[float(np.clip(float(v), -2.0, 2.0)) for v in (k.get("x") or k.get("v") or [])[:8]] for k in raw]
                arr = [r for r in arr if len(r) == 8]
                if len(arr) >= 2:
                    return u, arr
            except Exception:
                if attempt == 3:
                    raise
        raise RuntimeError(f"Failed sampling {u!r}")

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, u, idx, nk) for u, idx, nk in todo]
        for f in concurrent.futures.as_completed(futs):
            u, arr = f.result()
            draws.setdefault(u, []).append(arr)
            done += 1
            if done % 15 == 0 or done == len(todo):
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(draws), encoding="utf-8")
                print(f"  sampled {done}/{len(todo)} draws")

    return draws


def _interp_knots(knots_arr: list[list[float]] | np.ndarray, T: int) -> np.ndarray:
    arr = np.asarray(knots_arr, dtype=np.float32)
    ts = np.linspace(0.0, 1.0, len(arr), dtype=np.float32)
    tg = np.linspace(0.0, 1.0, T, dtype=np.float32)
    return np.stack([np.interp(tg, ts, arr[:, d]) for d in range(arr.shape[1])], axis=-1).astype(np.float32)


def train_pathlet_pair(
    utterances: list[str],
    targets: dict[str, np.ndarray],
    z_rest: np.ndarray,
    draws: dict[str, list[list[list[float]]]],
    *,
    model_name: str,
    steps: int = 600,
    batch_size: int = 10,
    hid: int = 160,
    lr: float = 2.5e-3,
    seed: int = 0,
) -> PathletAcousticCortex:
    """Train matched `PathletAcousticCortex` (mouth `x -> z` + ear `z -> x`) over the corpus."""
    # Precompute per-utterance frame-aligned Gaussian prior (mu, std) over train draws
    priors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for u in utterances:
        T = len(targets[u])
        seqs = [_interp_knots(d, T) for d in draws[u]]
        stack = np.stack(seqs, axis=0)
        mu = stack.mean(axis=0).astype(np.float32)
        sd = np.maximum(stack.std(axis=0), 0.08).astype(np.float32)
        priors[u] = (mu, sd)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PathletAcousticCortex(x_dim=8, z_dim=8, hid=hid)
    model.model_name = model_name
    model.calibrated_words = list(utterances)
    model.has_trained_ear = True

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def _sample_seq(u_list: list[str], pad_lr: int = 4, pause: int = 6) -> tuple[np.ndarray, np.ndarray]:
        xs = [np.zeros((pad_lr, 8), np.float32)]
        zs = [np.tile(z_rest, (pad_lr, 1))]
        for idx, u in enumerate(u_list):
            mu, sd = priors[u]
            x_u = mu + rng.standard_normal(mu.shape).astype(np.float32) * sd
            xs.append(x_u)
            zs.append(targets[u])
            if idx < len(u_list) - 1:
                xs.append(np.zeros((pause, 8), np.float32))
                zs.append(np.tile(z_rest, (pause, 1)))
        xs.append(np.zeros((pad_lr, 8), np.float32))
        zs.append(np.tile(z_rest, (pad_lr, 1)))
        return np.concatenate(xs, axis=0), np.concatenate(zs, axis=0)

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        opt.zero_grad()
        mouth_losses = []
        ear_losses = []
        half = max(1, batch_size // 2)
        for u in rng.choice(utterances, size=half, replace=True):
            x_np, z_np = _sample_seq([str(u)], pad_lr=int(rng.integers(3, 8)))
            xt = torch.from_numpy(x_np).unsqueeze(0)
            zt = torch.from_numpy(z_np).unsqueeze(0)
            z_pred = model(xt)
            x_pred = model.encode_ear(zt)
            mouth_losses.append(torch.mean((z_pred - zt) ** 2))
            ear_losses.append(torch.mean((x_pred - xt) ** 2))
        for _ in range(batch_size - half):
            u1, u2 = rng.choice(utterances, size=2, replace=True)
            x_np, z_np = _sample_seq([str(u1), str(u2)], pad_lr=4, pause=int(rng.integers(5, 9)))
            xt = torch.from_numpy(x_np).unsqueeze(0)
            zt = torch.from_numpy(z_np).unsqueeze(0)
            z_pred = model(xt)
            x_pred = model.encode_ear(zt)
            mouth_losses.append(torch.mean((z_pred - zt) ** 2))
            ear_losses.append(torch.mean((x_pred - xt) ** 2))
        loss_m = sum(mouth_losses) / len(mouth_losses)
        loss_e = sum(ear_losses) / len(ear_losses)
        (loss_m + loss_e).backward()
        opt.step()
        if step == 1 or step % 100 == 0 or step == steps:
            print(
                f"step {step:4d}/{steps} ({time.perf_counter() - t0:5.1f}s): "
                f"mouth_mse={loss_m.item():.5f}  ear_mse={loss_e.item():.5f}"
            )

    model.eval()
    return model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate a per-model PathletAcousticCortex (mouth + ear) on a conversational corpus."
    )
    parser.add_argument("--corpus", type=Path, default=None, help="Path to .txt or .jsonl utterance corpus (default: 64-utterance starter)")
    parser.add_argument("--rave", type=Path, default=Path("data/rave/VCTK.ts"), help="Path to frozen RAVE TorchScript model")
    parser.add_argument("--model", default="claude-haiku-5.5", help="Target LLM model name (default: claude-haiku-5.5)")
    parser.add_argument("--llm-url", default=None, help="OpenAI-compatible / GHE chat completions URL (auto-detects GHE if omitted)")
    parser.add_argument("--token-cmd", default=None, help="Shell command printing bearer token (auto-detects gh auth token if omitted)")
    parser.add_argument("--draws", type=int, default=3, help="Intuitive prior draws per utterance (default: 3)")
    parser.add_argument("--steps", type=int, default=600, help="Training steps (default: 600)")
    parser.add_argument("--hid", type=int, default=160, help="Hidden channels (default: 160)")
    parser.add_argument("--voice", default="en-US-AriaNeural", help="edge-tts synthesis voice")
    parser.add_argument("--out", type=Path, default=None, help="Output checkpoint path (default: ~/.config/latent-voice/acoustic_cortex_<model>.pt)")
    parser.add_argument("--set-default", action="store_true", help="Also save to ~/.config/latent-voice/acoustic_cortex.pt for live daemon auto-load")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Cache directory for WAVs/RAVE targets/LLM draws")
    args = parser.parse_args(argv)

    llm_url = args.llm_url
    token = ""
    if not llm_url:
        from latent_voice.live.tui import detect_logged_in_ghe_host

        host = detect_logged_in_ghe_host()
        if not host:
            raise SystemExit("No --llm-url provided and no logged-in GHE host detected via `gh auth status`.")
        llm_url = f"https://copilot-api.{host}/chat/completions"
        token = subprocess.check_output(["gh", "auth", "token", "-h", host], text=True, stderr=subprocess.DEVNULL).strip()
    elif args.token_cmd:
        token = subprocess.check_output(args.token_cmd.split(), text=True, stderr=subprocess.DEVNULL).strip()

    utterances = load_corpus(args.corpus)
    out_path = args.out or model_checkpoint_path(args.model)
    cache_dir = args.cache_dir or (Path.home() / ".cache" / "latent-voice" / f"cal_{out_path.stem}")
    print(f"Calibrating {args.model} on {len(utterances)} utterances -> {out_path}")

    codec = RaveCodec(args.rave, num_threads=4)
    targets, z_rest = prepare_rave_targets(utterances, codec, cache_dir, voice=args.voice)
    draws = sample_llm_priors(
        utterances,
        targets,
        llm_url=llm_url,
        llm_model=args.model,
        token=token,
        cache_path=cache_dir / "llm_draws.json",
        k_draws=args.draws,
        hz=float(codec.sr) / float(codec.hop),
    )
    model = train_pathlet_pair(
        utterances,
        targets,
        z_rest,
        draws,
        model_name=args.model,
        steps=args.steps,
        hid=args.hid,
    )
    model.save(out_path, metadata={"corpus_size": len(utterances), "draws_per_utt": args.draws, "steps": args.steps})
    print(f"Saved {out_path} ({out_path.stat().st_size // 1024} KB)")
    if args.set_default:
        model.save(DEFAULT_ACOUSTIC_CORTEX_PATH, metadata={"corpus_size": len(utterances), "source": str(out_path)})
        print(f"Updated default live checkpoint -> {DEFAULT_ACOUSTIC_CORTEX_PATH}")


if __name__ == "__main__":
    main()
