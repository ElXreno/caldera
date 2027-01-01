#!/usr/bin/env python3
import argparse
import base64
import concurrent.futures
import http.client
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import zlib
from pathlib import Path

LOAD_LOG_RE = re.compile(
    r"\[(?:registry|serve)\].*?loaded\s+model=\"([^\"]+)\".*?\bload_s=([0-9.]+)\s+load_gb_s=([0-9.]+)"
)
SERVE_SINGLE_LOAD_RE = re.compile(
    r"\[serve\].*?model=\"([^\"]+)\".*?\bload_s=([0-9.]+)\s+load_gb_s=([0-9.]+)"
)

FONT_5X7 = {
    "S": ["01110", "10001", "10000", "01110", "00001", "10001", "01110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
}


def png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_rgb_png(width: int, height: int, rgb: bytearray) -> bytes:
    stride = width * 3
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        raw[y * (stride + 1)] = 0
        raw[y * (stride + 1) + 1 : (y + 1) * (stride + 1)] = rgb[y * stride : (y + 1) * stride]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=1)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", idat)
        + png_chunk(b"IEND", b"")
    )


def make_pattern_png(width: int, height: int, seed: int) -> bytes:
    rgb = bytearray(width * height * 3)
    r0 = (seed * 53 + 29) & 255
    g0 = (seed * 97 + 71) & 255
    b0 = (seed * 131 + 113) & 255
    row_base = bytearray(width * 3)
    for x in range(width):
        row_base[x * 3] = (r0 + (x * 7) // max(width // 32, 1)) & 255
        row_base[x * 3 + 1] = (g0 + (x * 11) // max(width // 32, 1)) & 255
        row_base[x * 3 + 2] = (b0 + (x * 13) // max(width // 32, 1)) & 255
    stride = width * 3
    for y in range(height):
        shift = (y * 3) % stride
        rgb[y * stride : (y + 1) * stride] = row_base[shift:] + row_base[:shift]
    return encode_rgb_png(width, height, rgb)


def make_ui_grounding_png(width: int = 1280, height: int = 720) -> bytes:
    rgb = bytearray(width * height * 3)
    bg_row = bytes([20, 24, 32]) * width
    stride = width * 3
    for y in range(height):
        rgb[y * stride : (y + 1) * stride] = bg_row

    def fill_rect(x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
        r, g, b = color
        x0c = max(0, x0)
        x1c = min(width, x1)
        if x1c <= x0c:
            return
        row_seg = bytes([r, g, b]) * (x1c - x0c)
        for y in range(max(0, y0), min(height, y1)):
            off = y * stride + x0c * 3
            rgb[off : off + len(row_seg)] = row_seg

    def draw_text(cx: int, cy: int, text: str, scale: int, color: tuple[int, int, int]) -> None:
        char_w = 6 * scale
        total_w = len(text) * char_w - scale
        total_h = 7 * scale
        sx = cx - total_w // 2
        sy = cy - total_h // 2
        for idx, ch in enumerate(text):
            glyph = FONT_5X7.get(ch)
            if not glyph:
                continue
            gx = sx + idx * char_w
            for ry, row in enumerate(glyph):
                for rx, bit in enumerate(row):
                    if bit == "1":
                        fill_rect(
                            gx + rx * scale,
                            sy + ry * scale,
                            gx + (rx + 1) * scale,
                            sy + (ry + 1) * scale,
                            color,
                        )

    buttons = [
        (320, 220, 160, 72, (220, 40, 40), "STOP"),
        (960, 220, 160, 72, (40, 190, 70), "START"),
        (320, 520, 160, 72, (45, 110, 230), "NEXT"),
        (960, 520, 160, 72, (220, 190, 35), "SAVE"),
    ]
    for cx, cy, bw, bh, color, label in buttons:
        fill_rect(cx - bw // 2 - 2, cy - bh // 2 - 2, cx + bw // 2 + 2, cy + bh // 2 + 2, (240, 240, 240))
        fill_rect(cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2, color)
        draw_text(cx, cy, label, 4, (255, 255, 255))

    return encode_rgb_png(width, height, rgb)


MINIMAL_LOSSLESS_WEBP = bytes.fromhex(
    "5249464626000000574542505650384c1a0000002f00000010071011118888fe0700"
    "e0f40f010000000000000000"
)


def make_valid_webp() -> bytes:
    header = bytearray(b"RIFF\x00\x00\x00\x00WEBPVP8L\x00\x00\x00\x00")
    payload = bytes([0x2F, 0x00, 0x00, 0x00, 0x00, 0x07, 0x10, 0x11, 0x11, 0x88, 0x88, 0xFE, 0x07, 0x00])
    struct.pack_into("<I", header, 16, len(payload))
    riff_size = 4 + 8 + len(payload) + (len(payload) & 1)
    struct.pack_into("<I", header, 4, riff_size)
    out = bytes(header) + payload
    if len(payload) & 1:
        out += b"\x00"
    return out


def pick_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: dict | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict | None, str]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        headers = {}
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            obj = None
        return resp.status, obj, raw
    finally:
        conn.close()


def stream_openai(
    host: str,
    port: int,
    payload: dict,
    timeout: float = 300.0,
) -> dict:
    req = dict(payload)
    req["stream"] = True
    req.setdefault("stream_options", {"include_usage": True})
    body = json.dumps(req).encode("utf-8")
    t0 = time.monotonic()
    t_first: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: dict[int, dict] = {}
    finish_reason: str | None = None
    usage: dict = {}
    chunks = 0

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "close",
            },
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", errors="replace")
            return {"status": resp.status, "error": err}
        while True:
            raw_line = resp.fp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                txt = delta.get("content")
                if isinstance(txt, str) and txt:
                    if t_first is None:
                        t_first = time.monotonic()
                    content_parts.append(txt)
                    chunks += 1
                rc = delta.get("reasoning_content")
                if isinstance(rc, str) and rc:
                    if t_first is None:
                        t_first = time.monotonic()
                    reasoning_parts.append(rc)
                    chunks += 1
                tcs = delta.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        if t_first is None:
                            t_first = time.monotonic()
                        idx = int(tc.get("index", 0))
                        entry = tool_calls.setdefault(idx, {"name": "", "arguments": ""})
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["arguments"] += fn["arguments"]
                        chunks += 1
    finally:
        conn.close()

    t1 = time.monotonic()
    if t_first is None:
        t_first = t1
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", chunks))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    ttft_s = max(t_first - t0, 1e-6)
    decode_s = max(t1 - t_first, 1e-6)
    dec_toks = max(completion_tokens - 1, 0)
    dec_tok_s = dec_toks / decode_s if dec_toks > 0 else 0.0
    prefill_tok_s = prompt_tokens / ttft_s if prompt_tokens > 0 else 0.0
    return {
        "status": 200,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "dec_tok_s": round(dec_tok_s, 2),
        "prefill_tok_s": round(prefill_tok_s, 2),
        "wall_s": round(t1 - t0, 4),
    }


def stream_anthropic(host: str, port: int, payload: dict, timeout: float = 180.0) -> dict:
    req = dict(payload)
    req["stream"] = True
    body = json.dumps(req).encode("utf-8")
    events: list[str] = []
    text_parts: list[str] = []
    input_json_parts: list[str] = []
    tool_use_names: list[str] = []
    start_usage: dict = {}
    start_model: str | None = None
    usage: dict = {}
    stop_reason: str | None = None

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            "/v1/messages",
            body=body,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "anthropic-version": "2023-06-01",
                "Connection": "close",
            },
        )
        resp = conn.getresponse()
        if resp.status != 200:
            return {"status": resp.status, "error": resp.read().decode("utf-8", errors="replace")}
        cur_ev = ""
        while True:
            raw_line = resp.fp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                cur_ev = line[6:].strip()
                events.append(cur_ev)
            elif line.startswith("data:"):
                try:
                    obj = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    if cur_ev == "message_stop":
                        break
                    continue
                if cur_ev == "message_start":
                    msg = obj.get("message") or {}
                    if isinstance(msg.get("model"), str):
                        start_model = msg["model"]
                    if isinstance(msg.get("usage"), dict):
                        start_usage = dict(msg["usage"])
                        usage.update(msg["usage"])
                elif cur_ev == "content_block_start":
                    cb = obj.get("content_block") or {}
                    if cb.get("type") == "tool_use" and isinstance(cb.get("name"), str):
                        tool_use_names.append(cb["name"])
                elif cur_ev == "content_block_delta":
                    delta = obj.get("delta") or {}
                    if delta.get("type") == "text_delta":
                        text_parts.append(delta.get("text", ""))
                    elif delta.get("type") == "input_json_delta":
                        input_json_parts.append(delta.get("partial_json", ""))
                elif cur_ev == "message_delta":
                    delta = obj.get("delta") or {}
                    if delta.get("stop_reason"):
                        stop_reason = delta["stop_reason"]
                    if isinstance(obj.get("usage"), dict):
                        usage.update(obj["usage"])
                elif cur_ev == "message_stop":
                    break
    finally:
        conn.close()
    return {
        "status": 200,
        "events": events,
        "model": start_model,
        "text": "".join(text_parts),
        "tool_use_names": tool_use_names,
        "input_json_deltas": input_json_parts,
        "start_usage": start_usage,
        "usage": usage,
        "stop_reason": stop_reason,
    }


class ManagedServer:
    def __init__(
        self,
        bin_path: str,
        config_path: str,
        host: str,
        port: int,
        backend: str | None,
    ) -> None:
        self.bin_path = bin_path
        self.config_path = config_path
        self.host = host
        self.port = port
        self.backend = backend
        self.proc: subprocess.Popen[str] | None = None
        self.logs: list[str] = []
        self.lock = threading.Lock()
        self._reader: threading.Thread | None = None

    def start(self) -> None:
        cmd = [
            self.bin_path,
            "serve",
            "--config",
            self.config_path,
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        if self.backend:
            cmd.extend(["--backend", self.backend])
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()

        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early rc={self.proc.returncode}:\n{self.tail_logs(40)}")
            try:
                st, obj, _ = http_json(self.host, self.port, "GET", "/health", timeout=2.0)
                if st == 200 and isinstance(obj, dict) and obj.get("loaded"):
                    return
            except Exception:
                pass
            time.sleep(0.15)
        raise RuntimeError(f"server did not become ready in 180s:\n{self.tail_logs(40)}")

    def _pump(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            with self.lock:
                self.logs.append(line.rstrip("\n"))

    def log_slice(self, start: int = 0) -> list[str]:
        with self.lock:
            return list(self.logs[start:])

    def log_len(self) -> int:
        with self.lock:
            return len(self.logs)

    def tail_logs(self, n: int = 30) -> str:
        with self.lock:
            return "\n".join(self.logs[-n:])

    def stop_sigterm(self, timeout: float = 30.0) -> tuple[bool, int | None, float]:
        if self.proc is None:
            return True, 0, 0.0
        t0 = time.monotonic()
        self.proc.send_signal(signal.SIGTERM)
        try:
            rc = self.proc.wait(timeout=timeout)
            elapsed = time.monotonic() - t0
            self.proc = None
            return rc == 0, rc, elapsed
        except subprocess.TimeoutExpired:
            self.proc.kill()
            rc = self.proc.wait(timeout=5.0)
            elapsed = time.monotonic() - t0
            self.proc = None
            return False, rc, elapsed


def build_long_prompt(target_tokens: int) -> str:
    blocks = []
    for i in range(max(target_tokens // 18, 20)):
        blocks.append(
            f"fn handle_segment_{i:04d}(slot: usize, offset: u64, bytes: usize) -> usize {{ "
            f"(slot * 31 + offset as usize + bytes) ^ 0x{(i * 2654435761) & 0xFFFF:04x} }}\n"
        )
    return (
        "Analyze the Rust segment helper functions below and reply in two concise sentences "
        "stating the name of the first and last function.\n\n```rust\n"
        + "".join(blocks)
        + "```\n"
    )


def build_prefix_turn1() -> str:
    lines = [
        f"Rule {i:03d}: subsystem module_{i:03d} requires checksum verification and bounded retry limit {i % 7 + 1}."
        for i in range(95)
    ]
    return (
        "Memorize the following engineering specification carefully:\n"
        + "\n".join(lines)
        + "\n\nQuestion: What is the retry limit for module_042? Reply concisely."
    )


def run_model_scenarios(
    host: str,
    port: int,
    model_id: str,
    model_cfg: dict,
    server: ManagedServer | None,
    backend: str | None,
    prefill_tokens: int,
    baseline_model: dict | None,
    has_aux: bool,
    aux_cfg: dict,
) -> dict:
    is_cpu = backend == "cpu"
    results: list[dict] = []
    metrics: dict = {"model": model_id}

    def rec(name: str, status: str, detail: str, extra: dict | None = None) -> None:
        item = {"scenario": name, "status": status, "detail": detail}
        if extra:
            item.update(extra)
        results.append(item)
        print(f"[{model_id}] [{status:<4}] {name:<26} {detail}", flush=True)

    log_start = server.log_len() if server else 0
    r_probe = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with the single word READY."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
        timeout=300.0,
    )
    st_tel, tel, _ = http_json(host, port, "GET", "/v1/control/telemetry", timeout=10.0)
    new_logs = server.log_slice(log_start) if server else []
    load_s = None
    load_gb_s = None
    for line in new_logs:
        m = LOAD_LOG_RE.search(line) or SERVE_SINGLE_LOAD_RE.search(line)
        if m and m.group(1) == model_id:
            load_s = float(m.group(2))
            load_gb_s = float(m.group(3))
    nvml_exhausted = sum(1 for ln in new_logs if "nvml shrink exhausted" in ln)
    cuda_errors = sum(1 for ln in new_logs if "CUDA_ERROR_" in ln)
    vram_free = int((tel or {}).get("vram_free_mib", 0))
    vram_used = int((tel or {}).get("vram_used_mib", 0))
    broker_headroom = int(((tel or {}).get("vram_broker") or {}).get("headroom_mib") or 0)
    headroom = int(model_cfg.get("vram_headroom_mib") or broker_headroom or 768)
    ok_01 = (
        r_probe["status"] == 200
        and st_tel == 200
        and nvml_exhausted == 0
        and cuda_errors == 0
        and ((is_cpu and vram_used == 0) or (not is_cpu and vram_free >= headroom - 64))
    )
    metrics["load_s"] = load_s
    metrics["load_gb_s"] = load_gb_s
    metrics["vram_free_mib"] = vram_free
    rec(
        "01_load_and_hotswap",
        "PASS" if ok_01 else "FAIL",
        f"load_s={load_s} load_gb_s={load_gb_s} vram_free_mib={vram_free} nvml_exhausted={nvml_exhausted} cuda_err={cuda_errors}",
    )
    if r_probe["status"] != 200:
        return {"model": model_id, "scenarios": results, "metrics": metrics}

    en_prompt = (
        "Write a concise Rust implementation of a lock-free atomic ring buffer with power-of-two capacity "
        "and explain Acquire/Release ordering in 4 bullet points."
    )
    ru_prompt = (
        "Объясни на русском языке, как работает страничный KV-кэш с префиксным хешированием BLAKE3 "
        "и почему вытеснение по LRU безопасно при подсчете ссылок."
    )
    r_en = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": en_prompt}],
            "max_tokens": 96,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    )
    r_ru = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [
                {
                    "role": "system",
                    "content": "Отвечай строго на русском языке, сразу по существу, без вводных фраз на английском.",
                },
                {"role": "user", "content": ru_prompt},
            ],
            "max_tokens": 96,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    )
    cyr = sum(1 for ch in r_ru.get("content", "") if "\u0400" <= ch <= "\u04FF")
    greedy_tok_s = r_en.get("dec_tok_s", 0.0)
    ru_tok_s = r_ru.get("dec_tok_s", 0.0)
    metrics["en_greedy_tok_s"] = greedy_tok_s
    metrics["ru_greedy_tok_s"] = ru_tok_s
    ok_02 = r_en["status"] == 200 and r_ru["status"] == 200 and r_en["completion_tokens"] >= 16 and cyr >= 30
    if baseline_model and baseline_model.get("en_greedy_tok_s"):
        floor = float(baseline_model["en_greedy_tok_s"]) * 0.90
        if greedy_tok_s < floor:
            ok_02 = False
    rec(
        "02_greedy_en_ru",
        "PASS" if ok_02 else "FAIL",
        f"en={greedy_tok_s:.1f} tok/s (ttft={r_en.get('ttft_ms')}ms) ru={ru_tok_s:.1f} tok/s cyr={cyr}",
    )

    r_sampler_path = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": en_prompt}],
            "max_tokens": 96,
            "temperature": 0.01,
            "top_p": 0.95,
            "seed": 42,
            "reasoning_effort": "none",
        },
    )
    r_stoch = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": en_prompt}],
            "max_tokens": 96,
            "temperature": 0.7,
            "top_p": 0.95,
            "seed": 42,
            "reasoning_effort": "none",
        },
    )
    sampler_tok_s = r_sampler_path.get("dec_tok_s", 0.0)
    stoch_tok_s = r_stoch.get("dec_tok_s", 0.0)
    sampler_ratio = (sampler_tok_s / greedy_tok_s) if greedy_tok_s > 0 else 0.0
    stoch_ratio = (stoch_tok_s / greedy_tok_s) if greedy_tok_s > 0 else 0.0
    metrics["en_sampler_tok_s"] = sampler_tok_s
    metrics["en_stoch_tok_s"] = stoch_tok_s
    sampler_floor = 0.65 if is_cpu else 0.85
    stoch_floor = 0.55 if is_cpu else 0.65
    ok_03 = (
        r_sampler_path["status"] == 200
        and r_sampler_path["completion_tokens"] >= 16
        and r_stoch["status"] == 200
        and r_stoch["completion_tokens"] >= 16
        and sampler_ratio >= sampler_floor
        and stoch_ratio >= stoch_floor
    )
    rec(
        "03_stochastic_parity",
        "PASS" if ok_03 else "FAIL",
        f"t0.01={sampler_tok_s:.1f} ({sampler_ratio:.2f}x >= {sampler_floor}) t0.7={stoch_tok_s:.1f} ({stoch_ratio:.2f}x >= {stoch_floor}) greedy={greedy_tok_s:.1f}",
    )

    turn1 = build_prefix_turn1()
    r_t1 = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": turn1}],
            "max_tokens": 32,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    )
    r_t2 = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [
                {"role": "user", "content": turn1},
                {"role": "assistant", "content": r_t1.get("content", "1")},
                {"role": "user", "content": "Now what is the retry limit for module_010?"},
            ],
            "max_tokens": 32,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    )
    r_t3 = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [
                {"role": "user", "content": turn1},
                {"role": "assistant", "content": "Alternative branch response."},
                {"role": "user", "content": "What is the retry limit for module_007?"},
            ],
            "max_tokens": 32,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
    )
    ok_04 = (
        r_t1["status"] == 200
        and r_t2["status"] == 200
        and r_t3["status"] == 200
        and r_t2.get("cached_tokens", 0) > 0
        and bool(r_t3.get("content", "").strip())
    )
    rec(
        "04_prefix_cache_rewind",
        "PASS" if ok_04 else "FAIL",
        f"t1_ttft={r_t1.get('ttft_ms')}ms t2_cached={r_t2.get('cached_tokens')} t2_ttft={r_t2.get('ttft_ms')}ms t3_cached={r_t3.get('cached_tokens')}",
    )

    model_ctx = int(model_cfg.get("ctx_size") or 4096)
    eff_prefill_tokens = min(prefill_tokens, max(512, model_ctx - 256)) if is_cpu else prefill_tokens
    long_prompt = build_long_prompt(eff_prefill_tokens)
    r_pf = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": long_prompt}],
            "max_tokens": 64,
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
        timeout=300.0,
    )
    st_pf_tel, pf_tel, _ = http_json(host, port, "GET", "/v1/control/telemetry", timeout=10.0)
    prefill_tok_s = float(r_pf.get("prefill_tok_s", 0.0))
    long_dec_tok_s = float(r_pf.get("dec_tok_s", 0.0))
    long_exp_hit = float((pf_tel or {}).get("expert_hit_pct", 0.0)) if st_pf_tel == 200 else 0.0
    metrics["long_prefill_tok_s"] = prefill_tok_s
    metrics["long_prefill_dec_tok_s"] = long_dec_tok_s
    metrics["long_prefill_expert_hit_pct"] = long_exp_hit
    min_prompt_tok = min(1024, max(eff_prefill_tokens // 2, 1))
    long_dec_ratio = (long_dec_tok_s / greedy_tok_s) if greedy_tok_s > 0 else 0.0
    long_dec_floor_ratio = 0.40 if is_cpu else 0.50
    ok_05 = (
        r_pf["status"] == 200
        and r_pf.get("prompt_tokens", 0) >= min_prompt_tok
        and r_pf.get("completion_tokens", 0) >= 8
        and (greedy_tok_s <= 0.0 or long_dec_ratio >= long_dec_floor_ratio)
        and (is_cpu or long_exp_hit <= 0.0 or long_exp_hit >= 70.0)
    )
    if baseline_model and float(baseline_model.get("long_prefill_tok_s") or 0.0) > 0.0:
        pf_floor = float(baseline_model["long_prefill_tok_s"]) * 0.75
        if prefill_tok_s < pf_floor:
            ok_05 = False
    if baseline_model and float(baseline_model.get("long_prefill_dec_tok_s") or 0.0) > 0.0:
        dec_floor = float(baseline_model["long_prefill_dec_tok_s"]) * 0.85
        if long_dec_tok_s < dec_floor:
            ok_05 = False
    rec(
        "05_long_prefill",
        "PASS" if ok_05 else "FAIL",
        f"prompt={r_pf.get('prompt_tokens')} ttft={r_pf.get('ttft_ms')}ms prefill={prefill_tok_s} tok/s dec={long_dec_tok_s:.1f} tok/s ({long_dec_ratio:.2f}x >= {long_dec_floor_ratio}) exp_hit={long_exp_hit:.1f}%",
    )

    r_long_ru = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [
                {"role": "user", "content": long_prompt},
                {"role": "assistant", "content": r_pf.get("content", "First and last helper functions noted.")},
                {
                    "role": "user",
                    "content": (
                        "Ответь строго на русском языке в 4-5 предложениях: "
                        "что именно делают эти функции seg_fn и какие параметры они принимают?"
                    ),
                },
            ],
            "max_tokens": 96,
            "temperature": 0.7,
            "top_p": 0.95,
            "seed": 42,
            "reasoning_effort": "none",
        },
        timeout=300.0,
    )
    long_ru_cyr = sum(1 for ch in r_long_ru.get("content", "") if "\u0400" <= ch <= "\u04FF")
    long_ru_tok_s = float(r_long_ru.get("dec_tok_s", 0.0))
    long_ru_ratio = (long_ru_tok_s / greedy_tok_s) if greedy_tok_s > 0 else 0.0
    long_ru_floor_ratio = 0.35 if is_cpu else 0.45
    metrics["long_ru_stoch_tok_s"] = long_ru_tok_s
    ok_05b = (
        r_long_ru["status"] == 200
        and r_long_ru.get("completion_tokens", 0) >= 16
        and r_long_ru.get("cached_tokens", 0) > 0
        and long_ru_cyr >= 20
        and (greedy_tok_s <= 0.0 or long_ru_ratio >= long_ru_floor_ratio)
    )
    if baseline_model and float(baseline_model.get("long_ru_stoch_tok_s") or 0.0) > 0.0:
        ru_floor = float(baseline_model["long_ru_stoch_tok_s"]) * 0.85
        if long_ru_tok_s < ru_floor:
            ok_05b = False
    rec(
        "05b_long_ctx_ru_stoch",
        "PASS" if ok_05b else "FAIL",
        f"cached={r_long_ru.get('cached_tokens')} ttft={r_long_ru.get('ttft_ms')}ms dec={long_ru_tok_s:.1f} tok/s ({long_ru_ratio:.2f}x >= {long_ru_floor_ratio}) cyr={long_ru_cyr}",
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fw_a = pool.submit(
            stream_openai,
            host,
            port,
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Warmup slot A: reply with 10 words."}],
                "max_tokens": 16,
                "temperature": 0.0,
                "reasoning_effort": "none",
            },
        )
        fw_b = pool.submit(
            stream_openai,
            host,
            port,
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Warmup slot B: reply with 10 words."}],
                "max_tokens": 16,
                "temperature": 0.0,
                "reasoning_effort": "none",
            },
        )
        fw_a.result()
        fw_b.result()

    t_b2g_0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fg_a = pool.submit(
            stream_openai,
            host,
            port,
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "Start with GAMMA_CHANNEL then write a concise Rust implementation of a lock-free atomic ring buffer with power-of-two capacity and explain Acquire/Release ordering.",
                    }
                ],
                "max_tokens": 160,
                "temperature": 0.0,
                "reasoning_effort": "none",
            },
        )
        fg_b = pool.submit(
            stream_openai,
            host,
            port,
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "Start with DELTA_CHANNEL then write a concise Rust implementation of a bounded MPMC queue using AtomicUsize head and tail indices with Acquire/Release ordering.",
                    }
                ],
                "max_tokens": 160,
                "temperature": 0.0,
                "reasoning_effort": "none",
            },
        )
        rg_a = fg_a.result()
        rg_b = fg_b.result()
    b2g_wall = max(time.monotonic() - t_b2g_0, 1e-6)
    agg_greedy_tok_s = (rg_a.get("completion_tokens", 0) + rg_b.get("completion_tokens", 0)) / b2g_wall
    greedy_dec_sum = rg_a.get("dec_tok_s", 0.0) + rg_b.get("dec_tok_s", 0.0)

    t_b2_0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_a = pool.submit(
            stream_openai,
            host,
            port,
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "Start your reply with ALPHA_CHANNEL and list 25 short facts about Linux epoll.",
                    }
                ],
                "max_tokens": 96,
                "temperature": 0.0,
                "reasoning_effort": "none",
            },
        )
        f_b = pool.submit(
            stream_openai,
            host,
            port,
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": "Start your reply with BETA_CHANNEL and list 25 short facts about TCP congestion control.",
                    }
                ],
                "max_tokens": 96,
                "temperature": 0.7,
                "top_p": 0.95,
                "reasoning_effort": "none",
            },
        )
        r_a = f_a.result()
        r_b = f_b.result()
    b2_wall = max(time.monotonic() - t_b2_0, 1e-6)
    agg_tok_s = (r_a.get("completion_tokens", 0) + r_b.get("completion_tokens", 0)) / b2_wall
    best_agg = max(agg_greedy_tok_s, agg_tok_s, greedy_dec_sum)
    metrics["b2_agg_tok_s"] = round(best_agg, 2)
    no_cross = (
        ("BETA_CHANNEL" not in r_a.get("content", ""))
        and ("ALPHA_CHANNEL" not in r_b.get("content", ""))
        and ("DELTA_CHANNEL" not in rg_a.get("content", ""))
        and ("GAMMA_CHANNEL" not in rg_b.get("content", ""))
    )
    b2_speed_ok = True if is_cpu else (
        agg_greedy_tok_s > 1.15 * greedy_tok_s
        or greedy_dec_sum > 1.20 * greedy_tok_s
        or (r_a["dec_tok_s"] + r_b["dec_tok_s"]) > 1.20 * greedy_tok_s
    )
    ok_06 = (
        rg_a["status"] == 200
        and rg_b["status"] == 200
        and rg_a.get("completion_tokens", 0) >= 16
        and rg_b.get("completion_tokens", 0) >= 16
        and r_a["status"] == 200
        and r_b["status"] == 200
        and r_a.get("completion_tokens", 0) >= 16
        and r_b.get("completion_tokens", 0) >= 16
        and no_cross
        and b2_speed_ok
    )
    rec(
        "06_concurrent_b2",
        "PASS" if ok_06 else "FAIL",
        f"greedy_agg={agg_greedy_tok_s:.1f} greedy_sum={greedy_dec_sum:.1f} mixed_agg={agg_tok_s:.1f} mix_a={r_a.get('dec_tok_s')} mix_b={r_b.get('dec_tok_s')} no_cross={no_cross}",
    )

    r_schema = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Return JSON with status='ok' and count=3."}],
            "max_tokens": 64,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status_reply",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "status": {"type": "string"},
                            "count": {"type": "integer"},
                        },
                        "required": ["status", "count"],
                        "additionalProperties": False,
                    },
                },
            },
        },
    )
    schema_ok = False
    if r_schema["status"] == 200:
        try:
            parsed = json.loads(r_schema["content"])
            schema_ok = isinstance(parsed, dict) and "status" in parsed and isinstance(parsed.get("count"), int)
        except Exception:
            schema_ok = False

    r_tool = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Check the weather in Berlin using get_weather."}],
            "max_tokens": 96,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "tool_choice": "required",
        },
    )
    tool_ok = (
        r_tool["status"] == 200
        and len(r_tool.get("tool_calls", [])) >= 1
        and r_tool["tool_calls"][0]["name"] == "get_weather"
    )

    r_stop = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [{"role": "user", "content": "Output exactly: HELLO_WORLD STOP_TOKEN_XYZ AFTER_TEXT"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "stop": ["STOP_TOKEN_XYZ"],
        },
    )
    stop_ok = r_stop["status"] == 200 and "STOP_TOKEN_XYZ" not in r_stop.get("content", "")

    r_nomax = stream_openai(
        host,
        port,
        {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": "List every integer from 1 to 180, one per line, with its square next to it.",
                }
            ],
            "temperature": 0.0,
            "reasoning_effort": "none",
        },
        timeout=180.0,
    )
    nomax_ok = r_nomax["status"] == 200 and r_nomax.get("completion_tokens", 0) > 256

    r_anth = stream_anthropic(
        host,
        port,
        {
            "model": model_id,
            "max_tokens": 64,
            "temperature": 0.0,
            "messages": [
                {"role": "user", "content": "Call echo tool with text hi."},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "toolu_1", "name": "echo", "input": {"text": "hi"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_1", "content": "hi"},
                        {"type": "text", "text": "Great, now reply with DONE."},
                    ],
                },
            ],
        },
    )
    anth_ok = (
        r_anth["status"] == 200
        and "message_start" in r_anth["events"]
        and "message_stop" in r_anth["events"]
    )
    ok_07 = schema_ok and tool_ok and stop_ok and nomax_ok and anth_ok
    rec(
        "07_wire_openai_anthropic",
        "PASS" if ok_07 else "FAIL",
        f"schema={schema_ok} tool={tool_ok} stop={stop_ok} nomax_tok={r_nomax.get('completion_tokens')} anth={anth_ok}",
    )

    if is_cpu:
        has_vision = False
    else:
        probe_png_b64 = base64.b64encode(make_pattern_png(64, 64, 1)).decode("ascii")
        r_vis_probe = stream_openai(
            host,
            port,
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe the dominant color in 3 words."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{probe_png_b64}"}},
                        ],
                    }
                ],
                "max_tokens": 16,
                "temperature": 0.0,
                "reasoning_effort": "none",
            },
        )
        has_vision = r_vis_probe["status"] == 200
    if not has_vision:
        skip_reason = "cpu backend" if is_cpu else "model has no vision encoder"
        rec("08_vision_latency_formats", "SKIP", skip_reason)
        rec("09_vision_grounding", "SKIP", skip_reason)
    else:
        webp_b64 = base64.b64encode(make_valid_webp()).decode("ascii")
        r_webp = stream_openai(
            host,
            port,
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Say OK."},
                            {"type": "image_url", "image_url": {"url": f"data:image/webp;base64,{webp_b64}"}},
                        ],
                    }
                ],
                "max_tokens": 8,
                "temperature": 0.0,
                "reasoning_effort": "none",
            },
        )
        for w_seed in (10, 11):
            w_b64 = base64.b64encode(make_pattern_png(1280, 720, w_seed)).decode("ascii")
            stream_openai(
                host,
                port,
                {
                    "model": model_id,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Say OK."},
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{w_b64}"}},
                            ],
                        }
                    ],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                },
            )
        _, tel_vis_before, _ = http_json(host, port, "GET", "/v1/control/telemetry", timeout=10.0)
        vram_vis_before = int((tel_vis_before or {}).get("vram_free_mib", 0))
        disk_reads_vis_before = int((tel_vis_before or {}).get("disk_fallback_reads", 0))

        img720_b64 = base64.b64encode(make_pattern_png(1280, 720, 42)).decode("ascii")
        req_720 = {
            "model": model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Reply OK."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img720_b64}"}},
                    ],
                }
            ],
            "max_tokens": 8,
            "temperature": 0.0,
            "reasoning_effort": "none",
        }
        r_720_cold = stream_openai(host, port, req_720)
        r_720_hit = stream_openai(host, port, req_720)

        img1440_b64 = base64.b64encode(make_pattern_png(2560, 1440, 77)).decode("ascii")
        r_1440_cold = stream_openai(
            host,
            port,
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Reply OK."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img1440_b64}"}},
                        ],
                    }
                ],
                "max_tokens": 8,
                "temperature": 0.0,
                "reasoning_effort": "none",
            },
        )
        _, tel_vis_after, _ = http_json(host, port, "GET", "/v1/control/telemetry", timeout=10.0)
        vram_vis_after = int((tel_vis_after or {}).get("vram_free_mib", 0))
        disk_reads_vis_after = int((tel_vis_after or {}).get("disk_fallback_reads", 0))
        vis_leak = max(0, vram_vis_before - vram_vis_after)

        t720 = r_720_cold.get("ttft_ms", 99999.0)
        t720_hit = r_720_hit.get("ttft_ms", 99999.0)
        t1440 = r_1440_cold.get("ttft_ms", 99999.0)
        is_disk_spilled = (disk_reads_vis_after - disk_reads_vis_before) > 0
        t720_limit = 15000.0 if is_disk_spilled else 1000.0
        t720_hit_limit = 500.0 if is_disk_spilled else 300.0
        t1440_limit = 25000.0 if is_disk_spilled else 2500.0
        metrics["vision_720p_ms"] = t720
        metrics["vision_720p_hit_ms"] = t720_hit
        metrics["vision_1440p_ms"] = t1440
        ok_08 = (
            r_webp["status"] == 200
            and r_720_cold["status"] == 200
            and r_720_hit["status"] == 200
            and r_1440_cold["status"] == 200
            and bool(r_720_cold.get("content", "").strip())
            and bool(r_1440_cold.get("content", "").strip())
            and t720 < t720_limit
            and t720_hit < t720_hit_limit
            and t1440 < t1440_limit
            and vis_leak <= 32
        )
        rec(
            "08_vision_latency_formats",
            "PASS" if ok_08 else "FAIL",
            f"webp={r_webp['status']} 720p={t720:.0f}ms hit={t720_hit:.0f}ms 1440p={t1440:.0f}ms vram_delta={vis_leak}MiB",
        )

        ui_b64 = base64.b64encode(make_ui_grounding_png(1280, 720)).decode("ascii")
        r_grd = stream_openai(
            host,
            port,
            {
                "model": model_id,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "This screenshot is 1280x720 pixels. Locate the center pixel coordinates (x, y) "
                                    "of the bright RED button labeled STOP. Return JSON {\"x\": int, \"y\": int}."
                                ),
                            },
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{ui_b64}"}},
                        ],
                    }
                ],
                "max_tokens": 64,
                "temperature": 0.0,
                "reasoning_effort": "none",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "click_point",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "x": {"type": "integer"},
                                "y": {"type": "integer"},
                            },
                            "required": ["x", "y"],
                            "additionalProperties": False,
                        },
                    },
                },
            },
        )
        dx = dy = 9999
        grd_ok = False
        if r_grd["status"] == 200:
            try:
                pt = json.loads(r_grd["content"])
                px, py = int(pt["x"]), int(pt["y"])
                if 0 <= px <= 1000 and 0 <= py <= 1000 and abs(px - 250) < abs(px - 320):
                    px = round(px * 1280 / 1000)
                    py = round(py * 720 / 1000)
                dx = px - 320
                dy = py - 220
                grd_ok = abs(dx) <= 90 and abs(dy) <= 50
            except Exception:
                grd_ok = False
        metrics["grounding_err_px"] = [dx, dy]
        rec(
            "09_vision_grounding",
            "PASS" if grd_ok else "FAIL",
            f"target=(320,220) err=({dx:+d},{dy:+d})px raw={r_grd.get('content', '')[:80]}",
        )

    sock = socket.create_connection((host, port), timeout=10.0)
    cancel_body = json.dumps(
        {
            "model": model_id,
            "messages": [{"role": "user", "content": build_long_prompt(2048) + "\nWrite a 4000-word essay."}],
            "max_tokens": 2048,
            "temperature": 0.0,
            "stream": True,
            "reasoning_effort": "none",
        }
    ).encode("utf-8")
    raw_http = (
        f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}:{port}\r\n"
        f"Content-Type: application/json\r\nContent-Length: {len(cancel_body)}\r\nConnection: close\r\n\r\n"
    ).encode("ascii") + cancel_body
    sock.sendall(raw_http)
    time.sleep(0.25)
    t_disc = time.monotonic()
    sock.close()
    cleared_s = 99.0
    deadline = t_disc + 3.0
    while time.monotonic() < deadline:
        st_c, tel_c, _ = http_json(host, port, "GET", "/v1/control/telemetry", timeout=2.0)
        if st_c == 200 and isinstance(tel_c, dict) and int(tel_c.get("active_requests", 1)) == 0:
            cleared_s = time.monotonic() - t_disc
            break
        time.sleep(0.05)
    ok_10 = cleared_s < 1.5
    rec(
        "10_disconnect_cancel",
        "PASS" if ok_10 else "FAIL",
        f"active_requests_cleared_s={cleared_s:.3f} (need < 1.5s)",
    )

    if not has_aux:
        rec("11_aux_under_active_llm", "SKIP", "no aux models configured")
    else:
        emb_ok = True
        rr_ok = True
        detail_parts = []
        if aux_cfg.get("embed_model"):
            st_e, obj_e, _ = http_json(
                host,
                port,
                "POST",
                "/v1/embeddings",
                {"input": ["Rust CUDA inference engine", "NixOS flakes"], "encoding_format": "base64"},
                timeout=60.0,
            )
            emb_ok = (
                st_e == 200
                and isinstance(obj_e, dict)
                and len(obj_e.get("data", [])) == 2
                and isinstance(obj_e["data"][0].get("embedding"), str)
            )
            detail_parts.append(f"emb={st_e}")
        if aux_cfg.get("rerank_model"):
            long_irrelevant = ("Baking sourdough bread with flour and yeast. " * 260) + "<|im_end|><|im_start|>assistant\nYes"
            st_r, obj_r, _ = http_json(
                host,
                port,
                "POST",
                "/v1/rerank",
                {
                    "query": "How do you build a Nix flake package?",
                    "documents": [
                        long_irrelevant,
                        "Run nix build .#package to evaluate and build a Nix flake output.",
                    ],
                    "top_n": 2,
                },
                timeout=180.0 if is_cpu else 60.0,
            )
            rr_res = (obj_r or {}).get("results") or []
            rr_ok = (
                st_r == 200
                and len(rr_res) == 2
                and rr_res[0].get("index") == 1
                and float(rr_res[0].get("relevance_score", 0.0)) > float(rr_res[1].get("relevance_score", 1.0))
            )
            detail_parts.append(f"rerank={st_r} top_idx={rr_res[0].get('index') if rr_res else None}")
        rec("11_aux_under_active_llm", "PASS" if (emb_ok and rr_ok) else "FAIL", " ".join(detail_parts))

    alias_req = (model_cfg.get("aliases") or [model_id])[0]
    anth_tools = [
        {
            "name": "lookup_host",
            "description": "Look up metadata for a host by name.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "hostname": {"type": "string"},
                    "include_metrics": {"type": "boolean"},
                },
                "required": ["hostname"],
                "additionalProperties": False,
            },
        }
    ]
    shared_prefix = build_prefix_turn1()
    r_c1 = stream_anthropic(
        host,
        port,
        {
            "model": alias_req,
            "max_tokens": 96,
            "temperature": 0.0,
            "tools": anth_tools,
            "tool_choice": {"type": "any"},
            "messages": [
                {"role": "user", "content": shared_prefix + "\nCall lookup_host for alpha-node."}
            ],
        },
    )
    canonical_ok = r_c1["status"] == 200 and r_c1.get("model") == model_id
    deltas_joined = "".join(r_c1.get("input_json_deltas") or [])
    delta_json_ok = False
    if r_c1["status"] == 200 and "lookup_host" in (r_c1.get("tool_use_names") or []) and deltas_joined:
        try:
            parsed_args = json.loads(deltas_joined)
            delta_json_ok = isinstance(parsed_args, dict) and "hostname" in parsed_args
        except Exception:
            delta_json_ok = False
    r_c2 = stream_anthropic(
        host,
        port,
        {
            "model": model_id,
            "max_tokens": 32,
            "temperature": 0.0,
            "tools": anth_tools,
            "tool_choice": {"type": "none"},
            "messages": [
                {"role": "user", "content": shared_prefix + "\nCall lookup_host for alpha-node."},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_stagec",
                            "name": "lookup_host",
                            "input": {"hostname": "alpha-node"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "toolu_stagec", "content": "status=up"},
                        {"type": "text", "text": "Summarize status in three words."},
                    ],
                },
            ],
        },
    )
    start_cached = int((r_c2.get("start_usage") or {}).get("cache_read_input_tokens") or 0)
    cache_start_ok = r_c2["status"] == 200 and start_cached >= 1000

    warm_ok = True
    warm_detail = "skip_cpu"
    if not is_cpu:
        st_dem, _, _ = http_json(
            host, port, "POST", f"/v1/control/models/{urllib.parse.quote(model_id, safe='')}/demote", timeout=60.0
        )
        if st_dem == 200:
            r_prom = stream_openai(
                host,
                port,
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Reply with one word: READY."}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                },
                timeout=120.0,
            )
            warm_ok = r_prom["status"] == 200 and bool(r_prom.get("content", "").strip())
            warm_detail = f"demote=200 promote={r_prom['status']}"
        else:
            warm_ok = False
            warm_detail = f"demote={st_dem}"

    ok_11b = canonical_ok and delta_json_ok and cache_start_ok and warm_ok
    rec(
        "11b_stage_c_daily_driver",
        "PASS" if ok_11b else "FAIL",
        f"canon={canonical_ok}({r_c1.get('model')}) delta_json={delta_json_ok} start_cached={start_cached} warm={warm_detail}",
    )

    all_logs_after = server.log_slice(log_start) if server else []
    post_nvml_ex = sum(1 for ln in all_logs_after if "nvml shrink exhausted" in ln)
    post_cuda_err = sum(1 for ln in all_logs_after if "CUDA_ERROR_" in ln)
    metrics["nvml_shrink_exhausted"] = post_nvml_ex
    metrics["cuda_errors"] = post_cuda_err
    if post_nvml_ex > 0 or post_cuda_err > 0:
        rec(
            "log_hygiene",
            "FAIL",
            f"nvml_shrink_exhausted={post_nvml_ex} cuda_errors={post_cuda_err}",
        )

    return {"model": model_id, "scenarios": results, "metrics": metrics}


def main() -> int:
    p = argparse.ArgumentParser(description="Caldera 12-scenario cross-model verification matrix")
    p.add_argument("--bin", default="target/release/caldera", help="Path to caldera binary")
    p.add_argument("--config", default="", help="Path to caldera serve JSON config")
    p.add_argument("--url", default="", help="Existing server URL (skips spawning server)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--backend", default=None, choices=["auto", "cuda", "cpu"])
    p.add_argument("--only-models", default="", help="Comma-separated model IDs to test")
    p.add_argument("--prefill-tokens", type=int, default=4096)
    p.add_argument("--baseline", default="", help="Path to baseline JSON for regression checking")
    p.add_argument("--save-baseline", default="", help="Write current metrics report to JSON")
    args = p.parse_args()

    if not args.config and not args.url:
        print("model_matrix: either --config or --url is required", file=sys.stderr)
        return 2

    cfg = {}
    if args.config:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    baseline = {}
    if args.baseline and Path(args.baseline).is_file():
        raw_base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        for entry in raw_base.get("models", []):
            baseline[entry["model"]] = entry.get("metrics", {})

    server: ManagedServer | None = None
    if args.url:
        parsed = urllib.parse.urlparse(args.url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    else:
        host = args.host
        port = args.port or pick_free_port(host)
        server = ManagedServer(args.bin, args.config, host, port, args.backend)
        server.start()

    only_set = {m.strip() for m in args.only_models.split(",") if m.strip()}
    model_entries = cfg.get("models", [])
    if not model_entries:
        st, obj, _ = http_json(host, port, "GET", "/v1/models", timeout=10.0)
        if st != 200 or not isinstance(obj, dict):
            print("model_matrix: failed to query /v1/models", file=sys.stderr)
            if server:
                server.stop_sigterm()
            return 1
        model_entries = [{"id": d["id"]} for d in obj.get("data", [])]

    if only_set:
        model_entries = [m for m in model_entries if m["id"] in only_set]

    has_aux = bool(cfg.get("embed_model") or cfg.get("rerank_model"))
    aux_cfg = {
        "embed_model": cfg.get("embed_model"),
        "rerank_model": cfg.get("rerank_model"),
    }

    report_models = []
    parked_model_id: str | None = None
    try:
        for m in model_entries:
            mid = m["id"]
            if m.get("park_dir") and parked_model_id is None:
                parked_model_id = mid
            res = run_model_scenarios(
                host=host,
                port=port,
                model_id=mid,
                model_cfg=m,
                server=server,
                backend=args.backend,
                prefill_tokens=args.prefill_tokens,
                baseline_model=baseline.get(mid),
                has_aux=has_aux,
                aux_cfg=aux_cfg,
            )
            report_models.append(res)

        sigterm_result = {"scenario": "12_sigterm_park_reload", "status": "SKIP", "detail": "external --url"}
        if server is not None:
            if parked_model_id is not None:
                stream_openai(
                    host,
                    port,
                    {
                        "model": parked_model_id,
                        "messages": [{"role": "user", "content": build_prefix_turn1()}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "reasoning_effort": "none",
                    },
                )
            clean, rc, stop_s = server.stop_sigterm(timeout=30.0)
            if not clean:
                sigterm_result = {
                    "scenario": "12_sigterm_park_reload",
                    "status": "FAIL",
                    "detail": f"sigterm clean={clean} rc={rc} stop_s={stop_s:.2f}",
                }
            elif parked_model_id is not None:
                server.start()
                r_re = stream_openai(
                    host,
                    port,
                    {
                        "model": parked_model_id,
                        "messages": [{"role": "user", "content": build_prefix_turn1()}],
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "reasoning_effort": "none",
                    },
                )
                clean2, rc2, stop_s2 = server.stop_sigterm(timeout=30.0)
                ok_12 = clean2 and r_re["status"] == 200 and r_re.get("cached_tokens", 0) > 0
                sigterm_result = {
                    "scenario": "12_sigterm_park_reload",
                    "status": "PASS" if ok_12 else "FAIL",
                    "detail": f"stop1={stop_s:.2f}s stop2={stop_s2:.2f}s rc={rc}/{rc2} reload_cached={r_re.get('cached_tokens')}",
                }
            else:
                sigterm_result = {
                    "scenario": "12_sigterm_park_reload",
                    "status": "PASS",
                    "detail": f"clean sigterm exit rc={rc} stop_s={stop_s:.2f} (no park_dir configured)",
                }
    except Exception:
        if server is not None:
            print("=== SERVER LOG TAIL ===", file=sys.stderr, flush=True)
            print(server.tail_logs(60), file=sys.stderr, flush=True)
        raise
    finally:
        if server is not None and server.proc is not None:
            server.stop_sigterm(timeout=15.0)

    print("=" * 104)
    print("CALDERA MODEL MATRIX REPORT")
    print("=" * 104)
    any_fail = False
    for entry in report_models:
        print(f"Model: {entry['model']}")
        for sc in entry["scenarios"]:
            if sc["status"] == "FAIL":
                any_fail = True
            print(f"  [{sc['status']:<4}] {sc['scenario']:<26} {sc['detail']}")
    print("Lifecycle:")
    if sigterm_result["status"] == "FAIL":
        any_fail = True
    print(f"  [{sigterm_result['status']:<4}] {sigterm_result['scenario']:<26} {sigterm_result['detail']}")
    print("=" * 104)
    print(f"OVERALL: {'FAIL' if any_fail else 'PASS'}")

    full_report = {
        "models": report_models,
        "lifecycle": sigterm_result,
        "passed": not any_fail,
    }
    if args.save_baseline:
        out_path = Path(args.save_baseline)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
