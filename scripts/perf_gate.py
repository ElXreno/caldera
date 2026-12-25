#!/usr/bin/env python3
import argparse
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_BIN = "target/release/caldera"
DEFAULT_MODEL = os.environ.get("CALDERA_TEST_MISTRAL5_MODEL", "")
DEFAULT_ABL_PROJ = os.environ.get("CALDERA_TEST_MISTRAL5_ABL", "")
DEFAULT_CTX_SIZE = 1048576
DEFAULT_KV_DTYPE = "fp8"
DEFAULT_SERVED_NAME = "mistral-5-nano"

LOAD_LINE_RE = re.compile(
    r"caldera serve: loaded\s+([0-9.]+)\s+GB in\s+([0-9.]+)s\s+\(([0-9.]+)\s+GB/s\)"
)
SERVE_LOAD_RE = re.compile(
    r"\[serve\].*?\bload_gb=([0-9.]+)\s+load_s=([0-9.]+)\s+load_gb_s=([0-9.]+)"
)

PERF_METRIC_SPECS = (
    ("cold_load_s", "<=", "s"),
    ("en_cold_decode_tok_s", ">=", " tok/s"),
    ("en_warm_decode_tok_s", ">=", " tok/s"),
    ("ru_cold_decode_tok_s", ">=", " tok/s"),
    ("ru_warm_decode_tok_s", ">=", " tok/s"),
    ("case2_8k_ttft_ms", "<=", " ms"),
    ("case2_8k_decode_tok_s", ">=", " tok/s"),
    ("case3_b2_agg_decode_tok_s", ">=", " tok/s"),
    ("vram_peak_total_mib", "<=", " MiB"),
)

PROFILES = {
    "rtx5090-laptop": {
        "cold_load_s": 6.2,
        "en_cold_decode_tok_s": 150.0,
        "en_warm_decode_tok_s": 150.0,
        "ru_cold_decode_tok_s": 120.0,
        "ru_warm_decode_tok_s": 120.0,
        "case2_8k_ttft_ms": 1075.0,
        "case2_8k_decode_tok_s": 140.0,
        "case3_b2_agg_decode_tok_s": 150.0,
        "vram_peak_total_mib": 23000.0,
    },
}

PROBE_PROMPT = (
    "Output the following string verbatim and nothing else: "
    '[CALL]bash{"cmd":"echo hi"}[/CALL]'
)

EN_COLD_PROMPT = (
    "You are a senior Rust systems engineer designing a low-latency trading and "
    "telemetry pipeline on Linux x86_64. Write a complete, production-ready "
    "single-producer single-consumer (SPSC) bounded lock-free ring buffer in Rust "
    "using only core and std::sync::atomic, without unsafe shortcuts that violate "
    "Stacked Borrows or Tree Borrows. Include: (1) a CachePadded<T> wrapper aligned "
    "to 128 bytes to prevent false sharing between producer head, consumer tail, and "
    "cached shadow indices; (2) power-of-two capacity enforcement with bitmask "
    "indexing and MaybeUninit<T> slot storage; (3) exact Acquire/Release/Relaxed "
    "memory ordering justifications on every atomic load and store; (4) batch "
    "push_slice and pop_slice methods that amortize cross-core cache-line bounces; "
    "(5) proper Drop implementation that destroys only initialized slots on "
    "teardown; and (6) a short analysis of how weak memory models like AArch64 "
    "change the generated barrier instructions compared to x86_64 TSO. Provide "
    "concrete code first, followed by the memory-ordering walkthrough."
)

EN_WARM_PROMPT = (
    "You are a senior Linux kernel and storage engineer working on NVMe direct I/O "
    "schedulers for high-throughput machine learning loaders. Design and implement "
    "in Rust a deterministic double-buffered asynchronous page-aligned chunk reader "
    "abstraction with backpressure, cancellation, and zero-copy buffer handoff. "
    "Cover: (1) O_DIRECT 4096-byte alignment invariants for file offset, buffer "
    "pointer, and transfer length, including handling the final unaligned tail "
    "sector cleanly; (2) separating submission-queue ownership from worker threads "
    "under SINGLE_ISSUER and DEFER_TASKRUN constraints; (3) explicit state machine "
    "transitions for Free, Reading, Ready, and InUse buffer slots with bounded "
    "queue depth so host RAM stays strictly capped; (4) avoiding ZFS ARC double "
    "caching and transparent hugepage fragmentation on 128 MiB anonymous mappings; "
    "and (5) deterministic error propagation and orderly shutdown without leaking "
    "registered buffers or leaving dangling file descriptors. Write the complete "
    "Rust module and explain the queue-depth sizing math."
)

RU_COLD_PROMPT = (
    "Ты ведущий системный разработчик на Rust и инженер по производительности "
    "Linux. Подробно объясни на русском языке архитектуру высоконагруженного "
    "асинхронного дискового загрузчика весов нейросети на базе io_uring с флагами "
    "SINGLE_ISSUER, DEFER_TASKRUN и COOP_TASKRUN без использования SQPOLL. Разбери "
    "следующие аспекты: (1) почему O_DIRECT исключает двойное кэширование в page "
    "cache и предотвращает вытеснение анонимной памяти в zswap; (2) какие строгие "
    "требования выравнивания по 4096 байт накладываются на смещение в файле, адрес "
    "буфера и размер операции чтения, и как корректно обрабатывать хвост файла; "
    "(3) как устроен конвейер с двойной буферизацией между потоком чтения с NVMe, "
    "потоком предварительного выделения и прогрева страниц памяти и потоком "
    "регистрации закрепленной памяти для DMA на GPU; (4) как контролировать "
    "фрагментацию памяти через /proc/buddyinfo и избегать лишнего роста "
    "KReclaimable. Приведи структурированное техническое описание и фрагмент кода "
    "конечного автомата буферов на Rust."
)

RU_WARM_PROMPT = (
    "Ты старший инженер по компиляторам и архитектуре GPU, специализирующийся на "
    "оптимизации инференса больших языковых моделей с разреженными слоями Mixture "
    "of Experts. Объясни подробно на русском языке, как организовать гибридное "
    "исполнение холодных экспертов между видеопамятью GPU и оперативной памятью "
    "хоста при ограниченном бюджете VRAM и пропускной способности шины PCIe. "
    "Рассмотри: (1) политику кэширования экспертов в VRAM с затухающим LFU, "
    "начальным заполнением по профилю маршрутизации, немедленным вытеснением "
    "неиспользованных слотов и исключением отклоненных спекулятивных токенов из "
    "статистики; (2) перекрытие вычислений горячих экспертов на отдельном CUDA "
    "stream с линейным механизмом внимания и общим экспертом на основном потоке; "
    "(3) синхронизацию GPU и CPU через отображенную закрепленную память и "
    "инструкцию UMWAIT с переходом на futex без активного ожидания; (4) почему "
    "хранение матрицы W_down по столбцам позволяет пропускать около девяноста "
    "процентов нулевых столбцов после квадратичного ReLU. Дай четкий инженерный "
    "разбор с оценкой пропускной способности памяти."
)

B2_PROMPT_A = (
    "Write a concise, detailed engineering guide with Rust code examples explaining "
    "how to build a zero-allocation paged KV-cache block allocator with BLAKE3 "
    "content-addressed prefix sharing. Cover hash chaining across fixed 256-token "
    "pages, reference counting for concurrent requests sharing a system prompt, "
    "copy-on-write fork semantics for partial page tails, LRU eviction ordering "
    "among zero-refcount pages, and lock-free telemetry counters for cache hit rate."
)

B2_PROMPT_B = (
    "Опиши подробно на русском языке принципы проектирования спекулятивного "
    "декодирования с многоголовым предсказанием (MTP) для гибридной языковой "
    "модели с рекуррентными слоями состояния и разреженным вниманием. Разбери: "
    "(1) объединение K шагов чернового прогона в единый CUDA-граф без "
    "промежуточных синхронизаций с хостом; (2) быстрое отсеивание кандидатов по "
    "всему словарю с 2-битной матрицей и точной перепроверкой лучших токенов; "
    "(3) верификацию окна из K+1 токенов за один проход и точный откат "
    "рекуррентного состояния при частичном принятии; (4) почему корректный "
    "учет принятых и отклоненных токенов критичен для качества кэша экспертов."
)

CASE2_HEADER = (
    "You are reviewing the following Rust Linux io_uring direct-I/O implementation "
    "for production deployment on a high-throughput NVMe storage node. Analyze the "
    "code carefully and list the 6 most critical memory-safety, alignment, buffer "
    "lifetime, and io_uring ring-management invariants enforced (or at risk) in this "
    "module, citing specific struct names, constants, and functions from the code.\n\n"
    "```rust\n"
)

CASE2_FOOTER = "\n```\n\nProvide the numbered list of 6 invariants concisely."


def pick_free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def read_meminfo() -> dict:
    out = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                try:
                    out[parts[0][:-1]] = int(parts[1])
                except ValueError:
                    pass
    return out


def read_zswap_pages() -> int:
    debug_path = "/sys/kernel/debug/zswap/stored_pages"
    try:
        with open(debug_path, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except OSError:
        pass
    mem = read_meminfo()
    page_size = os.sysconf("SC_PAGE_SIZE")
    zswapped_kib = mem.get("Zswapped", 0)
    return (zswapped_kib * 1024) // max(page_size, 1)


def read_kreclaim_diff_kib() -> int:
    mem = read_meminfo()
    return mem.get("KReclaimable", 0) - mem.get("SReclaimable", 0)


def read_buddyinfo_normal_ge9() -> dict:
    page_size = os.sysconf("SC_PAGE_SIZE")
    counts = []
    total_bytes = 0
    try:
        with open("/proc/buddyinfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 5 and parts[2] == "zone" and parts[3] == "Normal":
                    orders = [int(x) for x in parts[4:]]
                    for order, cnt in enumerate(orders):
                        if order >= 9:
                            counts.append((order, cnt))
                            total_bytes += cnt * (1 << order) * page_size
    except OSError:
        pass
    return {
        "orders": {str(o): c for o, c in counts},
        "total_mib": round(total_bytes / (1024.0 * 1024.0), 2),
    }


def read_pss_mib(pid: int) -> float | None:
    try:
        with open(f"/proc/{pid}/smaps_rollup", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Pss:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / 1024.0, 2)
    except OSError:
        return None
    return None


def check_external_blas_mapped(pid: int) -> list[str]:
    hits = []
    needle = "cublas" + "lt"
    try:
        with open(f"/proc/{pid}/maps", "r", encoding="utf-8") as f:
            for line in f:
                if needle in line.lower():
                    hits.append(line.strip())
    except OSError:
        pass
    return hits


def query_gpu_total_and_power() -> tuple[float | None, float | None]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return None, None
        first = out.splitlines()[0].split(",")
        mem = float(first[0].strip()) if len(first) >= 1 else None
        pwr = float(first[1].strip()) if len(first) >= 2 else None
        return mem, pwr
    except Exception:
        return None, None


def query_gpu_proc_vram_mib(pid: int) -> float | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
                return float(parts[1])
    except Exception:
        pass
    return None


class GpuMonitor:
    def __init__(self, pid: int, interval_s: float = 0.12) -> None:
        self.pid = pid
        self.interval_s = interval_s
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.samples: list[tuple[float, float, float]] = []
        self.peak_total_mib = 0.0
        self.peak_proc_mib = 0.0
        self.last_proc_mib = 0.0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_ev.set()
        self.thread.join(timeout=3.0)

    def _run(self) -> None:
        tick = 0
        while not self.stop_ev.is_set():
            now = time.monotonic()
            mem, pwr = query_gpu_total_and_power()
            proc_mem = query_gpu_proc_vram_mib(self.pid) if (tick % 4 == 0) else None
            with self.lock:
                if mem is not None:
                    if mem > self.peak_total_mib:
                        self.peak_total_mib = mem
                    if pwr is not None:
                        self.samples.append((now, mem, pwr))
                if proc_mem is not None:
                    self.last_proc_mib = proc_mem
                    if proc_mem > self.peak_proc_mib:
                        self.peak_proc_mib = proc_mem
            tick += 1
            self.stop_ev.wait(self.interval_s)

    def avg_power_between(self, t0: float, t1: float) -> float | None:
        with self.lock:
            vals = [p for (ts, _, p) in self.samples if t0 <= ts <= t1]
        if not vals:
            return None
        return round(sum(vals) / len(vals), 1)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "peak_total_mib": round(self.peak_total_mib, 1),
                "peak_proc_mib": round(self.peak_proc_mib, 1),
                "last_proc_mib": round(self.last_proc_mib, 1),
            }


def build_case2_8k_prompt(repo_root: Path, target_chars: int = 33800) -> str:
    src_path = repo_root / "crates" / "caldera-io" / "src" / "uring.rs"
    if src_path.is_file():
        raw = src_path.read_text(encoding="utf-8")
        cut = raw[:target_chars]
        nl = cut.rfind("\n")
        if nl > target_chars // 2:
            cut = cut[:nl]
        return CASE2_HEADER + cut + CASE2_FOOTER
    blocks = []
    for idx in range(260):
        blocks.append(
            f"pub fn submit_chunk_{idx:03d}(ring_fd: i32, offset: u64, ptr: *mut u8, len: usize) -> Result<usize, i32> {{\n"
            f"    if (offset & 4095) != 0 || ((ptr as usize) & 4095) != 0 || (len & 4095) != 0 {{\n"
            f"        return Err(-22);\n"
            f"    }}\n"
            f"    let tag = ((ring_fd as u64) << 32) ^ (offset.wrapping_add({idx * 4096}));\n"
            f"    Ok(((tag as usize) & 0xfff).wrapping_add(len))\n"
            f"}}\n"
        )
    return CASE2_HEADER + "".join(blocks)[:target_chars] + CASE2_FOOTER


def http_get_json(host: str, port: int, path: str, timeout: float = 5.0) -> tuple[int, dict | None]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(body) if body else None
        except json.JSONDecodeError:
            data = None
        return resp.status, data
    finally:
        conn.close()


def stream_chat_completion(
    host: str,
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    tools: list | None = None,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "none",
    }
    if tools is not None:
        payload["tools"] = tools
    body_bytes = json.dumps(payload).encode("utf-8")

    t_start = time.monotonic()
    t_first: float | None = None
    content_parts: list[str] = []
    content_chunks = 0
    reason_chunks = 0
    tool_calls_count = 0
    finish_reason: str | None = None
    usage: dict | None = None
    response_model: str | None = None

    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body_bytes,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_text = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status}: {err_text[:400]}")

        while True:
            raw_line = resp.fp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if response_model is None and isinstance(obj.get("model"), str):
                response_model = obj["model"]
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
                    content_chunks += 1
                rc = delta.get("reasoning_content")
                if isinstance(rc, str) and rc:
                    if t_first is None:
                        t_first = time.monotonic()
                    reason_chunks += 1
                tcs = delta.get("tool_calls")
                if isinstance(tcs, list) and tcs:
                    if t_first is None:
                        t_first = time.monotonic()
                    tool_calls_count += len(tcs)
    finally:
        conn.close()

    t_end = time.monotonic()
    if t_first is None:
        t_first = t_end

    prompt_tokens = int(usage.get("prompt_tokens", 0)) if usage else 0
    completion_tokens = int(usage.get("completion_tokens", 0)) if usage else content_chunks
    ttft_s = max(t_first - t_start, 1e-6)
    decode_s = max(t_end - t_first, 1e-6)
    total_s = max(t_end - t_start, 1e-6)
    decode_toks = max(completion_tokens - 1, 0)
    decode_tok_s = decode_toks / decode_s if decode_toks > 0 else 0.0
    tpot_ms = (decode_s * 1000.0 / decode_toks) if decode_toks > 0 else 0.0
    e2e_tok_s = completion_tokens / total_s if completion_tokens > 0 else 0.0
    prefill_tok_s = prompt_tokens / ttft_s if prompt_tokens > 0 else 0.0

    full_text = "".join(content_parts)
    cyrillic_chars = sum(1 for ch in full_text if "\u0400" <= ch <= "\u04ff")

    return {
        "t_start": t_start,
        "t_first": t_first,
        "t_end": t_end,
        "model": response_model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "prefill_tok_s": round(prefill_tok_s, 2),
        "decode_s": round(decode_s, 4),
        "decode_tok_s": round(decode_tok_s, 2),
        "tpot_ms": round(tpot_ms, 2),
        "e2e_tok_s": round(e2e_tok_s, 2),
        "wall_s": round(total_s, 4),
        "finish_reason": finish_reason,
        "tool_calls_count": tool_calls_count,
        "reason_chunks": reason_chunks,
        "cyrillic_chars": cyrillic_chars,
        "preview": full_text[:160],
        "full_text": full_text,
    }


def strip_internal_fields(res: dict) -> dict:
    return {
        k: v
        for k, v in res.items()
        if k not in ("t_start", "t_first", "t_end", "full_text")
    }


def extract_perf_metrics(report: dict) -> dict[str, float | None]:
    startup = report.get("startup") or {}
    cases = report.get("cases") or {}
    mem = report.get("memory") or {}

    def num(val: object) -> float | None:
        return float(val) if isinstance(val, (int, float)) else None

    return {
        "cold_load_s": num(startup.get("cold_load_s")),
        "en_cold_decode_tok_s": num((cases.get("en_cold") or {}).get("decode_tok_s")),
        "en_warm_decode_tok_s": num((cases.get("en_warm") or {}).get("decode_tok_s")),
        "ru_cold_decode_tok_s": num((cases.get("ru_cold") or {}).get("decode_tok_s")),
        "ru_warm_decode_tok_s": num((cases.get("ru_warm") or {}).get("decode_tok_s")),
        "case2_8k_ttft_ms": num((cases.get("case2_8k") or {}).get("ttft_ms")),
        "case2_8k_decode_tok_s": num((cases.get("case2_8k") or {}).get("decode_tok_s")),
        "case3_b2_agg_decode_tok_s": num((cases.get("case3_b2") or {}).get("agg_decode_tok_s")),
        "vram_peak_total_mib": num(mem.get("vram_peak_total_mib")),
    }


def make_bool_check(name: str, passed: bool, detail: str) -> dict:
    return {"name": name, "pass": bool(passed), "detail": detail}


def make_num_check(
    name: str,
    value: float | None,
    op: str,
    limit: float,
    unit: str,
    extra: str = "",
) -> dict:
    suffix = f", {extra}" if extra else ""
    if value is None:
        return {
            "name": name,
            "pass": False,
            "detail": f"missing (need {op} {limit:.2f}{unit}{suffix})",
        }
    ok = (value >= limit) if op == ">=" else (value <= limit)
    return {
        "name": name,
        "pass": ok,
        "detail": f"{value:.2f}{unit} (need {op} {limit:.2f}{unit}{suffix})",
    }


def evaluate_invariants(report: dict) -> list[dict]:
    proto = report["protocol"]
    mem = report["memory"]
    cases = report["cases"]

    return [
        make_bool_check(
            "health_503_to_200",
            proto["saw_503_loading"] and proto["health_ready"],
            f"saw_503={proto['saw_503_loading']} ready={proto['health_ready']}",
        ),
        make_bool_check("models_endpoint", proto["models_ok"], f"models={proto['models']}"),
        make_bool_check(
            "tools_empty_call_probe",
            proto["tools_probe_ok"],
            f"finish={proto['tools_probe']['finish_reason']} tool_calls={proto['tools_probe']['tool_calls_count']}",
        ),
        make_bool_check(
            "zero_external_blas_mapped",
            not proto["external_blas_mapped"],
            f"maps_hits={len(proto['external_blas_map_lines'])}",
        ),
        make_bool_check(
            "clean_sigterm_exit",
            report["lifecycle"]["clean_sigterm_exit"],
            f"returncode={report['lifecycle']['returncode']}",
        ),
        make_bool_check(
            "ru_cyrillic_output",
            cases["ru_cold"]["cyrillic_chars"] >= 100 and cases["ru_warm"]["cyrillic_chars"] >= 100,
            f"cold={cases['ru_cold']['cyrillic_chars']} warm={cases['ru_warm']['cyrillic_chars']}",
        ),
        make_num_check(
            "zswap_delta_live_pages",
            float(mem["zswap_delta_live_pages"]),
            "<=",
            0.0,
            " pages",
        ),
        make_num_check(
            "zswap_delta_post_pages",
            float(mem["zswap_delta_post_pages"]),
            "<=",
            0.0,
            " pages",
        ),
        make_num_check(
            "kreclaim_post_delta_kib",
            float(mem["kreclaim_post_delta_kib"]),
            "<=",
            0.0,
            " kB",
        ),
    ]


def evaluate_profile(report: dict, profile_name: str) -> list[dict]:
    limits = PROFILES[profile_name]
    metrics = extract_perf_metrics(report)
    checks = []
    for name, op, unit in PERF_METRIC_SPECS:
        if name in limits:
            checks.append(make_num_check(name, metrics.get(name), op, limits[name], unit))
    return checks


def evaluate_baseline(
    report: dict,
    baseline: dict,
    tolerance_pct: float,
    prefix: str = "",
) -> list[dict]:
    cur = extract_perf_metrics(report)
    base = extract_perf_metrics(baseline)
    tol = tolerance_pct / 100.0
    checks = []
    for name, op, unit in PERF_METRIC_SPECS:
        bval = base.get(name)
        if bval is None:
            continue
        limit = bval * (1.0 - tol) if op == ">=" else bval * (1.0 + tol)
        checks.append(
            make_num_check(
                f"{prefix}{name}",
                cur.get(name),
                op,
                limit,
                unit,
                extra=f"baseline {bval:.2f}{unit} tol {tolerance_pct:g}%",
            )
        )
    return checks


def evaluate_gate(
    report: dict,
    profile: str | None,
    baseline: dict | None,
    tolerance_pct: float,
) -> tuple[str, list[dict]]:
    checks = evaluate_invariants(report)
    parts: list[str] = []
    if profile is not None:
        checks.extend(evaluate_profile(report, profile))
        parts.append(f"profile={profile}")
    if baseline is not None:
        prefix = "baseline:" if profile is not None else ""
        checks.extend(evaluate_baseline(report, baseline, tolerance_pct, prefix=prefix))
        parts.append(f"baseline tol={tolerance_pct:g}%")
    title = f"GATE ({', '.join(parts)})" if parts else "INVARIANTS GATE"
    return title, checks


def print_summary_table(
    report: dict,
    checks: list[dict] | None,
    gate_title: str = "GATE",
) -> None:
    st = report["startup"]
    pr = report["protocol"]
    mm = report["memory"]
    cs = report["cases"]

    rows = [
        (
            "Cold load (internal)",
            f"{st['cold_load_s']:.3f} s ({st['cold_load_gb_s']:.2f} GB/s)"
            if st["cold_load_s"] is not None
            else "n/a",
        ),
        ("Spawn -> /health 200", f"{st['spawn_to_ready_s']:.3f} s (saw_503={pr['saw_503_loading']})"),
        ("Spawn -> 1st tok", f"{st['spawn_to_first_tok_s']:.3f} s"),
        (
            "Protocol",
            f"models={pr['models_ok']} probe={pr['tools_probe_ok']} ext_blas={pr['external_blas_mapped']}",
        ),
        (
            "Case 1 EN cold",
            f"{cs['en_cold']['prompt_tokens']}p->{cs['en_cold']['completion_tokens']}t | "
            f"TTFT {cs['en_cold']['ttft_ms']:.1f} ms | dec {cs['en_cold']['decode_tok_s']:.2f} tok/s "
            f"(TPOT {cs['en_cold']['tpot_ms']:.2f} ms, e2e {cs['en_cold']['e2e_tok_s']:.2f}) | "
            f"hit {cs['en_cold']['expert_hit_pct']:.1f}% | {cs['en_cold']['gpu_avg_w']} W",
        ),
        (
            "Case 1 EN warm",
            f"{cs['en_warm']['prompt_tokens']}p->{cs['en_warm']['completion_tokens']}t | "
            f"TTFT {cs['en_warm']['ttft_ms']:.1f} ms | dec {cs['en_warm']['decode_tok_s']:.2f} tok/s "
            f"(TPOT {cs['en_warm']['tpot_ms']:.2f} ms, e2e {cs['en_warm']['e2e_tok_s']:.2f}) | "
            f"hit {cs['en_warm']['expert_hit_pct']:.1f}% | {cs['en_warm']['gpu_avg_w']} W",
        ),
        (
            "Case 1 RU cold",
            f"{cs['ru_cold']['prompt_tokens']}p->{cs['ru_cold']['completion_tokens']}t | "
            f"TTFT {cs['ru_cold']['ttft_ms']:.1f} ms | dec {cs['ru_cold']['decode_tok_s']:.2f} tok/s "
            f"(TPOT {cs['ru_cold']['tpot_ms']:.2f} ms, e2e {cs['ru_cold']['e2e_tok_s']:.2f}) | "
            f"hit {cs['ru_cold']['expert_hit_pct']:.1f}% | {cs['ru_cold']['gpu_avg_w']} W",
        ),
        (
            "Case 1 RU warm",
            f"{cs['ru_warm']['prompt_tokens']}p->{cs['ru_warm']['completion_tokens']}t | "
            f"TTFT {cs['ru_warm']['ttft_ms']:.1f} ms | dec {cs['ru_warm']['decode_tok_s']:.2f} tok/s "
            f"(TPOT {cs['ru_warm']['tpot_ms']:.2f} ms, e2e {cs['ru_warm']['e2e_tok_s']:.2f}) | "
            f"hit {cs['ru_warm']['expert_hit_pct']:.1f}% | {cs['ru_warm']['gpu_avg_w']} W",
        ),
        (
            "Case 2 8K",
            f"{cs['case2_8k']['prompt_tokens']}p->{cs['case2_8k']['completion_tokens']}t | "
            f"TTFT {cs['case2_8k']['ttft_ms']:.1f} ms ({cs['case2_8k']['prefill_tok_s']:.1f} tok/s) | "
            f"dec {cs['case2_8k']['decode_tok_s']:.2f} tok/s (TPOT {cs['case2_8k']['tpot_ms']:.2f} ms) | "
            f"hit {cs['case2_8k']['expert_hit_pct']:.1f}% | {cs['case2_8k']['gpu_avg_w']} W",
        ),
        (
            "Case 3 B=2",
            f"{cs['case3_b2']['stream_a']['prompt_tokens']}+{cs['case3_b2']['stream_b']['prompt_tokens']}p -> "
            f"{cs['case3_b2']['stream_a']['completion_tokens']}+{cs['case3_b2']['stream_b']['completion_tokens']}t | "
            f"wall {cs['case3_b2']['wall_s']:.3f}s | agg dec {cs['case3_b2']['agg_decode_tok_s']:.2f} tok/s "
            f"(sum {cs['case3_b2']['sum_decode_tok_s']:.2f}, e2e {cs['case3_b2']['agg_e2e_tok_s']:.2f}) | "
            f"A/B {cs['case3_b2']['stream_a']['decode_tok_s']:.2f}/{cs['case3_b2']['stream_b']['decode_tok_s']:.2f} | "
            f"{cs['case3_b2']['gpu_avg_w']} W",
        ),
        (
            "VRAM proc / peak / post",
            f"{mm['vram_proc_peak_mib']:.0f} / {mm['vram_peak_total_mib']:.0f} / {mm['vram_post_exit_mib']} MiB",
        ),
        ("PSS ready -> end", f"{mm['pss_ready_mib']} -> {mm['pss_end_mib']} MiB"),
        (
            "Zswap delta live / post",
            f"{mm['zswap_delta_live_pages']} / {mm['zswap_delta_post_pages']} pages",
        ),
        (
            "KReclaim-SReclaim delta",
            f"live {mm['kreclaim_live_delta_kib']} kB / post {mm['kreclaim_post_delta_kib']} kB",
        ),
        (
            "Buddy Normal order>=9",
            f"{mm['buddy_before']['total_mib']} -> {mm['buddy_after']['total_mib']} MiB",
        ),
        (
            "SIGTERM lifecycle",
            f"clean={report['lifecycle']['clean_sigterm_exit']} rc={report['lifecycle']['returncode']}",
        ),
    ]

    width = max(len(k) for k, _ in rows)
    print("=" * 96)
    print("CALDERA PERF GATE SUMMARY")
    print("=" * 96)
    for k, v in rows:
        print(f"{k:<{width}} | {v}")
    print("=" * 96)

    if checks is not None:
        failed = [c for c in checks if not c["pass"]]
        name_w = max((len(c["name"]) for c in checks), default=26)
        print(f"{gate_title}: {'PASS' if not failed else 'FAIL'} ({len(checks) - len(failed)}/{len(checks)})")
        for c in checks:
            mark = "PASS" if c["pass"] else "FAIL"
            print(f"  [{mark}] {c['name']:<{name_w}} {c['detail']}")
        print("=" * 96)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Caldera HTTP benchmark, invariant check, and regression gate"
    )
    p.add_argument("--bin", default=DEFAULT_BIN, help="Path to caldera binary")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Path to model file or directory")
    p.add_argument(
        "--abl-proj",
        default=DEFAULT_ABL_PROJ,
        help="Path to abl4 sidecar (empty string disables)",
    )
    p.add_argument("--ctx-size", type=int, default=DEFAULT_CTX_SIZE)
    p.add_argument("--kv-dtype", default=DEFAULT_KV_DTYPE)
    p.add_argument("--served-model-name", default=DEFAULT_SERVED_NAME)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--startup-timeout", type=float, default=60.0)
    p.add_argument("--request-timeout", type=float, default=120.0)
    p.add_argument("--case2-chars", type=int, default=32400)
    p.add_argument("--json-out", default="", help="Write JSON report to this path")
    p.add_argument("--print-json", action="store_true", help="Print JSON report to stdout")
    p.add_argument(
        "--profile",
        choices=["invariants", *sorted(PROFILES.keys())],
        default=None,
        help="Hardware threshold profile (default: hardware-independent invariants only)",
    )
    p.add_argument(
        "--check-m04",
        action="store_true",
        help="Backwards-compatible alias for --profile rtx5090-laptop",
    )
    p.add_argument(
        "--baseline",
        default="",
        help="Saved perf_gate JSON report to gate against with --tolerance-pct",
    )
    p.add_argument(
        "--tolerance-pct",
        type=float,
        default=8.0,
        help="Allowed regression percentage relative to --baseline (default: 8.0)",
    )
    return p.parse_args()


def resolve_gate_config(args: argparse.Namespace) -> tuple[str | None, Path | None, dict | None]:
    if not (0.0 <= args.tolerance_pct < 100.0):
        raise ValueError(f"--tolerance-pct must be in [0, 100), got {args.tolerance_pct}")

    if args.check_m04:
        if args.profile not in (None, "rtx5090-laptop"):
            raise ValueError(f"--check-m04 conflicts with --profile {args.profile}")
        profile: str | None = "rtx5090-laptop"
    elif args.profile in (None, "invariants"):
        profile = None
    else:
        profile = args.profile

    baseline_path: Path | None = None
    baseline_data: dict | None = None
    if args.baseline:
        baseline_path = Path(args.baseline)
        if not baseline_path.is_absolute():
            baseline_path = (Path.cwd() / baseline_path).resolve()
        if not baseline_path.is_file():
            raise ValueError(f"baseline JSON not found: {baseline_path}")
        try:
            loaded = json.loads(baseline_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"failed to parse baseline JSON {baseline_path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"baseline JSON must be an object: {baseline_path}")
        baseline_data = loaded

    return profile, baseline_path, baseline_data


def main() -> int:
    args = parse_args()
    try:
        profile, baseline_path, baseline_data = resolve_gate_config(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    repo_root = Path(__file__).resolve().parent.parent
    bin_path = Path(args.bin)
    if not bin_path.is_absolute():
        bin_path = (Path.cwd() / bin_path).resolve()
    if not bin_path.is_file():
        print(f"error: binary not found: {bin_path}", file=sys.stderr)
        return 2

    port = args.port if args.port > 0 else pick_free_port(args.host)
    zswap_before = read_zswap_pages()
    kreclaim_before = read_kreclaim_diff_kib()
    buddy_before = read_buddyinfo_normal_ge9()
    vram_before, _ = query_gpu_total_and_power()

    cmd = [
        str(bin_path),
        "serve",
        "--model",
        args.model,
        "--host",
        args.host,
        "--port",
        str(port),
        "--ctx-size",
        str(args.ctx_size),
        "--kv-dtype",
        args.kv_dtype,
        "--allow-bg-batch-2",
        "--served-model-name",
        args.served_model_name,
    ]
    if args.abl_proj:
        cmd.extend(["--abl-proj", args.abl_proj])

    stderr_lines: list[str] = []
    load_info: dict[str, float | None] = {
        "cold_load_gb": None,
        "cold_load_s": None,
        "cold_load_gb_s": None,
    }
    stderr_lock = threading.Lock()

    t_spawn = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    def read_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            clean = line.rstrip("\n")
            with stderr_lock:
                stderr_lines.append(clean)
                m = SERVE_LOAD_RE.search(clean) or LOAD_LINE_RE.search(clean)
                if m:
                    load_info["cold_load_gb"] = float(m.group(1))
                    load_info["cold_load_s"] = float(m.group(2))
                    load_info["cold_load_gb_s"] = float(m.group(3))

    stderr_thread = threading.Thread(target=read_stderr, daemon=True)
    stderr_thread.start()
    monitor = GpuMonitor(proc.pid)
    monitor.start()

    clean_sigterm_exit = False
    returncode: int | None = None
    try:
        saw_503_loading = False
        health_ready = False
        deadline = t_spawn + args.startup_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"caldera serve exited early with code {proc.returncode}: "
                    + " | ".join(stderr_lines[-8:])
                )
            try:
                status, data = http_get_json(args.host, port, "/health", timeout=2.0)
                if status == 503 and isinstance(data, dict) and data.get("loaded") is False:
                    saw_503_loading = True
                elif status == 200 and isinstance(data, dict) and data.get("loaded") is True:
                    health_ready = True
                    break
            except OSError:
                pass
            time.sleep(0.015)

        if not health_ready:
            raise RuntimeError("timed out waiting for /health 200")
        spawn_to_ready_s = round(time.monotonic() - t_spawn, 3)

        models_status, models_body = http_get_json(args.host, port, "/v1/models", timeout=5.0)
        model_ids = [
            m.get("id")
            for m in (models_body.get("data") or [])
            if isinstance(m, dict) and isinstance(m.get("id"), str)
        ] if isinstance(models_body, dict) else []
        models_ok = models_status == 200 and args.served_model_name in model_ids

        external_blas_map_lines = check_external_blas_mapped(proc.pid)
        pss_ready_mib = read_pss_mib(proc.pid)

        probe_res = stream_chat_completion(
            args.host,
            port,
            args.served_model_name,
            PROBE_PROMPT,
            max_tokens=64,
            timeout=args.request_timeout,
            tools=[],
        )
        spawn_to_first_tok_s = round(probe_res["t_first"] - t_spawn, 3)
        expected_call = '[CALL]bash{"cmd":"echo hi"}[/CALL]'
        tools_probe_ok = (
            expected_call in probe_res["full_text"]
            and probe_res["tool_calls_count"] == 0
            and probe_res["reason_chunks"] == 0
            and probe_res["finish_reason"] == "stop"
        )

        def fetch_hit_pct() -> float:
            st, body = http_get_json(args.host, port, "/v1/control/telemetry", timeout=5.0)
            if st == 200 and isinstance(body, dict):
                return round(float(body.get("expert_hit_pct", 0.0)), 2)
            return 0.0

        def run_single(prompt: str, max_tokens: int) -> dict:
            r = stream_chat_completion(
                args.host,
                port,
                args.served_model_name,
                prompt,
                max_tokens=max_tokens,
                timeout=args.request_timeout,
                tools=[],
            )
            r["gpu_avg_w"] = monitor.avg_power_between(r["t_start"], r["t_end"])
            r["expert_hit_pct"] = fetch_hit_pct()
            return strip_internal_fields(r)

        en_cold = run_single(EN_COLD_PROMPT, 512)
        en_warm = run_single(EN_WARM_PROMPT, 512)
        ru_cold = run_single(RU_COLD_PROMPT, 512)
        ru_warm = run_single(RU_WARM_PROMPT, 512)

        case2_prompt = build_case2_8k_prompt(repo_root, args.case2_chars)
        case2_8k = run_single(case2_prompt, 256)

        barrier = threading.Barrier(2)
        b2_results: dict[str, dict] = {}
        b2_errors: list[Exception] = []

        def run_b2_worker(key: str, prompt: str) -> None:
            try:
                barrier.wait(timeout=10.0)
                b2_results[key] = stream_chat_completion(
                    args.host,
                    port,
                    args.served_model_name,
                    prompt,
                    max_tokens=256,
                    timeout=args.request_timeout,
                    tools=[],
                )
            except Exception as exc:
                b2_errors.append(exc)

        t_a = threading.Thread(target=run_b2_worker, args=("a", B2_PROMPT_A))
        t_b = threading.Thread(target=run_b2_worker, args=("b", B2_PROMPT_B))
        t_a.start()
        t_b.start()
        t_a.join()
        t_b.join()
        if b2_errors:
            raise RuntimeError(f"Case 3 B=2 error: {b2_errors[0]}")

        ra = b2_results["a"]
        rb = b2_results["b"]
        b2_t0 = min(ra["t_start"], rb["t_start"])
        b2_t_first = min(ra["t_first"], rb["t_first"])
        b2_t_end = max(ra["t_end"], rb["t_end"])
        b2_wall_s = max(b2_t_end - b2_t0, 1e-6)
        b2_dec_s = max(b2_t_end - b2_t_first, 1e-6)
        b2_comp = ra["completion_tokens"] + rb["completion_tokens"]
        b2_dec_toks = max(b2_comp - 2, 0)
        b2_agg_dec = round(b2_dec_toks / b2_dec_s, 2)
        b2_sum_dec = round(ra["decode_tok_s"] + rb["decode_tok_s"], 2)
        b2_agg_e2e = round(b2_comp / b2_wall_s, 2)
        case3_b2 = {
            "wall_s": round(b2_wall_s, 4),
            "agg_decode_tok_s": b2_agg_dec,
            "sum_decode_tok_s": b2_sum_dec,
            "agg_e2e_tok_s": b2_agg_e2e,
            "gpu_avg_w": monitor.avg_power_between(b2_t0, b2_t_end),
            "expert_hit_pct": fetch_hit_pct(),
            "stream_a": strip_internal_fields(ra),
            "stream_b": strip_internal_fields(rb),
        }

        pss_end_mib = read_pss_mib(proc.pid)
        zswap_live = read_zswap_pages()
        kreclaim_live = read_kreclaim_diff_kib()
        gpu_snap = monitor.snapshot()
        proc_vram_now = query_gpu_proc_vram_mib(proc.pid)
        if proc_vram_now is not None and proc_vram_now > gpu_snap["peak_proc_mib"]:
            gpu_snap["peak_proc_mib"] = round(proc_vram_now, 1)

        proc.send_signal(signal.SIGTERM)
        try:
            returncode = proc.wait(timeout=15.0)
            clean_sigterm_exit = returncode in (0, -signal.SIGTERM, 143)
        except subprocess.TimeoutExpired:
            proc.kill()
            returncode = proc.wait(timeout=5.0)
            clean_sigterm_exit = False
    finally:
        monitor.stop()
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                returncode = proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                returncode = proc.wait(timeout=5.0)
        stderr_thread.join(timeout=3.0)

    time.sleep(0.5)
    zswap_after = read_zswap_pages()
    kreclaim_after = read_kreclaim_diff_kib()
    buddy_after = read_buddyinfo_normal_ge9()
    vram_after, _ = query_gpu_total_and_power()

    with stderr_lock:
        cold_load_gb = load_info["cold_load_gb"]
        cold_load_s = load_info["cold_load_s"]
        cold_load_gb_s = load_info["cold_load_gb_s"]

    report = {
        "config": {
            "bin": str(bin_path),
            "model": args.model,
            "abl_proj": args.abl_proj or None,
            "ctx_size": args.ctx_size,
            "kv_dtype": args.kv_dtype,
            "served_model_name": args.served_model_name,
            "profile": profile or "invariants",
            "baseline": str(baseline_path) if baseline_path is not None else None,
            "tolerance_pct": args.tolerance_pct if baseline_path is not None else None,
        },
        "startup": {
            "cold_load_gb": cold_load_gb,
            "cold_load_s": cold_load_s,
            "cold_load_gb_s": cold_load_gb_s,
            "spawn_to_ready_s": spawn_to_ready_s,
            "spawn_to_first_tok_s": spawn_to_first_tok_s,
        },
        "protocol": {
            "saw_503_loading": saw_503_loading,
            "health_ready": health_ready,
            "models_ok": models_ok,
            "models": model_ids,
            "tools_probe_ok": tools_probe_ok,
            "tools_probe": strip_internal_fields(probe_res),
            "external_blas_mapped": len(external_blas_map_lines) > 0,
            "external_blas_map_lines": external_blas_map_lines,
        },
        "cases": {
            "en_cold": en_cold,
            "en_warm": en_warm,
            "ru_cold": ru_cold,
            "ru_warm": ru_warm,
            "case2_8k": case2_8k,
            "case3_b2": case3_b2,
        },
        "memory": {
            "pss_ready_mib": pss_ready_mib,
            "pss_end_mib": pss_end_mib,
            "vram_idle_before_mib": vram_before,
            "vram_proc_peak_mib": gpu_snap["peak_proc_mib"],
            "vram_peak_total_mib": gpu_snap["peak_total_mib"],
            "vram_post_exit_mib": vram_after,
            "zswap_before_pages": zswap_before,
            "zswap_live_pages": zswap_live,
            "zswap_after_pages": zswap_after,
            "zswap_delta_live_pages": zswap_live - zswap_before,
            "zswap_delta_post_pages": zswap_after - zswap_before,
            "kreclaim_before_kib": kreclaim_before,
            "kreclaim_live_kib": kreclaim_live,
            "kreclaim_after_kib": kreclaim_after,
            "kreclaim_live_delta_kib": kreclaim_live - kreclaim_before,
            "kreclaim_post_delta_kib": kreclaim_after - kreclaim_before,
            "buddy_before": buddy_before,
            "buddy_after": buddy_after,
        },
        "lifecycle": {
            "clean_sigterm_exit": clean_sigterm_exit,
            "returncode": returncode,
        },
    }

    gate_title, checks = evaluate_gate(report, profile, baseline_data, args.tolerance_pct)
    gate_passed = all(c["pass"] for c in checks)
    report["gate"] = {
        "title": gate_title,
        "profile": profile or "invariants",
        "baseline": str(baseline_path) if baseline_path is not None else None,
        "tolerance_pct": args.tolerance_pct if baseline_path is not None else None,
        "passed": gate_passed,
        "checks": checks,
    }
    if args.check_m04 or profile == "rtx5090-laptop":
        report["m04_gate"] = {
            "passed": gate_passed,
            "checks": checks,
        }

    print_summary_table(report, checks, gate_title=gate_title)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.print_json or not args.json_out:
        print(json.dumps(report, indent=2))

    return 0 if gate_passed else 1


if __name__ == "__main__":
    sys.exit(main())
