#!/usr/bin/env python3
"""Collect a single isolated 4090 benchmark arm on 127.0.0.1:28295 (Python stdlib)."""
import argparse
import datetime as dt
import hashlib
import http.client
import json
import os
import tempfile
import time
from pathlib import Path

HOST, PORT = "127.0.0.1", 28295
PROMPTS = {
    "zh-chat": "用通俗的中文解释一下为什么天空是蓝色的，再说说日落时为什么会变红，写成一篇 600 字左右的短文。",
    "en-code": "Write a Python implementation of an LRU cache class with get and put methods, type hints, and docstrings. Then write pytest tests for it.",
    "zh-code": "用 Python 写一个 LRU 缓存类，包含 get 和 put 方法、类型注解和中文注释，然后写对应的 pytest 测试。",
}
CASES = (*PROMPTS, "long-zh")


def long_prompt(rows):
    # Synthetic, reproducible records avoid committing production logs with identifying information.
    lines = ["以下是仓库分拣系统的连续观测日志。每行包括批次、站点、吞吐、积压和维护动作。"]
    tasks = ("检查皮带", "校准传感器", "清点暂存区", "替换扫码窗口", "复核路线", "复测传送速度")
    for n in range(rows):
        lines.append(f"批次{n:05d} | 站点{(n * 13 + 7) % 19:02d} | 每分钟{84 + (n * 31) % 83}件"
                     f" | 积压{(n * 71 + 23) % 151}件 | {tasks[(n * 5) % len(tasks)]}")
    lines.append("根据上述记录，用中文概述不同站点的吞吐和积压变化，并给出三条可核对的维护建议。")
    return "\n".join(lines)


def payload(name, profile, model):
    if profile == "screen":
        cap = {"zh-chat": 128, "en-code": 192, "zh-code": 192, "long-zh": 96}[name]
        rows = 128
    else:
        cap = {"zh-chat": 720, "en-code": 900, "zh-code": 900, "long-zh": 384}[name]
        rows = 2048
    prompt = long_prompt(rows) if name == "long-zh" else PROMPTS[name]
    return {"model": model, "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": prompt}], "max_tokens": cap,
            "temperature": 0, "seed": 314159, "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False}}


def consume(stream, t0, clock=time.perf_counter):
    values = {"content": [], "reasoning_content": []}
    first = None
    usage, timings, finish = {}, {}, None
    for raw in stream:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError("error in streaming response")
        usage = event.get("usage") or usage
        timings = event.get("timings") or timings
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                raise RuntimeError("unexpected choice index")
            delta = choice.get("delta") or {}
            for key in values:
                piece = delta.get(key)
                if piece:
                    if first is None:
                        first = clock() - t0
                    values[key].append(piece)
            finish = choice.get("finish_reason") or finish
    else:
        raise RuntimeError("incomplete SSE stream: missing [DONE]")
    total = clock() - t0
    if first is None or finish not in ("length", "stop") or not usage.get("completion_tokens"):
        raise RuntimeError("missing valid content, finish reason, or token count")
    count = usage["completion_tokens"]
    dec = timings.get("predicted_per_second")
    source = "engine" if dec is not None else None
    if dec is None and count > 1 and total > first:
        dec = (count - 1) / (total - first)
        source = "client"
    full_text = {k: "".join(v) for k, v in values.items()}
    return {**full_text, "finish_reason": finish, "ttft_s": first, "total_s": total,
            "decode_tps": dec, "decode_tps_source": source, "prompt_tps": timings.get("prompt_per_second"),
            "usage": usage, "timings": timings,
            "output_sha256": {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in full_text.items()}}


def measure(body, key, timeout):
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if key:
        headers["Authorization"] = "Bearer " + key
    # A direct socket has no HTTP proxy discovery and never follows redirects.
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    data = json.dumps(body, ensure_ascii=False).encode()
    try:
        t0 = time.perf_counter()
        conn.request("POST", "/v1/chat/completions", body=data, headers=headers)
        with conn.getresponse() as response:
            if response.status != 200 or "text/event-stream" not in response.getheader("Content-Type", ""):
                raise RuntimeError(f"unexpected isolated service response: HTTP {response.status}")
            return consume(response, t0)
    finally:
        conn.close()


def write_result(path, result):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = f.name
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new file; partial progress is checkpointed")
    parser.add_argument("--config", type=Path, help="private test config for api_key and model_name")
    parser.add_argument("--model", help="override model_name; defaults to strata")
    parser.add_argument("--profile", choices=["screen", "full"], default="full")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--label", default="unlabelled")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) if args.config else {}
    model = args.model or cfg.get("model_name") or "strata"
    key = cfg.get("api_key", "")
    stamp = dt.datetime.now(dt.timezone.utc).isoformat()
    output = {"schema": 1, "label": args.label, "profile": args.profile, "started_at": stamp,
              "model": model, "cases": args.cases, "complete": False, "runs": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(output, f)
    for name in args.cases:
        body = payload(name, args.profile, model)
        row = {"case": name, "request": body}
        try:
            row.update(measure(body, key, args.timeout))
        except (ConnectionError, OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
            row["error"] = str(exc)
            output["runs"].append(row)
            write_result(args.out, output)
            raise SystemExit(f"{name}: {exc}") from None
        output["runs"].append(row)
        write_result(args.out, output)
        print(f"{name}  {row['usage']['completion_tokens']} tokens  {row['total_s']:.3f} s", flush=True)
    output["complete"] = True
    write_result(args.out, output)


if __name__ == "__main__":
    main()
