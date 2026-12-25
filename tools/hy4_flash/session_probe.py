"""Test full HTTP TTFT and exact greedy token reuse across A, B, A."""
import http.client
import json
import time


def request(port, ids, count, reuse=True, barrier=None):
    body = json.dumps(dict(ids=ids, max_tokens=count, cache_prompt=reuse, ignore_eos=True),
                      separators=(",", ":")).encode()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    start = time.monotonic_ns()
    if barrier:
        barrier.wait()
        start = time.monotonic_ns()
    c.request("POST", "/tokens", body)
    result = c.getresponse()
    if result.status != 200:
        raise RuntimeError(result.status)
    out, resume, done, first = [], 0, "", None
    for line in result:
        event = json.loads(line)["event"]
        if event.startswith("T "):
            if not out:
                first = time.monotonic_ns()
            out.append(int(event.split()[1]))
        elif event.startswith("RESUME "):
            resume = int(event.split()[1])
        elif event.startswith("ERR "):
            raise RuntimeError(event)
        elif event.startswith("DONE "):
            done = event
            break
    end = time.monotonic_ns()
    c.close()
    if not done or len(out) != count:
        raise RuntimeError(f"incomplete response {len(out)}/{count} {done}")
    return dict(prompt=len(ids), reuse=resume, ids=out, done=done, ttft_ms=(first - start) / 1e6,
                elapsed_ms=(end - start) / 1e6, start=start, first=first, end=end)


def switch(port, ids, depth, new=128, count=128):
    if len(ids) < depth + new or depth % 4:
        raise ValueError("need a pool-aligned depth and enough input tokens")
    a = ids[:depth]
    b = list(reversed(a))
    def run(label, prompt, n):
        result = request(port, prompt, n)
        print(json.dumps(dict(case=label, **result)), flush=True)
        return result
    run("A", a, 1)
    ref = run("A+tail", ids[:depth+new], count)
    # Rewind the live cache to A, so the return cannot reuse the answer or tail.
    run("A-rewind", a, 1)
    run("B", b, 1)
    back = run("A-return", ids[:depth+new], count)
    if ref["ids"] != back["ids"] or back["reuse"] != depth or ref["reuse"] != depth:
        raise RuntimeError("snapshot prefix or output mismatch")
    print(json.dumps(dict(match=count, reuse=depth, ttft_ms=back["ttft_ms"])), flush=True)
