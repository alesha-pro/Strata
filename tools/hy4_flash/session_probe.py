"""Test full HTTP TTFT and exact greedy token reuse across A, B, A."""
import http.client
import json
import time


def request(port, ids, count, reuse=True, barrier=None, *, keep_turn=True, dfly_max=None):
    payload = dict(ids=ids, max_tokens=count, cache_prompt=reuse, ignore_eos=True, keep_turn=keep_turn)
    if dfly_max is not None:
        payload["dfly_max"] = dfly_max
    body = json.dumps(payload, separators=(",", ":")).encode()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    start = time.monotonic_ns()
    if barrier:
        barrier.wait()
        start = time.monotonic_ns()
    c.request("POST", "/tokens", body)
    result = c.getresponse()
    if result.status != 200:
        raise RuntimeError(result.status)
    out, resume, done, first, second = [], 0, "", None, None
    for line in result:
        event = json.loads(line)["event"]
        if event.startswith("T "):
            if not out:
                first = time.monotonic_ns()
            elif len(out) == 1:
                second = time.monotonic_ns()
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
                elapsed_ms=(end - start) / 1e6, start=start, first=first, second=second, end=end)


def switch(port, ids, depth, new=128, count=128):
    if len(ids) < depth + new or depth % 4:
        raise ValueError("need a pool-aligned depth and enough input tokens")
    a = ids[:depth]
    b = list(reversed(a))
    def run(label, prompt, n, keep=True):
        result = request(port, prompt, n, keep_turn=keep)
        print(json.dumps(dict(case=label, **result)), flush=True)
        return result
    run("A", a, 1)
    # ckpt=0 parks the original A before evaluating the reference tail and
    # discards the continuation. Neither its answer nor its tail can be reused.
    ref = run("A+tail", ids[:depth+new], count, keep=False)
    cold = run("B", b, 1)
    if cold["reuse"]:
        raise RuntimeError("B was expected to have a disjoint prefix")
    back = run("A-return", ids[:depth+new], count)
    if ref["ids"] != back["ids"] or back["reuse"] != depth or ref["reuse"] != depth:
        raise RuntimeError("snapshot prefix or output mismatch")
    print(json.dumps(dict(match=count, reuse=depth, ttft_ms=back["ttft_ms"])), flush=True)


def singleton_reference(worker, prompt, count):
    """Capture the original GEN path before switching the same process to SLOT."""
    from hy41_smoke import receive
    print(f"GEN {count} temperature=0 cache_prompt=0 ignore_eos=1",
          ",".join(map(str, prompt)), file=worker.stdin, flush=True)
    out, done = receive(worker, "DONE")
    if len(out) != count or int(done.split()[-1]):
        raise RuntimeError(f"reference failed {done}")
    return dict(ids=out, done=done)


def batch(port, ids, widths=(1, 2, 4, 8, 16), count=16, depth=64, reference=None):
    """Compare each mixed-history slot with its own singleton greedy output."""
    import concurrent.futures
    import threading

    prompts = [ids[i * 13:i * 13 + depth + i] for i in range(max(widths))]
    if len(prompts[-1]) != depth + len(prompts) - 1:
        raise ValueError("corpus too short")
    refs = [reference(p, count) if reference else request(port, p, count, False) for p in prompts]
    print(json.dumps(dict(singletons=refs)), flush=True)
    failed = []
    for width in widths:
        barrier = threading.Barrier(width, timeout=60)
        with concurrent.futures.ThreadPoolExecutor(width) as pool:
            jobs = [pool.submit(request, port, p, count, False, barrier) for p in prompts[:width]]
            results = [j.result() for j in jobs]
        mismatch = [[i, j] for i, out in enumerate(results)
                    for j, token in enumerate(out["ids"]) if token != refs[i]["ids"][j]]
        start = min(r["start"] for r in results)
        end = max(r["end"] for r in results)
        firsts = [r["first"] for r in results]
        # Only time a fully admitted cohort if no stream produced a second
        # token before the last stream produced its first.
        full = None
        if count > 1 and max(firsts) <= min(r["second"] for r in results):
            full = 1e9 * width * (count-1) / (end - max(firsts))
        print(json.dumps(dict(width=width, tokens=count, mismatch=mismatch, slots=results,
                              all_admitted_tps=full,
                              decode_tps=1e9 * width * (count-1) / (end - min(firsts)),
                              http_tps=1e9 * width * count / (end - start))), flush=True)
        if mismatch:
            failed.append(width)
    if failed:
        raise RuntimeError(f"greedy mismatch at widths {failed}")


def transition(port, prompts, references, short=4, *, dfly_max=None):
    """Two simultaneous requests. The longer one must offer drafts after compaction."""
    import concurrent.futures
    import threading

    if len(prompts) != 2 or len(references) != 2 or len(references[1]) <= short + 2:
        raise ValueError("need two prompts and enough reference tokens to resume drafting")
    barrier = threading.Barrier(2, timeout=60)
    counts = [short, len(references[1])]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(request, port, p, n, False, barrier,
                            dfly_max=dfly_max if n > short else None) for p, n in zip(prompts, counts)]
        results = [j.result() for j in jobs]
    offers = [int(r["done"].split()[-2]) for r in results]
    exact = [r["ids"] == ref[:n] for r, ref, n in zip(results, references, counts)]
    print(json.dumps(dict(transition=offers, exact=exact, slots=results)), flush=True)
    if offers[0] or not offers[1] or not all(exact):
        raise RuntimeError("DFly transition or output mismatch")


def control(worker, prompts, references):
    """Run a native two-slot admission and slot-local cancel, then ordinary GEN."""
    from hy41_smoke import receive
    n = len(references[0])
    if len(prompts) != 2 or len(references) != 2 or n < 3:
        raise ValueError("need two slot references with at least three tokens")
    lines = [f"BGEN {i} {n} temperature=0 ignore_eos=1 " + ",".join(map(str, prompt))
             for i, prompt in enumerate(prompts)]
    print(*lines, "BSTOP 1", sep="\n", file=worker.stdin, flush=True)
    outputs, finished = [[], []], {}
    admission = 0
    for line in worker.stdout:
        f = line.strip().split()
        if not f:
            continue
        if f[0] == "T":
            outputs[admission].append(int(f[1]))
        elif f[0] == "BADM":
            if list(map(int, f[1:])) != [admission, 1]:
                raise RuntimeError("bad admission " + line)
            admission += 1
        elif f[0] == "BT":
            outputs[int(f[1])].append(int(f[2]))
        elif f[0] == "BDONE":
            slot = int(f[1])
            finished[slot] = f[3]
            if int(f[2]) != len(outputs[slot]):
                raise RuntimeError("wrong BDONE count")
            if len(finished) == 2:
                break
        elif f[0] == "ERR":
            raise RuntimeError(line.strip())
    if (admission != 2 or finished != {0: "length", 1: "cancel"} or outputs[0] != references[0]
            or outputs[1] != references[1][:len(outputs[1])]):
        raise RuntimeError(f"batch control mismatch {outputs} {finished}")
    print(lines[0].replace(f"BGEN 0 {n} ", "BGEN 0 1 ", 1),
          file=worker.stdin, flush=True)
    first, admission_end = receive(worker, "BADM")
    if admission_end != "BADM 0 0" or first != references[0][:1]:
        raise RuntimeError(f"one-token admission failed {first} {admission_end}")
    replay = singleton_reference(worker, prompts[0], n)
    if replay["ids"] != references[0]:
        raise RuntimeError("ordinary GEN failed after batch")
    print(json.dumps(dict(control=finished, outputs=outputs, resumed_gen=replay)), flush=True)


def main():
    import argparse
    import os
    from pathlib import Path
    import subprocess
    import threading

    from slot_http import Server

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("batch", "snap"))
    parser.add_argument("--ids", required=True, type=Path)
    parser.add_argument("--depth", type=int, help="prefix length for snap, shortest prompt for batch")
    parser.add_argument("--count", type=int, help="number of output tokens")
    parser.add_argument("--new", type=int, default=128, help="additional prompt tokens in snap mode")
    parser.add_argument("--slots", type=int, help="total sessions including the live one")
    parser.add_argument("--transition", action="store_true", help="also check resuming DFly after compaction")
    parser.add_argument("--resume-k", type=int, choices=range(1, 8), help="draft cap for the surviving request")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    cmd = options.command[1:] if options.command[:1] == ["--"] else options.command
    if not cmd or "--serve" not in cmd:
        parser.error("supply the worker command with --serve after --")
    snap = options.mode == "snap"
    depth = options.depth if options.depth is not None else (131072 if snap else 32)
    slots = options.slots if options.slots is not None else (4 if snap else 16)
    count = options.count if options.count is not None else (128 if snap else 32)
    if depth < 1 or not 2 <= slots <= (4 if snap else 16) or count < 3 or options.new < 1:
        parser.error("check depth, slot count, additional token count and output count")
    if options.transition and (snap or count < 7 or "dfly" not in cmd):
        parser.error("--transition requires batch mode, --draft dfly and at least 7 tokens")
    if options.resume_k and not options.transition:
        parser.error("--resume-k requires --transition")
    ids = list(map(int, options.ids.read_text().replace(",", " ").split()))
    if len(ids) < depth + (options.new if snap else 14 * (slots-1)) or (snap and depth % 4):
        parser.error("need enough corpus IDs and a pool-aligned snap depth")
    env = dict(os.environ, STRATA_HY41_SESSION_SLOTS=str(slots if snap else 0),
               STRATA_HY41_BATCH_SLOTS=str(0 if snap else slots))
    with subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        try:
            for line in p.stdout:
                if line.startswith("READY "):
                    break
                if line.startswith("ERR "):
                    raise RuntimeError(line.strip())
            else:
                raise RuntimeError("engine stopped before READY")
            if not snap:
                prompts = [ids[i*13:i*13+depth+i] for i in range(slots)]
                refs = {tuple(q): singleton_reference(p, q, count) for q in prompts}
                first = [refs[tuple(q)]["ids"] for q in prompts[:2]]
                control(p, prompts[:2], first)
            with Server(p, 1 if snap else slots) as http:
                threading.Thread(target=http.serve_forever, daemon=True).start()
                try:
                    if snap:
                        switch(http.server_port, ids, depth, options.new, count)
                    else:
                        widths = sorted({w for w in (1, 2, 4, 8, 16, slots) if w <= slots})
                        batch(http.server_port, ids, widths, count, depth, lambda q, _: refs[tuple(q)])
                        if options.transition:
                            transition(http.server_port, prompts[:2], first, dfly_max=options.resume_k)
                finally:
                    http.shutdown()
        finally:
            if p.poll() is None:
                p.stdin.write("QUIT\n")
                p.stdin.flush()
        if p.wait():
            raise RuntimeError("engine shutdown failed")


if __name__ == "__main__":
    main()
