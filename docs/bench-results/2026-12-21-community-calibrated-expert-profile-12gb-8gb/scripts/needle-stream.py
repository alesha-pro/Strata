"""Engine-neutral needle test over the OpenAI streaming API (works without llama.cpp's /tokenize and timings).

Hides 3 codes at 10/50/90% depth in ~N tokens of filler, asks for them (recall, prefill time), then asks a follow-up
on the same prefix to measure decode speed at that depth (the engine's prefix cache should reuse the read text).
Usage: python3 -I needle-stream.py <port> <target_tokens>
"""
import json
import random
import sys
import time
import urllib.request

SUBJECTS = ["The surveyor", "A night-shift engineer", "The river pilot", "An archivist", "The orchard keeper",
            "A rail inspector", "The lighthouse mechanic", "A ferry captain", "The glassblower", "A cartographer"]
VERBS = ["recorded", "noticed", "repaired", "measured", "catalogued", "described", "sketched", "questioned"]
OBJECTS = ["the tide tables", "a cracked bearing", "the north fence", "seventeen crates of slate", "the signal lamp",
           "an unfinished ledger", "the pump house valves", "a map of the old quarry", "the copper wiring"]
PLACES = ["near the eastern dock", "before the autumn fair", "under a grey sky", "beside the mill race",
          "after the second bell", "in the drafty storeroom", "along the canal towpath", "at the edge of town"]
NEEDLES = [(0.10, "AMBER-7319"), (0.50, "COBALT-4862"), (0.90, "VIOLET-1057")]
QUESTION = ("\n\nThe text above contains exactly three sentences that start with 'IMPORTANT:' and give a "
            "secret access code. List all three codes, in the order they appear, and nothing else.")
FOLLOW_UP = "Now write a 300-word story about the lighthouse mechanic from the text."


def stream(port, messages, max_tokens):
    """Return (text, prompt_tokens, completion_tokens, ttft_s, decode_tok_s)."""
    body = {"model": "x", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start, first, last, parts, usage = time.time(), None, None, [], {}
    with urllib.request.urlopen(req, timeout=10800) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            msg = json.loads(line[5:])
            usage = msg.get("usage") or usage
            for choice in msg.get("choices", []):
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece:
                    now = time.time()
                    first = first or now
                    last = now
                    parts.append(piece)
    if first is None:
        raise RuntimeError("the server streamed no content")
    n = usage.get("completion_tokens") or len(parts)
    decode = (n - 1) / (last - first) if last > first else float("nan")
    return "".join(parts), usage.get("prompt_tokens"), n, first - start, decode


def filler_sentence(rng):
    return (f"{rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(OBJECTS)} {rng.choice(PLACES)}, "
            f"logging entry {rng.randint(100, 99999)} in volume {rng.randint(1, 400)}.")


def tokens_per_sentence(port, rng):
    sample = " ".join(filler_sentence(rng) for _ in range(400))
    _, with_sample, _, _, _ = stream(port, [{"role": "user", "content": sample}], 1)
    _, bare, _, _, _ = stream(port, [{"role": "user", "content": "x"}], 1)
    if not with_sample or not bare:
        raise RuntimeError("the server returned no usage.prompt_tokens; cannot size the haystack")
    return (with_sample - bare) / 400


def build_haystack(port, target):
    rng = random.Random(42)
    n = int(target / tokens_per_sentence(port, rng))
    sentences = [filler_sentence(rng) for _ in range(n)]
    for depth, code in sorted(NEEDLES, reverse=True):
        sentences.insert(int(n * depth), f"IMPORTANT: the secret access code for vault {code[:3]} is {code}.")
    return " ".join(sentences)


def main():
    port, target = int(sys.argv[1]), int(sys.argv[2])
    hay = build_haystack(port, target)
    messages = [{"role": "user", "content": hay + QUESTION}]
    t0 = time.time()
    ans, n_prompt, _, ttft, _ = stream(port, messages, 200)
    found = [code for _, code in NEEDLES if code in ans]
    print(f"prompt tokens: {n_prompt}", flush=True)
    print(f"answer: {ans.strip()[:300]!r}")
    print(f"recall: {len(found)}/3 {found}")
    print(f"prefill: {ttft:.0f} s ({(n_prompt or 0) / ttft:.0f} tok/s); wall {time.time() - t0:.0f} s", flush=True)
    follow = messages + [{"role": "assistant", "content": ans}, {"role": "user", "content": FOLLOW_UP}]
    for run in (1, 2):
        _, n_prompt2, n, ttft2, tps = stream(port, follow, 300)
        print(f"decode at depth run{run}: {tps:.1f} tok/s ({n} tok, prompt {n_prompt2}, first token {ttft2:.1f} s)",
              flush=True)


if __name__ == "__main__":
    main()
