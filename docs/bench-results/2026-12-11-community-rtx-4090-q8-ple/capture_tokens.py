#!/usr/bin/env python3
"""Isolated correctness run: invoke this from the tested Strata checkout's terminal directory."""
import argparse
import functools
import hashlib
import json
import os
import sys
import threading
from pathlib import Path


def instrument(engine_class, trace):
    original = engine_class.generate
    lock = threading.Lock()

    @functools.wraps(original)
    def generate(engine, ids, max_new, *args, **kwargs):
        tokens = []
        iterator = original(engine, ids, max_new, *args, **kwargs)
        outcome = "engine_exhausted"
        try:
            for token in iterator:
                if token is not None:
                    if type(token) is not int or token < 0:
                        raise ValueError("unexpected value from StrataEngine.generate")
                    tokens.append(token)
                yield token
        except GeneratorExit:
            # The HTTP frontend closes the generator as soon as it sees a stop ID.
            outcome = "consumer_closed"
            raise
        except BaseException:
            outcome = "error"
            raise
        finally:
            try:
                iterator.close()
            finally:
                prompt = json.dumps(ids, separators=(",", ":")).encode()
                row = {"prompt_count": len(ids), "prompt_ids_sha256": hashlib.sha256(prompt).hexdigest(),
                       "max_new": max_new, "outcome": outcome, "token_ids": tokens}
                with lock:
                    trace.write(json.dumps(row, separators=(",", ":")) + "\n")
                    trace.flush()

    engine_class.generate = generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True, help="new private JSONL file")
    args = parser.parse_args()
    if not Path("serve/server.py").is_file():
        parser.error("run in the isolated checkout's terminal directory")
    sys.path.insert(0, str(Path.cwd()))
    from serve import server
    fd = os.open(args.trace, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as trace:
        instrument(server.StrataEngine, trace)
        return server.main(["--engine", "strata", "--config", str(args.config),
                            "--host", "127.0.0.1", "--port", "28295"])


if __name__ == "__main__":
    sys.exit(main())
