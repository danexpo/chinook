#!/usr/bin/env python3
"""Exercise /completion on a local test server with prompt caching enabled.

Run with a fresh slot, e.g. llama-server -m MODEL -np 1 -c 1024 --fnfl-check-state
then python3 fn/tools/check-server-budgets.py --port 8080 --ctx 1024.
Omit --ctx to skip the full-window test on large contexts.
"""

import argparse
import json
import urllib.request


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ctx", type=int, help="context size of one slot")
    parser.add_argument("--full-vocab", action="store_true", help="check unrestricted top-k on standalone engines")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/completion"

    def complete(tokens, **options):
        body = dict(prompt=tokens, cache_prompt=True, temperature=0, return_tokens=True)
        body.update(options)
        request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            if not options.get("stream"):
                return json.load(response)
            events = [json.loads(line[6:]) for line in response if line.startswith(b"data: {")]
            check(events and events[-1]["stop"], "missing final stream event")
            check(all(not e.get("content") and not e.get("tokens") for e in events), "unexpected streamed output")
            return events[-1]

    prompt = list(range(1000, 1128))
    for options in ({"n_predict": 0}, {"max_tokens": 0}, {"stream": True, "n_predict": 0}):
        result = complete(prompt, **options)
        check(result["tokens_predicted"] == 0 and result["stop_type"] == "limit", f"wrong budget for {options}")
        check(not result["content"] and not result["tokens"], "unexpected output on cache-only request")
        follow = complete(prompt + [999], n_predict=1)
        check(follow["tokens_predicted"] == 1, "expected one token after prefill")
        check(follow["timings"]["cache_n"] >= len(prompt), "prefilled tokens were not reused")
        prompt = [t + 128 for t in prompt]

    if args.full_vocab:
        for k in (0, 512):
            result = complete(prompt, n_predict=1, temperature=0.7, top_k=k)
            check(result["tokens_predicted"] == 1, f"standalone sampling failed for top_k={k}")

        # Branch before the recurrent checkpoint. --fnfl-check-state must see the
        # entire retained prefix, including tokens that need to be replayed.
        complete(prompt, n_predict=8, ignore_eos=True)
        branch = complete(prompt[:96] + [900, 901], n_predict=1)
        check(branch["tokens_predicted"] == 1, "failed to decode after prefix truncation")

    if args.ctx:
        tokens = [101 + i % 61 for i in range(args.ctx - 1)]
        result = complete(tokens, n_predict=1)
        check(result["tokens_predicted"] == 1, "lost the last available context position")
    print("Server budget checks passed")


if __name__ == "__main__":
    main()
