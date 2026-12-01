"""Stands in for the advisor's evaluator_main.py --action speed in the runner tests.

Prints the same "Running ..." line before each setting and writes the same JSON shape. For each
setting it waits 0.1 s, as the real one does while it builds the prompt, then sends one chat
request saying "b=<batch> p=<prefill>" so the fake server's memory
changes. Numbers are made up but predictable: mean_ttft_ms = 100 * run + batch, where run is the
number at the end of --base-url-name ("...-run2" gives 2).

Like the real one, a failed request does not stop it: the setting gets no row ("Batch completely
failed!") and it moves on, then writes its JSON at the very end.

FAKE_EVAL_MODE: ok, drop_row (b4/p4096/different has no row), partial (b2/p1024/same has 1 of 2
successes).
"""

import argparse
import json
import os
import re
import time
import urllib.request

MODE = os.environ.get("FAKE_EVAL_MODE", "ok")


def ask(base_url, model, text):
    request = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps({"model": model, "messages": [{"role": "user", "content": text}]}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        response.read()


def main():
    parser = argparse.ArgumentParser()
    for name in ("--action", "--model", "--base-url", "--base-url-name", "--output-json"):
        parser.add_argument(name, required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--batch-sizes", default="1,2,4")
    parser.add_argument("--prefill-tokens", default="1024,4096")
    parser.add_argument("--max-output-tokens", type=int, default=128)
    parser.add_argument("--enable-thinking", action="store_true")
    args = parser.parse_args()
    run = int(re.search(r"run(\d+)$", args.base_url_name)[1])
    rows = []
    for batch in [int(x) for x in args.batch_sizes.split(",")]:
        for prefill in [int(x) for x in args.prefill_tokens.split(",")]:
            for prompt_type in ("same", "different"):
                print(f"Running batch_size={batch}, prefill={prefill}, prompt={prompt_type}...")
                # The real evaluator builds its prompt (tiktoken counting) before sending.
                time.sleep(0.1)
                try:
                    ask(args.base_url, args.model, f"b={batch} p={prefill}")
                except OSError:
                    print("Batch completely failed!")
                    continue
                if MODE == "drop_row" and (batch, prefill, prompt_type) == (4, 4096, "different"):
                    print("Batch completely failed!")
                    continue
                ok = batch
                if MODE == "partial" and (batch, prefill, prompt_type) == (2, 1024, "same"):
                    ok = 1
                rows.append(
                    {
                        "case_name": args.base_url_name,
                        "batch_size": batch,
                        "prefill_target": prefill,
                        "prompt_type": prompt_type,
                        "success_count": ok,
                        "total_requests": batch,
                        "mean_ttft_ms": 100.0 * run + batch,
                        "mean_tpot_ms": 10.0 * run,
                        "pp_tps": 1000.0 * run,
                        "tg_tps": 50.0 * run,
                        "e2e_latency_sec": 1.5 * run,
                        "throughput": 40.0 * run,
                        "peak_mem": "N/A",
                    }
                )
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump({"suite": "speed", "case_name": args.base_url_name, "records": rows}, f)
    print("Evaluation completed.")


if __name__ == "__main__":
    main()
