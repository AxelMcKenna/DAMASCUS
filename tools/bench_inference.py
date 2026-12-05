"""Measure paired drafting throughput and warm resident first-token latency."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PREFILL = r"^\[prefill\] (quantized Metal|Metal MPS), (\d+) rows$"
GPU_CONTEXT_LIMIT = 2048
DECODE_ORDER = (True, False, False, True, True, False)


def run(args, *command, drafting=True):
    env = dict(os.environ, DAMASCUS_TRACE_PREFILL="1", DAMASCUS_TRACE_DECODE="1")
    env.pop("DAMASCUS_CHAIN", None)
    env.pop("DAMASCUS_NO_DRAFT", None)
    if not drafting:
        env["DAMASCUS_NO_DRAFT"] = "1"
    return subprocess.run(
        [args.damascus, command[0], args.gguf, *command[1:]],
        env=env, capture_output=True, text=True, errors="replace", timeout=300, check=True,
    )


def resident(args, prompt, profile):
    count = args.resident_reps
    result = run(args, "--bench-resident", str(count), profile, prompt)
    records = re.findall(r"^resident: (\d+) prompt tokens, first (\d+), ([\d.]+) ms$",
                         result.stdout, re.MULTILINE)
    kernels = re.findall(PREFILL, result.stderr, re.MULTILINE)
    if len(records) != count or len(kernels) != count + 1:
        raise RuntimeError("expected one Metal prefill per resident sample and warmup")
    lengths, first, timings = zip(*records)
    kernel_names, kernel_lengths = zip(*kernels[1:])
    if len(set(lengths)) != 1 or len(set(first)) != 1 or len(set(kernel_names)) != 1:
        raise RuntimeError("inconsistent resident benchmark samples")
    if lengths != kernel_lengths or (profile == "mixed" and kernels[0][0] != "Metal MPS"):
        raise RuntimeError("unexpected resident prefill path")
    timings = list(map(float, timings))
    if min(timings) <= 0:
        raise RuntimeError("non-positive resident latency")
    return dict(profile=profile, kernel=kernel_names[0], prompt_tokens=int(lengths[0]),
                first_token=int(first[0]), samples_ms=timings,
                median_ms=statistics.median(timings),
                p95_ms=sorted(timings)[math.ceil(0.95 * count) - 1])


def decode(args, prompt, prompt_count, drafting):
    result = run(args, "--generate-bos", str(args.decode_tokens + 1), prompt, drafting=drafting)
    input_ids, output_ids = [
        json.loads(re.search(rf"^{name} ids: (\[.*\])$", result.stdout, re.MULTILINE)[1])
        for name in ("prompt", "generated")
    ]
    tokens, ms = re.search(r"\[timing\] decode: (\d+) tok in ([\d.]+) ms", result.stderr).groups()
    batches, accepted = map(int, re.search(
        r"(\d+) verification batches, (\d+) matched draft tokens", result.stderr
    ).groups())
    kernels = re.findall(PREFILL, result.stderr, re.MULTILINE)
    if (len(input_ids) != prompt_count or input_ids[0] != 128000
            or len(output_ids) != args.decode_tokens + 1 or int(tokens) != args.decode_tokens
            or float(ms) <= 0 or len(kernels) != 1 or int(kernels[0][1]) != prompt_count):
        raise RuntimeError("unexpected token counts, timing or Metal prefill diagnostic")
    if "fallback steps" in result.stderr:
        raise RuntimeError("decode left the Metal chain")
    if (not drafting and (batches or accepted)) or accepted > min(7 * batches, args.decode_tokens):
        raise RuntimeError("inconsistent draft verification counters")
    return dict(drafting=drafting, decode_ms=float(ms),
                tokens_per_second=args.decode_tokens * 1000 / float(ms),
                batches=batches, accepted=accepted,
                accepted_per_batch=accepted / batches if batches else None,
                input_ids=input_ids, output_ids=output_ids)


def measure_case(args, prompt):
    baseline = resident(args, prompt, "same")
    prompt_count = baseline["prompt_tokens"]
    if prompt_count + args.decode_tokens > GPU_CONTEXT_LIMIT:
        raise ValueError(f"{prompt_count} prompt tokens leave insufficient Metal decode capacity")
    resident_samples = [baseline]
    if prompt_count <= 16:
        resident_samples.append(resident(args, prompt, "mixed"))

    rows = [decode(args, prompt, prompt_count, enabled) for enabled in DECODE_ORDER]
    reference = next(row["output_ids"] for row in rows if not row["drafting"])
    input_ids = rows[0]["input_ids"]
    for row in rows:
        if row.pop("input_ids") != input_ids:
            raise RuntimeError("input token IDs changed between runs")
        output_ids = row["output_ids"]
        row["first_mismatch_index"] = next(
            (i for i, (expected, actual) in enumerate(zip(reference, output_ids))
             if expected != actual), None,
        )
    on = [row for row in rows if row["drafting"]]
    off = [row for row in rows if not row["drafting"]]
    on_rate = statistics.median(row["tokens_per_second"] for row in on)
    off_rate = statistics.median(row["tokens_per_second"] for row in off)
    batches = sum(row["batches"] for row in on)
    accepted = sum(row["accepted"] for row in on)
    return dict(prompt_tokens=prompt_count, input_ids=input_ids, resident=resident_samples,
                drafting_on_median_tok_s=on_rate, drafting_off_median_tok_s=off_rate,
                speedup=on_rate / off_rate, accepted_per_batch=accepted / batches if batches else None,
                output_parity=all(row["first_mismatch_index"] is None for row in rows),
                decode=rows)


def workloads():
    panel_path = ROOT / "docs/benchmarks/m5-spec-panel.json"
    panel = json.loads(panel_path.read_text(encoding="utf-8"))["prompts"]
    context = (ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8").split()
    for name, task in {"capitals": "The capital of France is",
                       **{name: panel[name] for name in ("analysis", "coding", "editing", "fiction")}}.items():
        for length in (0, 250, 650):
            prefix = " ".join(context[:length])
            yield name, length, f"Reference notes:\n{prefix}\n\nTask:\n{task}" if prefix else task


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--damascus", required=True)
    parser.add_argument("--gguf", required=True)
    parser.add_argument("--decode-tokens", type=int, default=512)
    parser.add_argument("--resident-reps", type=int, default=20)
    args = parser.parse_args()
    if not 16 <= args.decode_tokens < GPU_CONTEXT_LIMIT or not 1 <= args.resident_reps <= 10000:
        parser.error("invalid decode token or resident repetition count")

    rows = []
    try:
        for name, context_words, prompt in workloads():
            print(f"Measuring {name}, {context_words} context words", file=sys.stderr, flush=True)
            rows.append(dict(task=name, context_words=context_words, prompt=prompt,
                             **measure_case(args, prompt)))
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"DAMASCUS exited {exc.returncode}: {exc.stderr.strip()}") from exc

    chip = None
    if platform.system() == "Darwin":
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    print(json.dumps(dict(machine=platform.machine(), os=platform.platform(), chip=chip,
                          binary_sha256=sha256(args.damascus), gguf_sha256=sha256(args.gguf),
                          decode_tokens=args.decode_tokens, cases=rows), indent=2))
    return 0 if all(row["output_parity"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
