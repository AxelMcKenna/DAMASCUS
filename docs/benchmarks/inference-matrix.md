# Drafting ablation and resident first-token latency

Use an Apple Silicon Mac with Metal and the same Llama 3.2 3B Instruct Q4_K_M GGUF as the [published M5 tests](m5-oneshot.md). Run from the repository root with the Release build.

```sh
make -j
python3 tools/bench_inference.py --damascus build/damascus --gguf "$GGUF" > inference-matrix.json
```

The matrix covers the repeating capitals control and four tasks from the frozen speculative panel. Each task runs with its original prompt and with 250 or 650 words of fixed architecture notes prepended. The report includes the actual BOS-inclusive token count and full prompt. The larger cases use synthetic added context. The harness checks that prompt and completion fit the Metal context limit.

Each case runs three drafting-on and three drafting-off samples in alternating pair order, on the same binary. The decode timer covers 512 tokens after the first by default. The report includes median throughput, the ratio of those medians, accepted draft tokens per verification batch, and the first differing output index against the first drafting-off run, if any. A parity failure leaves the JSON available and exits with status 1. Zero verification batches is valid and leaves the per-batch metric undefined.

Resident first-token latency includes tokenization, prefill and greedy selection. The model, Metal state and KV allocation are warmed before timing. Every timed request resets the KV length and recomputes the prompt. Each prompt has 20 timed requests by default. Prompts at or below 16 tokens also run in a separate process warmed with a longer prompt, which exposes the first-token path after the MPS weights are initialized. The JSON records the Metal kernel, raw times, median and nearest-rank p95. The scope is in-process latency through sampling.
