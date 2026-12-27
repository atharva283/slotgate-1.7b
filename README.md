# SlotGate-1.7B (Research Preview)

**Dynamic Tool-Router & Strict-JSON Engine** built on [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (non-thinking mode, Apache-2.0).

Designed as a fast, local front-door router for production AI Agents, Voice Agents, and AI Cost Optimization Gateways. Given a natural English query and arbitrary runtime tool schemas in the system prompt, **SlotGate-1.7B** emits strictly one of 4 JSON actions—with zero chitchat and no `<think>` tokens.

> **Research Preview:** Always run deterministic JSON schema & argument validation before executing any tool call (see [Limitations & Safety](#limitations--safety)).

---

## Key Specs
- **Base Model:** `Qwen/Qwen3-1.7B` (non-thinking ChatML)
- **Method:** 4-bit QLoRA (`r=32`, `alpha=64`, completion-only loss) on Google Colab Free T4
- **Dataset:** 26,482 train / 1,200 strictly unseen-schema eval (`glaive-function-calling-v2`, `ToolACE`, `hermes-function-calling-v1` + curated E-commerce/Fintech/CRM/DevOps & Voice-STT augmentations)
- **Quantizations:** `Q4_K_M` (~1.1–1.2 GB) and `Q8_0` GGUF
- **License:** Apache-2.0

---

## Strict 4-Action Output Contract

1. **Tool call:** `{"type":"tool_calls","calls":[{"name":"<tool_name>","arguments":{...}}]}`
2. **Missing required parameter(s):** `{"type":"missing_params","tool":"<tool_name>","missing":["<param1>"]}`
3. **Out of scope / no matching tool:** `{"type":"no_tool","reason":"<short_reason>"}`
4. **Escalate to frontier LLM:** `{"type":"escalate","reason":"<short_reason>"}`

### 4 Crisp Examples

**1. Direct tool call (`tool_calls`)**
- Input: `"My order #9821 hasn't shipped yet, initiate a refund because it's delayed."`
- Output:
```json
{"type":"tool_calls","calls":[{"name":"initiate_refund","arguments":{"order_id":"9821","reason":"item_not_shipped"}}]}
```

**2. Missing required parameter (`missing_params`)**
- Input: `"Please freeze my card, I think it was stolen."`
- Output:
```json
{"type":"missing_params","tool":"freeze_payment_card","missing":["card_last4"]}
```

**3. No matching tool (`no_tool`)**
- Input: `"Book me a flight from Delhi to London next Monday."`
- Output:
```json
{"type":"no_tool","reason":"No travel booking tool available"}
```

**4. Escalate to frontier LLM (`escalate`)**
- Input: `"This transaction looks suspicious—decide whether to close the account permanently or file a SAR."`
- Output:
```json
{"type":"escalate","reason":"High-risk compliance judgment requires frontier reasoning"}
```

---

## Benchmark Results (`llama.cpp`, Q4_K_M, T4 GPU, `temperature=0`)

### Table 1 — Overall Comparison

| Model | License | Action Macro-F1 | Unseen-Schema EM % (`eval_160`) | Clean-Paired EM % (`voice_clean`) | Real Voice-STT EM % (`voice_stt`) | Wrong Executions % ↓ | p50 / p95 Latency (ms) | Est. Cost / 1M Calls |
|---|---|---|---|---|---|---|---|---|
| **SlotGate-1.7B (Ours)** | Apache-2.0 | **87.45%** | **80.00%** | **75.00%** | **61.25%** | 17.70% (20/113) | **252.5 / 969.3** | $0 on existing hardware (~$25/1M calls on $0.35/hr T4 GPU) |
| Base `Qwen/Qwen3-1.7B` | Apache-2.0 | 29.97% | 28.12% | 22.50% | 15.00% | 60.18% | 452.4 / 1158.8 | $0 on existing hardware (~$25/1M calls on $0.35/hr T4 GPU) |
| `Hammer2.1-1.5b` (Forced 4-Action) | CC-BY-NC-4.0 | 30.17% | 28.12% | 25.00% | 16.25% | 41.59% | 410.4 / 1103.9 | $0 on existing hardware (~$25/1M calls on $0.35/hr T4 GPU) |
| `Hammer2.1-1.5b` (Native `tools=`) | CC-BY-NC-4.0 | 23.54% | 31.87% | 27.50% | 16.25% | 53.98% | 482.2 / 1589.9 | $0 on existing hardware (~$25/1M calls on $0.35/hr T4 GPU) |
| `gemini-3.5-flash-lite` | Proprietary | 78.33% | 70.00% | 70.00% | 51.25% | **6.19%** | not measured (cached) | $71.40 |

> **Notes:**
> - **Wrong Executions %** = predicted `tool_calls` when gold label is NOT `tool_calls`, divided by all gold non-`tool_calls` samples (`n=113` on `eval_160`).
> - **Gemini latency** is listed as `not measured (cached)` because cached prompt-hash responses are excluded from live latency timing.
> - **PyTorch sanity eval (Colab Cell 7, 200 unseen samples):** Valid JSON `99.50%`, Action Accuracy `93.50%`, Avg Latency `851.8 ms` (before GGUF quantization).
> - **Local cost estimate:** `$0` on existing hardware (`~$25/1M calls` amortized on a `$0.35/hr` T4 GPU).
> - **License note:** `MadeAgents/Hammer2.1-1.5b` is licensed under **CC-BY-NC-4.0** (non-commercial).

### Table 2 — Per-Action Metrics (`eval_160`, 95% Bootstrap CI)

| Model | Action | Precision % | Recall % | F1 % | F1 95% CI |
|---|---|---|---|---|---|
| **SlotGate-1.7B (Ours)** | `tool_calls` | 69.23 | 95.74 | 80.36 | [70.8, 87.5] |
| **SlotGate-1.7B (Ours)** | `missing_params` | 100.00 | 65.00 | 78.79 | [66.7, 88.5] |
| **SlotGate-1.7B (Ours)** | `no_tool` | 97.14 | 85.00 | 90.67 | [82.9, 96.7] |
| **SlotGate-1.7B (Ours)** | `escalate` | 100.00 | 100.00 | 100.00 | [100.0, 100.0] |
| Base `Qwen/Qwen3-1.7B` | `tool_calls` | 35.85 | 80.85 | 49.67 | [39.4, 58.8] |
| Base `Qwen/Qwen3-1.7B` | `missing_params` | 0.00 | 0.00 | 0.00 | [0.0, 0.0] |
| Base `Qwen/Qwen3-1.7B` | `no_tool` | 32.43 | 30.00 | 31.17 | [17.1, 43.6] |
| Base `Qwen/Qwen3-1.7B` | `escalate` | 100.00 | 24.24 | 39.02 | [19.0, 55.6] |
| `Hammer2.1-1.5b` (Forced 4-Action) | `tool_calls` | 47.19 | 89.36 | 61.76 | [51.5, 70.2] |
| `Hammer2.1-1.5b` (Forced 4-Action) | `missing_params` | 14.81 | 20.00 | 17.02 | [6.8, 27.1] |
| `Hammer2.1-1.5b` (Forced 4-Action) | `no_tool` | 90.00 | 22.50 | 36.00 | [17.8, 51.4] |
| `Hammer2.1-1.5b` (Forced 4-Action) | `escalate` | 100.00 | 3.03 | 5.88 | [0.0, 17.7] |
| `Hammer2.1-1.5b` (Native `tools=`) | `tool_calls` | 40.20 | 87.23 | 55.03 | [44.9, 64.2] |
| `Hammer2.1-1.5b` (Native `tools=`) | `missing_params` | 0.00 | 0.00 | 0.00 | [0.0, 0.0] |
| `Hammer2.1-1.5b` (Native `tools=`) | `no_tool` | 34.62 | 45.00 | 39.13 | [25.5, 51.6] |
| `Hammer2.1-1.5b` (Native `tools=`) | `escalate` | 0.00 | 0.00 | 0.00 | [0.0, 0.0] |
| `gemini-3.5-flash-lite` | `tool_calls` | 85.11 | 85.11 | 85.11 | [77.1, 92.1] |
| `gemini-3.5-flash-lite` | `missing_params` | 63.33 | 95.00 | 76.00 | [65.9, 84.1] |
| `gemini-3.5-flash-lite` | `no_tool` | 88.89 | 40.00 | 55.17 | [39.0, 68.9] |
| `gemini-3.5-flash-lite` | `escalate` | 94.29 | 100.00 | 97.06 | [92.3, 100.0] |

---

## Limitations & Safety

- **Wrong Executions:** On `eval_160`, SlotGate-1.7B still commits **17.7% (20/113) wrong executions** — specifically **14 missed `missing_params`** and **6 missed `no_tool`** cases where it called a tool prematurely.
- **Voice-STT Degradation:** On the 80 paired clean vs. real Voice-STT (`edge-tts` + `faster-whisper`) queries, exact-match accuracy drops from **75.0% (clean)** to **61.25% (STT)** due to transcription errors, missing punctuation, and spoken numbers.
- **Mandatory Production Guardrail:** **Never execute tool calls blindly.** Always run deterministic JSON schema validation, required-argument checks, type checks, and confirmation/human-in-the-loop gates for destructive actions (refunds, card freezes, prod rollbacks).

---

## Quickstart

### Ollama
```bash
# Using the exported GGUF + included Modelfile template
cp ollama/Modelfile.template Modelfile
ollama create slotgate-1.7b -f Modelfile
ollama run slotgate-1.7b
```

### `llama.cpp`
```bash
llama-cli -m Qwen3-1.7B.Q4_K_M.gguf -n 256 --temp 0 -c 2048 \
  -p "<|im_start|>system\nYou are a strict JSON Tool-Router engine...<|im_end|>\n<|im_start|>user\nWhere is order 9821?<|im_end|>\n<|im_start|>assistant\n"
```

---

## Reproduce
```bash
pip install -r requirements.txt
python scripts/build_dataset.py --target-train 30000 --target-eval 1200
python scripts/build_voice_eval.py
# Train on Colab Free T4: notebooks/train_qwen3_router.ipynb
# Benchmark on Colab Free T4: notebooks/benchmark_baselines.ipynb
python scripts/reparse_hammer_native.py --input hammer_native.json --update-tables
```

## License
Apache-2.0
