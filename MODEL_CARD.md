---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
language:
  - en
pipeline_tag: text-generation
library_name: gguf
tags:
  - function-calling
  - tool-routing
  - json
  - agents
  - voice-agents
  - qwen3
  - qlora
  - unsloth
  - ollama
  - llama-cpp
---

# SlotGate-1.7B (Research Preview)

**SlotGate-1.7B** is a compact, non-thinking **Dynamic Tool-Router & Strict-JSON Engine** fine-tuned from [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0) on a single Google Colab Free T4 GPU using Unsloth QLoRA.

It replaces expensive frontier LLM calls for routine API routing by mapping natural English queries + runtime JSON tool schemas into exactly **one of 4 strict JSON actions**—with zero chitchat and no `<think>` blocks.

---

## Intended Use
- **AI Agents & Voice Agents** needing fast, local strict-JSON routing and slot checking (`missing_params`).
- **AI Cost Optimization Gateways** routing routine actions locally while escalating ambiguous/high-risk queries (`escalate`) to frontier LLMs.
- **Self-Hosted / Privacy-Sensitive Ops** (E-commerce, Fintech, CRM, DevOps) running via Ollama or `llama.cpp`.

## Out-of-Scope
- General-purpose chat, creative writing, or long-horizon reasoning.
- Unvalidated execution of destructive API actions (see [Limitations & Safety](#limitations--safety)).

---

## Training Summary
- **Base Model:** `Qwen/Qwen3-1.7B` (non-thinking ChatML)
- **Method:** 4-bit QLoRA (`r=32`, `lora_alpha=64`, completion-only loss via `train_on_responses_only`, 1 epoch, `1,656` steps, final training loss `0.0426`)
- **Dataset:** `26,482` train / `1,200` strictly unseen-schema eval (`glaiveai/glaive-function-calling-v2`, `Team-ACE/ToolACE`, `NousResearch/hermes-function-calling-v1`, plus curated E-commerce, Fintech, CRM, DevOps, negative/escalation, and Voice-STT noise samples)
- **Exports:** `Q4_K_M` GGUF (`Qwen3-1.7B.Q4_K_M.gguf`), `Q8_0` GGUF (`Qwen3-1.7B.Q8_0.gguf`), LoRA adapter
- **Hardware:** 1× Google Colab Free T4 (16 GB VRAM), ~3h 13m training time

---

## Output Contract

```text
1) {"type":"tool_calls","calls":[{"name":"<tool_name>","arguments":{...}}]}
2) {"type":"missing_params","tool":"<tool_name>","missing":["<param1>"]}
3) {"type":"no_tool","reason":"<short_reason>"}
4) {"type":"escalate","reason":"<short_reason>"}
```

### Examples

| Query | JSON Output |
|---|---|
| `"My order #9821 hasn't shipped yet, initiate a refund because it's delayed."` | `{"type":"tool_calls","calls":[{"name":"initiate_refund","arguments":{"order_id":"9821","reason":"item_not_shipped"}}]}` |
| `"Please freeze my card, I think it was stolen."` | `{"type":"missing_params","tool":"freeze_payment_card","missing":["card_last4"]}` |
| `"Book me a flight from Delhi to London next Monday."` | `{"type":"no_tool","reason":"No travel booking tool available"}` |
| `"This transaction looks suspicious—decide whether to close the account permanently or file a SAR."` | `{"type":"escalate","reason":"High-risk compliance judgment requires frontier reasoning"}` |

---

## Evaluation (`llama.cpp`, Q4_K_M, T4 GPU, `temperature=0`)

### Table 1 — Overall Comparison

| Model | License | Action Macro-F1 | Unseen-Schema EM % (`eval_160`) | Clean-Paired EM % (`voice_clean`) | Real Voice-STT EM % (`voice_stt`) | Wrong Executions % ↓ | p50 / p95 Latency (ms) | Est. Cost / 1M Calls |
|---|---|---|---|---|---|---|---|---|
| **SlotGate-1.7B (Ours)** | Apache-2.0 | **87.45%** | **80.00%** | **75.00%** | **61.25%** | 17.70% (20/113) | **252.5 / 969.3** | $0 on existing hardware (~$25/1M calls on $0.35/hr T4 GPU) |
| Base `Qwen/Qwen3-1.7B` | Apache-2.0 | 29.97% | 28.12% | 22.50% | 15.00% | 60.18% | 452.4 / 1158.8 | $0 on existing hardware (~$25/1M calls on $0.35/hr T4 GPU) |
| `Hammer2.1-1.5b` (Forced 4-Action) | CC-BY-NC-4.0 | 30.17% | 28.12% | 25.00% | 16.25% | 41.59% | 410.4 / 1103.9 | $0 on existing hardware (~$25/1M calls on $0.35/hr T4 GPU) |
| `Hammer2.1-1.5b` (Native `tools=`) | CC-BY-NC-4.0 | 23.54% | 31.87% | 27.50% | 16.25% | 53.98% | 482.2 / 1589.9 | $0 on existing hardware (~$25/1M calls on $0.35/hr T4 GPU) |
| `gemini-3.5-flash-lite` | Proprietary | 78.33% | 70.00% | 70.00% | 51.25% | **6.19%** | not measured (cached) | $71.40 |

> - **Gemini latency:** `not measured (cached)` (cached prompt-hash calls excluded from live timing).
> - **Local cost:** `$0` on existing hardware (`~$25/1M calls` on a `$0.35/hr` T4 GPU).
> - **PyTorch Cell 7 eval (200 unseen samples):** Valid JSON `99.50%`, Action Accuracy `93.50%`, Avg Latency `851.8 ms`.
> - **Hammer2.1-1.5b license:** `CC-BY-NC-4.0` (non-commercial).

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
- **Wrong Executions:** `17.7% (20/113)` on `eval_160` (**14 missed `missing_params`**, **6 missed `no_tool`**).
- **Voice-STT Accuracy Drop:** Accuracy drops from **75.0%** (clean text) to **61.25%** (real Voice-STT transcripts).
- **Required Safeguard:** Always enforce deterministic JSON schema/argument validation and policy gates before executing any returned tool call.

---

## Quickstart

### Ollama
```bash
ollama create slotgate-1.7b -f Modelfile
ollama run slotgate-1.7b
```

### `llama.cpp`
```bash
llama-cli -m Qwen3-1.7B.Q4_K_M.gguf -n 256 --temp 0 -c 2048 \
  -p "<|im_start|>system\nYou are a strict JSON Tool-Router engine...<|im_end|>\n<|im_start|>user\nWhere is order 9821?<|im_end|>\n<|im_start|>assistant\n"
```

## License
Apache-2.0
