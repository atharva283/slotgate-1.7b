# SlotGate-1.7B *(Research Preview)*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Base Model](https://img.shields.io/badge/Base_Model-Qwen3--1.7B-orange.svg)](https://huggingface.co/Qwen/Qwen3-1.7B)
[![Format](https://img.shields.io/badge/Format-GGUF_(Q4__K__M_%7C_Q8__0)-green.svg)](#quickstart)
[![Runtime](https://img.shields.io/badge/Runtime-Ollama_%7C_llama.cpp-purple.svg)](#quickstart)
[![Benchmarks](https://img.shields.io/badge/Macro--F1-87.45%25-brightgreen.svg)](#benchmarks)

**Dynamic Tool-Router & Strict-JSON Engine** fine-tuned from [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (non-thinking mode, Apache-2.0).

SlotGate-1.7B is built as a fast, local front-door router for **production AI Agents, Voice Agents, and AI Cost Optimization Gateways**. Given any natural English query and arbitrary runtime JSON tool schemas in the system prompt, it emits **exactly one of 4 strict JSON actions**—with zero chitchat and zero `<think>` token latency.

> **Research Preview:** Always place deterministic JSON schema validation, required-argument checks, and policy/confirmation gates in front of actual tool execution. See [Limitations & Safety](#limitations--safety).

---

## Architecture

```mermaid
flowchart LR
    U["User Query (Text / Voice-STT)"] --> SG["SlotGate-1.7B (Q4_K_M, local)"]
    S["Runtime Tool Schemas"] --> SG
    SG -->|"tool_calls"| V["Deterministic Schema Validator"]
    V --> API["Execute Backend API"]
    SG -->|"missing_params"| ASK["Prompt User for Missing Slot(s)"]
    SG -->|"no_tool"| REJ["Graceful Fallback / Out-of-Scope"]
    SG -->|"escalate"| LLM["Frontier LLM (GPT / Claude / Gemini)"]
```

---

## Why SlotGate-1.7B?

- **Non-Thinking, Zero-Chitchat JSON:** Disables Qwen3's `<think>` tokens so output starts immediately with `{`.
- **Safe Escalation & Slot Detection:** Instead of blindly guessing missing arguments, it explicitly returns `missing_params`, `no_tool`, or `escalate`.
- **Zero-Shot Schema Generalization:** Trained on shuffled tool orders, distractor injection, and strictly held-out evaluation schemas.
- **Voice-STT Evaluated:** Tested on paired clean vs. real Speech-to-Text transcripts (`edge-tts` + `faster-whisper`) across US, UK, and Indian English voices.
- **Trained on a Single Free T4:** Fully reproducible 4-bit QLoRA pipeline (`r=32`, `alpha=64`, completion-only loss) on Google Colab Free T4 (~3h 13m).

---

## Output Contract

Every response is a single JSON object matching one of four mutually exclusive formats:

```text
1) {"type":"tool_calls","calls":[{"name":"<tool_name>","arguments":{...}}]}
2) {"type":"missing_params","tool":"<tool_name>","missing":["<param1>"]}
3) {"type":"no_tool","reason":"<short_reason>"}
4) {"type":"escalate","reason":"<short_reason>"}
```

### Examples

| Action | User Query | SlotGate-1.7B Output |
|---|---|---|
| `tool_calls` | `"My order #9821 hasn't shipped yet, initiate a refund because it's delayed."` | `{"type":"tool_calls","calls":[{"name":"initiate_refund","arguments":{"order_id":"9821","reason":"item_not_shipped"}}]}` |
| `missing_params` | `"Please freeze my card, I think it was stolen."` | `{"type":"missing_params","tool":"freeze_payment_card","missing":["card_last4"]}` |
| `no_tool` | `"Book me a flight from Delhi to London next Monday."` | `{"type":"no_tool","reason":"No travel booking tool available"}` |
| `escalate` | `"This transaction looks suspicious—decide whether to close the account permanently or file a SAR."` | `{"type":"escalate","reason":"High-risk compliance judgment requires frontier reasoning"}` |

---

## Benchmarks

All local models were evaluated identically using **`llama.cpp` (`Q4_K_M` GGUF, `n_ctx=2048`, `max_tokens=256`, `n_gpu_layers=-1`, `temperature=0`)** on a T4 GPU, excluding 3 warm-up runs.

- **`eval_160`:** 160 balanced samples from strictly unseen tool schemas (`train`/`eval` have zero `schema_sig` overlap).
- **`voice_clean` / `voice_stt`:** 80 paired samples (20 per action) comparing clean text vs. real `edge-tts` + `faster-whisper` (`tiny.en`) transcripts.

### Table 1 — Overall Comparison

| Model | License | Action Macro-F1 | Unseen-Schema EM % (`eval_160`) | Clean-Paired EM % (`voice_clean`) | Real Voice-STT EM % (`voice_stt`) | Wrong Executions % ↓ | p50 / p95 Latency (ms) | Est. Cost / 1M Calls |
|---|---|---|---|---|---|---|---|---|
| **SlotGate-1.7B (Ours)** | Apache-2.0 | **87.45%** | **80.00%** | **75.00%** | **61.25%** | 17.70% (20/113) | **252.5 / 969.3** | $0 on existing hardware (~$25/1M calls on $0.35/hr T4 GPU) |
| Base `Qwen/Qwen3-1.7B` | Apache-2.0 | 29.97% | 28.12% | 22.50% | 15.00% | 60.18% | 452.4 / 1158.8 | $0 on existing hardware (~$25/1M calls on $0.35/hr T4 GPU) |
| `Hammer2.1-1.5b` (Forced 4-Action) | CC-BY-NC-4.0 | 30.17% | 28.12% | 25.00% | 16.25% | 41.59% | 410.4 / 1103.9 | $0 on existing hardware (~$25/1M calls on $0.35/hr T4 GPU) |
| `Hammer2.1-1.5b` (Native `tools=`) | CC-BY-NC-4.0 | 23.54% | 31.87% | 27.50% | 16.25% | 53.98% | 482.2 / 1589.9 | $0 on existing hardware (~$25/1M calls on $0.35/hr T4 GPU) |
| `gemini-3.5-flash-lite` | Proprietary | 78.33% | 70.00% | 70.00% | 51.25% | **6.19%** | not measured (cached) | $71.40 |

**Methodology notes:**
- **Wrong Executions % ↓** = predicted `tool_calls` when gold label is NOT `tool_calls`, divided by all gold non-`tool_calls` samples (`n = 113` on `eval_160`).
- **Gemini latency** is reported as `not measured (cached)` because cached prompt-hash responses are excluded from live latency timing.
- **Baselines** include 8 synthetic few-shot examples (disjoint from eval data); SlotGate-1.7B uses its zero-shot training prompt.
- **PyTorch sanity eval** (Colab Cell 7, 200 unseen samples prior to GGUF export): **99.50%** valid JSON, **93.50%** action accuracy, **851.8 ms** avg latency.
- **License note:** `MadeAgents/Hammer2.1-1.5b` is licensed under **CC-BY-NC-4.0** (non-commercial).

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

- **Wrong Executions:** On `eval_160`, SlotGate-1.7B commits **17.7% (20/113) wrong executions** — **14 missed `missing_params`** and **6 missed `no_tool`** cases where it called a tool prematurely.
- **Voice-STT Degradation:** Exact match drops from **75.0% (clean text)** to **61.25% (real Voice-STT)** due to transcription errors, missing punctuation, and spoken numbers.
- **Mandatory Guardrail:** Never execute returned tool calls blindly. Always validate outputs with deterministic JSON schema validation (`src/router/contract.py` provides `validate_router_output`), type checking, and human confirmation for destructive operations (refunds, card freezes, production rollbacks).

---

## Quickstart

### Ollama
```bash
cp ollama/Modelfile.template Modelfile
# Place Qwen3-1.7B.Q4_K_M.gguf in the same directory (or update the FROM path)
ollama create slotgate-1.7b -f Modelfile
ollama run slotgate-1.7b
```

### `llama.cpp`
```bash
llama-cli -m Qwen3-1.7B.Q4_K_M.gguf -n 256 --temp 0 -c 2048 \
  -p "<|im_start|>system\nYou are a strict JSON Tool-Router engine...<|im_end|>\n<|im_start|>user\nWhere is order 9821?<|im_end|>\n<|im_start|>assistant\n"
```

### Python (Ollama + Deterministic Validation)
```python
import json, urllib.request
from src.router.contract import build_messages, validate_router_output

tools = [{
    "name": "get_order_status",
    "description": "Retrieve shipping status for an order.",
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
}]

messages = build_messages("Where is order 9821?", tools)
payload = json.dumps({
    "model": "slotgate-1.7b",
    "messages": messages,
    "stream": False,
    "options": {"temperature": 0.0, "num_predict": 256},
}).encode("utf-8")

req = urllib.request.Request(
    "http://localhost:11434/api/chat",
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    raw = json.loads(resp.read().decode("utf-8"))["message"]["content"]

ok, err = validate_router_output(raw, tools)
assert ok, f"Blocked invalid tool call: {err}"
print(raw)
```

---

## Repository Structure

```text
.
├── src/router/
│   ├── contract.py           # Strict 4-action schema, normalizer & validator
│   ├── augment.py            # Distractor injection, Voice-STT noise & schema signatures
│   ├── synthetic_data.py     # Curated business tools (E-commerce, Fintech, CRM, DevOps)
│   └── hf_loaders.py         # Stream/filter Glaive v2, ToolACE, Hermes FC (+ xLAM w/ HF_TOKEN)
├── scripts/
│   ├── build_dataset.py      # Builds unseen-schema split train.jsonl & eval.jsonl
│   ├── build_voice_eval.py   # Builds paired clean/STT eval via edge-tts + faster-whisper
│   ├── export_gguf.py        # Standalone Unsloth GGUF exporter (Q4_K_M / Q8_0)
│   └── reparse_hammer_native.py  # Parser & Table 1/2 updater for Hammer2.1 native outputs
├── eval/evaluate.py          # Transformers / Ollama / Colab predictions evaluator
├── notebooks/
│   ├── train_qwen3_router.ipynb    # Colab Free T4 training notebook (Unsloth QLoRA)
│   └── benchmark_baselines.ipynb   # Fair CUDA llama.cpp benchmark vs Qwen3, Hammer & Gemini
├── ollama/Modelfile.template # Pre-tuned Ollama config (temp=0, stop tokens)
└── tests/                    # Unit tests for contract, pipeline, metrics & notebook
```

---

## Reproduce

```bash
pip install -r requirements.txt
pytest -v tests/

# 1. Build datasets (zero train/eval schema overlap)
python scripts/build_dataset.py --target-train 30000 --target-eval 1200

# 2. Build paired clean / real Voice-STT eval set
python scripts/build_voice_eval.py

# 3. Train & benchmark on Google Colab Free T4 GPU
#    - notebooks/train_qwen3_router.ipynb
#    - notebooks/benchmark_baselines.ipynb
```

## Roadmap
- [ ] **SlotGate-0.6B** (ultra-lite variant for CPU / edge / WebGPU)
- [ ] Hard-negative training pass focused on reducing `missing_params` false executions (< 5%)
- [ ] Expanded Voice-STT augmentation (multi-accent Whisper noise + spoken order IDs)
- [ ] Plug-and-play **AI Cost Optimization Gateway** pairing fast binary routing with SlotGate

## License
Released under the **Apache-2.0 License**. Base model: [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0).
