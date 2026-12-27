# Launch Posts — SlotGate-1.7B (Research Preview)

> **Before posting:** Replace `<GITHUB_URL>` and `<HF_URL>` placeholders with your live links.

---

## 1. X (Twitter)

I fine-tuned **Qwen3-1.7B** on a free Colab T4 into **SlotGate-1.7B** (Apache-2.0) — a fast, local, non-thinking JSON Tool-Router for AI & Voice Agents.

Instead of blindly calling a tool or chatting back, it outputs 1 of 4 strict JSON actions:
• `tool_calls`
• `missing_params`
• `no_tool`
• `escalate`

Honest benchmark (`llama.cpp`, Q4_K_M, T4 GPU, `temp=0`):
• Macro-F1: **87.45%** (vs `gemini-3.5-flash-lite` **78.33%**, Hammer2.1 Native **23.54%**, Base Qwen3 **29.97%**)
• Unseen-Schema EM: **80.0%** (vs Gemini **70.0%**)
• Clean → Real Voice-STT EM: **75.0% → 61.25%** (vs Gemini **70.0% → 51.25%**)
• Wrong Executions: **17.7% (20/113)** (Gemini: **6.19%**, Hammer Native: **53.98%**)
• Latency p50/p95: **252.5 / 969.3 ms** (Gemini: not measured, cached)
• Cost: **$0** on existing hardware (~$25/1M on a $0.35/hr T4 vs Gemini **$71.40/1M**)

Always validate schemas before executing tools.

GitHub: <GITHUB_URL>
Hugging Face: <HF_URL>

#LocalLLM #AIAgents #VoiceAI #OpenSource

---

## 2. r/LocalLLaMA

**Title:** [Release] SlotGate-1.7B (Research Preview) — Apache-2.0 Qwen3-1.7B fine-tuned on a free T4 for strict 4-action JSON tool routing + Voice-STT eval

Hi r/LocalLLaMA,

I wanted a tiny, zero-chitchat local router that sits in front of frontier LLMs and Voice Agents—so I fine-tuned `Qwen/Qwen3-1.7B` (non-thinking ChatML, 4-bit QLoRA, completion-only loss) on a single free Colab T4 (~3h 13m) and exported `Q4_K_M` / `Q8_0` GGUFs.

**Output contract (4 strict actions):**
- `{"type":"tool_calls","calls":[{"name":"...","arguments":{...}}]}`
- `{"type":"missing_params","tool":"...","missing":["..."]}`
- `{"type":"no_tool","reason":"..."}`
- `{"type":"escalate","reason":"..."}`

**Training data:** 26,482 train / 1,200 strictly unseen-schema eval samples (`glaive-function-calling-v2`, `ToolACE`, `hermes-function-calling-v1`, plus curated E-commerce, Fintech, CRM, DevOps, `missing_params`, `no_tool`, `escalate`, and Voice-STT noise).

**Benchmark highlights (`llama.cpp`, Q4_K_M, T4 GPU, `temp=0`):**
- **SlotGate-1.7B (Apache-2.0):** Macro-F1 **87.45%**, Unseen-Schema EM **80.00%**, Clean → Voice-STT **75.00% → 61.25%**, Wrong Executions **17.70% (20/113)**, p50/p95 **252.5 / 969.3 ms**, Cost **$0** local (~$25/1M on $0.35/hr T4).
- **Base `Qwen/Qwen3-1.7B` (Apache-2.0):** Macro-F1 **29.97%**, EM **28.12%**, Clean → STT **22.50% → 15.00%**, Wrong Executions **60.18%**, p50/p95 **452.4 / 1158.8 ms**.
- **Hammer2.1-1.5b Forced 4-Action (`CC-BY-NC-4.0`):** Macro-F1 **30.17%**, EM **28.12%**, Clean → STT **25.00% → 16.25%**, Wrong Executions **41.59%**, p50/p95 **410.4 / 1103.9 ms**.
- **Hammer2.1-1.5b Native `tools=` (`CC-BY-NC-4.0`):** Macro-F1 **23.54%**, EM **31.87%**, Clean → STT **27.50% → 16.25%**, Wrong Executions **53.98%**, p50/p95 **482.2 / 1589.9 ms**.
- **`gemini-3.5-flash-lite` (Proprietary):** Macro-F1 **78.33%**, EM **70.00%**, Clean → STT **70.00% → 51.25%**, Wrong Executions **6.19%**, Latency **not measured (cached)**, Cost **$71.40/1M**.
- **Note:** PyTorch eval on 200 unseen samples hit **99.5% valid JSON** and **93.5% action accuracy**.

**Honest limitations:**
1. Still commits **17.7% (20/113) wrong executions** (`14` missed `missing_params`, `6` missed `no_tool`).
2. Real Voice-STT (`edge-tts` + `faster-whisper`) drops exact match from **75.0% → 61.25%**.
3. Always put deterministic schema/argument validation in front of actual tool execution.

**Links:**
- GitHub (training notebook, benchmark notebook, dataset scripts): `<GITHUB_URL>`
- Hugging Face (`Q4_K_M`, `Q8_0`, LoRA): `<HF_URL>`

Feedback and hard failure cases welcome!

---

## 3. r/AI_Agents

**Title:** I built SlotGate-1.7B (Apache-2.0) — a small local tool-router that flags `missing_params` & `escalate` instead of blindly guessing

When building tool-calling and voice agents, calling a frontier model for every simple API action is slow and expensive—but small local models often hallucinate missing parameters or execute the wrong tool.

I trained **SlotGate-1.7B (Research Preview)** on top of `Qwen/Qwen3-1.7B` (non-thinking mode) on a free Colab T4 to return **strictly one of 4 JSON actions**:
1. `tool_calls` — execute when all required params are present
2. `missing_params` — ask the user for the exact missing slot(s)
3. `no_tool` — no matching API available
4. `escalate` — hand off ambiguous / high-risk queries to a frontier LLM

**Real-world results & trade-offs (`llama.cpp`, Q4_K_M):**
- **Wrong Executions:** **17.7% (20/113)** — 14 missed `missing_params` and 6 missed `no_tool` (vs **53.98%** on `Hammer2.1-1.5b` Native `tools=`, `CC-BY-NC-4.0`).
- **Paired Clean vs. Real Voice-STT (`edge-tts` + `faster-whisper`):** **75.0% → 61.25%** exact match.
- **Cost:** **$0** on existing hardware (~$25/1M calls on a $0.35/hr T4 GPU).
- **Important:** Do **not** skip deterministic schema/argument validation in production—treat small routers as fast structured extractors behind strict code guardrails.

Links:
- GitHub: `<GITHUB_URL>`
- Hugging Face (`Q4_K_M` / `Q8_0` GGUF): `<HF_URL>`

Would love to hear how you're handling local vs. frontier routing and `missing_params` prompts in your agents!
