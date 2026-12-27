"""Build an authentic Voice-STT evaluation set via edge-tts + faster-whisper."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from router.contract import ACTION_TYPES, build_messages

VOICES = (
    "en-US-JennyNeural",
    "en-US-GuyNeural",
    "en-GB-SoniaNeural",
    "en-GB-RyanNeural",
    "en-IN-NeerjaNeural",
    "en-IN-PrabhatNeural",
)


def sample_balanced_rows(
    eval_file: Path,
    per_action: int = 20,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample balanced rows across all 4 router action types from eval.jsonl."""
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in eval_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        act = row["expected"]["type"]
        if act in ACTION_TYPES:
            buckets[act].append(row)

    selected: list[dict[str, Any]] = []
    for act in ACTION_TYPES:
        pool = buckets[act]
        if len(pool) < per_action:
            raise ValueError(f"Requested {per_action} samples for {act!r}, but only {len(pool)} available.")
        selected.extend(rng.sample(pool, per_action))

    rng.shuffle(selected)
    return selected


async def _synthesize_all(
    rows: list[dict[str, Any]],
    audio_dir: Path,
    concurrency: int = 2,
) -> list[tuple[dict[str, Any], Path, str]]:
    import edge_tts

    sem = asyncio.Semaphore(concurrency)

    async def _synth_one(idx: int, row: dict[str, Any]) -> tuple[dict[str, Any], Path, str]:
        voice = VOICES[idx % len(VOICES)]
        out_path = audio_dir / f"sample_{idx:03d}.mp3"
        async with sem:
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    use_voice = voice if attempt < 2 else "en-US-JennyNeural"
                    comm = edge_tts.Communicate(row["user_query"], use_voice)
                    await comm.save(str(out_path))
                    await asyncio.sleep(0.15)
                    return row, out_path, use_voice
                except Exception as exc:
                    last_err = exc
                    await asyncio.sleep(0.8 * (attempt + 1))
            raise RuntimeError(f"Failed TTS for sample {idx}: {last_err}")

    tasks = [_synth_one(idx, row) for idx, row in enumerate(rows)]
    return await asyncio.gather(*tasks)


def build_voice_eval(
    eval_file: Path,
    output_file: Path,
    per_action: int = 20,
    whisper_model_size: str = "tiny.en",
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize queries to MP3 with edge-tts, transcribe with faster-whisper, and save JSONL."""
    from faster_whisper import WhisperModel

    rows = sample_balanced_rows(eval_file, per_action=per_action, seed=seed)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    whisper = WhisperModel(whisper_model_size, device="cpu", compute_type="int8")

    with tempfile.TemporaryDirectory(prefix="voice_eval_") as tmp_dir:
        audio_dir = Path(tmp_dir)
        synthesized = asyncio.run(_synthesize_all(rows, audio_dir))

        counts: dict[str, int] = defaultdict(int)
        with output_file.open("w", encoding="utf-8") as f:
            for row, mp3_path, voice in synthesized:
                segments, _ = whisper.transcribe(str(mp3_path), beam_size=1, vad_filter=True)
                stt_text = " ".join(seg.text.strip() for seg in segments).strip()
                if not stt_text:
                    stt_text = row["user_query"]

                record = {
                    "messages": build_messages(stt_text, row["tools"], row["expected"]),
                    "tools": row["tools"],
                    "expected": row["expected"],
                    "user_query": stt_text,
                    "clean_text": row["user_query"],
                    "original_query": row["user_query"],
                    "voice": voice,
                    "domain": row.get("domain", "general"),
                    "source": row.get("source", "eval"),
                    "schema_sig": row.get("schema_sig", ""),
                }
                f.write(json.dumps(record, ensure_ascii=True) + "\n")
                counts[row["expected"]["type"]] += 1

    return {
        "total": sum(counts.values()),
        "actions": dict(counts),
        "whisper_model": whisper_model_size,
        "output_file": str(output_file),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build authentic Voice-STT eval set.")
    parser.add_argument("--eval-file", type=Path, default=PROJECT_ROOT / "data" / "processed" / "eval.jsonl")
    parser.add_argument("--output-file", type=Path, default=PROJECT_ROOT / "data" / "processed" / "real_voice_eval.jsonl")
    parser.add_argument("--per-action", type=int, default=20)
    parser.add_argument("--whisper-model", default="tiny.en")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_voice_eval(
        eval_file=args.eval_file,
        output_file=args.output_file,
        per_action=args.per_action,
        whisper_model_size=args.whisper_model,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
