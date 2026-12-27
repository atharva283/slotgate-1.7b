"""Export fine-tuned Qwen3 LoRA adapter to merged HF weights and GGUF (Q4_K_M / Q8_0)."""

from __future__ import annotations

import argparse
from pathlib import Path


def export_gguf(
    model_dir: Path,
    output_dir: Path,
    quant_methods: list[str],
    max_seq_length: int = 2048,
    hf_repo_id: str | None = None,
    hf_token: str | None = None,
) -> None:
    """Load LoRA checkpoint with Unsloth and export quantized GGUF files."""
    from unsloth import FastLanguageModel

    output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(model_dir),
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )

    for quant in quant_methods:
        target = output_dir / quant
        print(f"[INFO] Exporting GGUF ({quant}) -> {target}")
        model.save_pretrained_gguf(
            str(target),
            tokenizer,
            quantization_method=quant,
        )
        if hf_repo_id and hf_token:
            print(f"[INFO] Pushing {quant} GGUF to Hugging Face: {hf_repo_id}")
            model.push_to_hub_gguf(
                hf_repo_id,
                tokenizer,
                quantization_method=quant,
                token=hf_token,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export qwen3-tool-router to GGUF.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Saved LoRA adapter directory")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gguf"))
    parser.add_argument("--quants", nargs="+", default=["q4_k_m", "q8_0"])
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--hf-repo-id", default=None)
    parser.add_argument("--hf-token", default=None)
    args = parser.parse_args()

    export_gguf(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        quant_methods=args.quants,
        max_seq_length=args.max_seq_length,
        hf_repo_id=args.hf_repo_id,
        hf_token=args.hf_token,
    )


if __name__ == "__main__":
    main()
