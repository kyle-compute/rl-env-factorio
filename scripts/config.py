"""Project-wide constants. Single source of truth for model identity."""

# Base model used for pi0 and the LoRA adapter family. Verified ungated and downloadable
# from HuggingFace as of 2026-05-01 (apache-2.0, ~5.1B safetensors params, bf16).
# See METHOD.md "Baseline" for rationale and a discussion of OA-listed alternatives.
MODEL_ID = "google/gemma-4-E2B-it"
