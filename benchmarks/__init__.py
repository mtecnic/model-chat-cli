"""Accuracy benchmarks (GSM8K, MMLU-Pro, ARC-Challenge, HumanEval, Vision-3).

Datasets download from Hugging Face on first use and are cached under
~/.model_chat_bench/data/; Vision-3 ships its images in vision_data/.
See runner.run_bench() for the entry point.
"""
from benchmarks.base import Benchmark, BenchItem, ItemResult, BenchSummary
from benchmarks.gsm8k import GSM8K
from benchmarks.mmlu_pro import MMLUPro
from benchmarks.arc import ARCChallenge
from benchmarks.humaneval import HumanEval
from benchmarks.vision import Vision3

# Display order in the /bench menu
ALL_BENCHMARKS = [GSM8K, MMLUPro, ARCChallenge, HumanEval, Vision3]
# "All" in the menu: text-only models would fail every vision question
TEXT_BENCHMARKS = [cls for cls in ALL_BENCHMARKS if not cls.needs_vision]

__all__ = ["Benchmark", "BenchItem", "ItemResult", "BenchSummary",
           "GSM8K", "MMLUPro", "ARCChallenge", "HumanEval", "Vision3",
           "ALL_BENCHMARKS", "TEXT_BENCHMARKS"]
