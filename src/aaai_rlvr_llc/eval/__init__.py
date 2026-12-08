"""Phase 5 alignment (H2), mechanistic (H1), and exploratory (H3) evaluation package."""

from aaai_rlvr_llc.eval.h1_mechanisms import classify_h1_mechanisms
from aaai_rlvr_llc.eval.h2_alignment import evaluate_h2_alignment
from aaai_rlvr_llc.eval.h3_signatures import evaluate_h3_exploratory
from aaai_rlvr_llc.eval.runner import run_phase5_evaluation

__all__ = [
    "classify_h1_mechanisms",
    "evaluate_h2_alignment",
    "evaluate_h3_exploratory",
    "run_phase5_evaluation",
]
