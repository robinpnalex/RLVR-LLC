"""Causal Circuit Analysis Suite (Phase 3): EAP screening, exact patching, controls, change-points."""

from aaai_rlvr_llc.causal.changepoints import detect_causal_change_points
from aaai_rlvr_llc.causal.controls import (
    assert_disjoint_discovery_eval,
    evaluate_reliability_controls,
    validate_causal_results,
)
from aaai_rlvr_llc.causal.patching import (
    ModelHookAdapter,
    SimpleArithmeticTokenizer,
    ToyTransformerBackbone,
    bootstrap_ci,
    load_model_for_causal,
    run_exact_interventions,
)
from aaai_rlvr_llc.causal.runner import load_causal_config, run_causal_pipeline
from aaai_rlvr_llc.causal.screening import (
    compute_eap_batch_scores,
    run_eap_screening,
    select_top_k_candidates,
)

__all__ = [
    "ModelHookAdapter",
    "SimpleArithmeticTokenizer",
    "ToyTransformerBackbone",
    "assert_disjoint_discovery_eval",
    "bootstrap_ci",
    "compute_eap_batch_scores",
    "detect_causal_change_points",
    "evaluate_reliability_controls",
    "load_causal_config",
    "load_model_for_causal",
    "run_causal_pipeline",
    "run_eap_screening",
    "run_exact_interventions",
    "select_top_k_candidates",
    "validate_causal_results",
]
