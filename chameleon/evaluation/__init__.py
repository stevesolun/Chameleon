"""
Evaluation module for target model testing.

Handles batch submission, monitoring, and result collection for 
evaluating model performance on distorted questions.
"""

def __getattr__(name):
    """Keep Python-callable evaluation independent of optional API clients."""
    from importlib import import_module

    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module("chameleon.evaluation.batch_processor"), name)
    globals()[name] = value
    return value

__all__ = [
    "EvaluationConfig",
    "BatchProcessor",
    "run_evaluation",
]

