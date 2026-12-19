"""
Chameleon - LLM Robustness Testing Framework

A framework for evaluating model performance under various 
lexical distortion conditions.

Main modules:
- chameleon.distortion: Generate distorted questions
- chameleon.evaluation: Evaluate target models
- chameleon.analysis: Analyze results
- chameleon.workflow: Complete end-to-end workflow
- chameleon.cli: Command-line interface
"""

__version__ = "2.2.0"

def __getattr__(name):
    """Load workflow dependencies only when their public API is used."""
    from importlib import import_module

    modules = {
        "BenchmarkKernel": "chameleon.kernel",
        "ChameleonWorkflow": "chameleon.workflow",
        "WorkflowConfig": "chameleon.workflow",
        "run_workflow": "chameleon.workflow",
        "run_distortions": "chameleon.distortion",
        "DistortionRunner": "chameleon.distortion",
        "evaluate_dataframe": "chameleon.evaluation.direct",
        "summarize_results": "chameleon.benchmark",
        "write_benchmark_report": "chameleon.benchmark",
        "verify_run": "chameleon.verification",
        "compare_runs": "chameleon.comparison",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(modules[name]), name)
    globals()[name] = value
    return value

__all__ = [
    "__version__",
    "BenchmarkKernel",
    "ChameleonWorkflow",
    "WorkflowConfig",
    "run_workflow",
    "run_distortions",
    "DistortionRunner",
    "evaluate_dataframe",
    "summarize_results",
    "write_benchmark_report",
    "verify_run",
    "compare_runs",
]
