"""glasstrace — per-layer profiler for transformer inference."""

from glasstrace.edge import EdgeBudget, EdgeReport, evaluate_edge
from glasstrace.html_report import save_html as save_html_report
from glasstrace.profiler import ProfileResult, profile

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "profile",
    "ProfileResult",
    "save_html_report",
    "evaluate_edge",
    "EdgeBudget",
    "EdgeReport",
]
