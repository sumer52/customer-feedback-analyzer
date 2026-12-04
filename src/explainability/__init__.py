"""Model explanations. Linear coefficients only; see docs/LIMITATIONS.md."""
from .linear import explain_frame_pipeline, explain_text_pipeline

__all__ = ["explain_text_pipeline", "explain_frame_pipeline"]
