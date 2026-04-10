"""Tail-window metrics and console summaries.

Implementation lives in :mod:`viz.analysis_utils`; this module exposes a stable
import path for :func:`compute_metrics` and :func:`print_summary`.
"""

from viz.analysis_utils import compute_metrics, print_summary

__all__ = ["compute_metrics", "print_summary"]
