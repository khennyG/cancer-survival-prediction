"""Multi-modal cancer survival prediction.

Note for Intel macOS: torch and xgboost ship conflicting OpenMP runtimes and
segfault when both run in one process. ``scripts/fix_macos_openmp.py`` (run
by ``make setup``) relinks xgboost to torch's runtime; see that script's
docstring for the full story.
"""
