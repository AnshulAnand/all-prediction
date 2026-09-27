"""Reusable ALL image-screening experiment code."""
import os
from pathlib import Path

# A local Matplotlib cache avoids writes to a protected Windows home folder.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache" / "matplotlib"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parents[1] / ".cache" / "torch"))
