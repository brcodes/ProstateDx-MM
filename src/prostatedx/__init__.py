"""ProstateDx-MM: multimodal csPCa detection from bpMRI + clinical data.

Research use only. Not clinically validated.
"""

import os as _os

# MLflow (imported by MONAI and our tracking code) phones home for telemetry and prints an
# "agent hint" on import. No outbound calls from a PHI-handling package by default (rule 9).
_os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
_os.environ.setdefault("DO_NOT_TRACK", "true")
_os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

__version__ = "0.0.1"
