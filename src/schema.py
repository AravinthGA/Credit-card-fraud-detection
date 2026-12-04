"""Shared model input schema."""

FEATURE_NAMES = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount")
SCALED_FEATURES = FEATURE_NAMES
DEFAULT_THRESHOLD = 0.9209
