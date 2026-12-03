"""Compact and classic KWS baselines for ProtoDhoni benchmarks."""

from .models import AudioResNet18, BCResNet, DSCNN, MatchboxNet, build_baseline

__all__ = ["DSCNN", "MatchboxNet", "BCResNet", "AudioResNet18", "build_baseline"]
