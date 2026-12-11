"""Shared framework of the synthetic trace datasets: see ../README.md.

Each dataset script plans its runs with exact label quotas, asks Claude for the content of each run in its own call,
checks the content, and builds an OpenTelemetry trace from it. The traces carry OpenInference attributes, which
``adapter.SyntheticTraceAdapter`` turns into Syllo-eval's canonical traces.
"""
