"""Translate legacy project-root paths in JSON at task runtime, never on disk."""
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
import json
import os

ROOT = Path(__file__).resolve().parents[3]


def relocate(value, source_root, destination):
    if isinstance(value, dict):
        return {relocate(k, source_root, destination): relocate(v, source_root, destination) for k, v in value.items()}
    if isinstance(value, list):
        return [relocate(v, source_root, destination) for v in value]
    if isinstance(value, str) and PureWindowsPath(value).is_absolute():
        try:
            relative = PureWindowsPath(value).relative_to(PureWindowsPath(source_root))
        except ValueError:
            raise ValueError('Absolute path outside audited project root: '+value) from None
        if '..' in relative.parts:
            raise ValueError('Parent traversal in legacy path')
        return str(Path(destination).joinpath(*relative.parts))
    return value


def canonicalize(value, mounted_root, legacy_root):
    """Keep newly persisted JSON usable by both Windows CLI and Linux tasks."""
    if isinstance(value, dict):
        return {canonicalize(k, mounted_root, legacy_root): canonicalize(v, mounted_root, legacy_root) for k, v in value.items()}
    if isinstance(value, list):
        return [canonicalize(v, mounted_root, legacy_root) for v in value]
    if isinstance(value, str) and any(value.startswith(str(mounted_root) + separator) for separator in ['/', '\\']):
        relative = Path(value).relative_to(mounted_root)
        return str(PureWindowsPath(legacy_root).joinpath(*relative.parts))
    return value


@contextmanager
def runtime():
    """Task processes are isolated; restore module I/O hooks even on failure."""
    from credit_risk.replay import pipeline
    from credit_risk.monitoring import data_quality, drift, performance
    modules = [pipeline, data_quality, drift, performance]
    original = [(module, module.read_json, module.write_json) for module in modules]
    def read(path):
        return original[0][1](path)
    def write(path, value):
        original[0][2](path, value)
    try:
        for module, _, _ in original:
            module.read_json = read
            module.write_json = write
        yield
    finally:
        for module, reader, writer in original:
            module.read_json = reader
            module.write_json = writer
