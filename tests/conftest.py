"""
conftest.py — pytest configuration and shared fixtures.
"""
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "integration: marks tests that require GPU + model downloads"
    )
