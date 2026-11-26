"""
tests/conftest.py
Global pytest configuration: pre-initializes torch and faiss C-runtimes
to prevent OpenMP / DLL collision during test collection on Windows.
"""

import torch
import faiss
