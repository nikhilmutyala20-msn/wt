"""TPU runtime helpers for Colab.

This package intentionally does not pretend that EasyOCR/PyTorch can execute on a
Colab TPU. It provides a TensorFlow TPU runtime and a safe interface for future
TensorFlow/Keras inference stages while keeping video I/O and the current OCR path
CPU-based.
"""
