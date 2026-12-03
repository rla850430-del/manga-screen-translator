"""Interchangeable detection, OCR and background-restoration components.

See app.ocr.interfaces for the adapter contracts and app.ocr.factory for
the default routing policy. The modules are kept independent so adding
an OCR adapter does not require editing the worker, renderer or GUI.
"""
