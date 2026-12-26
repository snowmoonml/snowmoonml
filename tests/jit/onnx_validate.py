#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate exported Snowmoon ONNX graphs with onnx.checker/ReferenceEvaluator."""

import json
import pathlib
import sys
import warnings

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator


DTYPES = {
    "float32": np.float32,
    "float64": np.float64,
    "float16": np.float16,
    "int32": np.int32,
    "int64": np.int64,
    "bool": np.bool_,
}
try:
    import ml_dtypes
    DTYPES["bfloat16"] = ml_dtypes.bfloat16
except Exception:
    pass


def load_entry(root, entry):
    dtype = DTYPES.get(entry["dtype"])
    if dtype is None:
        raise RuntimeError(f"unsupported dtype in manifest: {entry['dtype']}")
    shape = entry["shape"]
    if shape == {}:
        shape = []
    return np.fromfile(root / entry["file"], dtype=dtype).reshape(shape)


def close(actual, expected, dtype, label, index):
    if actual.shape != expected.shape:
        raise AssertionError(f"{label} output {index} shape {actual.shape} != {expected.shape}")
    if expected.dtype.kind in "iu" or expected.dtype.kind == "b":
        if not np.array_equal(actual, expected):
            raise AssertionError(f"{label} output {index} exact mismatch")
        return None
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    if np.any(np.isnan(e)) or np.any(np.isnan(a)):
        if not np.array_equal(np.isnan(a), np.isnan(e)):
            raise AssertionError(f"{label} output {index} NaN mismatch")
        mask = ~np.isnan(e)
        if not np.any(mask):
            return None
        a, e = a[mask], e[mask]
    atol = 2e-5 if expected.dtype in (np.dtype("float32"), getattr(np, "float16", np.float32)) else 1e-9
    if expected.dtype == np.dtype("float64"):
        atol = 1e-9
    if not np.allclose(a, e, rtol=atol, atol=atol, equal_nan=True):
        error = np.max(np.abs(a - e)) if a.size else 0
        raise AssertionError(f"{label} output {index} numerical mismatch max_abs={error:.9g}")
    if a.size:
        return float(np.max(np.abs(a - e)))
    return 0.0


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if len(sys.argv) < 2:
        raise SystemExit("usage: onnx_validate.py DIRECTORY")
    root = pathlib.Path(sys.argv[1])
    manifest = json.loads((root / "manifest.json").read_text())
    failures = []
    checked = 0
    worst = {}
    for entry in manifest:
        label = entry["label"]
        try:
            model = onnx.load(root / entry["model"])
            onnx.checker.check_model(model, full_check=True)
            inputs = [load_entry(root, item) for item in entry["inputs"]]
            expected = [load_entry(root, item) for item in entry["outputs"]]
            input_names = [value.name for value in model.graph.input]
            if len(input_names) != len(inputs):
                raise AssertionError(f"{label} input count mismatch")
            feeds = dict(zip(input_names, inputs))
            outputs = ReferenceEvaluator(model).run(None, feeds)
            if len(outputs) != len(expected):
                raise AssertionError(f"{label} output count {len(outputs)} != {len(expected)}")
            max_error = 0.0
            for index, (actual, wanted) in enumerate(zip(outputs, expected), 1):
                error = close(np.asarray(actual), wanted, wanted.dtype, label, index)
                if error is not None:
                    max_error = max(max_error, error)
            if expected and all(item.dtype.kind == "f" for item in expected):
                worst[label] = max_error
            checked += 1
        except Exception as error:
            failures.append((label, str(error)))
    print(f"ONNX external validation: {checked}/{len(manifest)} graphs passed checker and ReferenceEvaluator")
    if worst:
        print(f"max_float_abs_error={max(worst.values()):.9g}")
    if failures:
        for label, message in failures:
            print(f"FAIL {label}: {message}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
