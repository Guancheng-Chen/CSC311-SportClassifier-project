"""
bundle.py -- the format of the model parameter file

One .npz holds two things:
    1. the feature parameters (vocabularies, IDF weights, medians, clipping bounds, means,
       standard deviations, column order), stored as a JSON string;
    2. the model weights, stored as NumPy arrays.

They are saved together so that the feature parameters and the weights can never come from
different training runs. src/final_model.py writes this format; pred.py reads it (_bundle_from_npz).
"""

import json
import os

import numpy as np

from . import features


def save_bundle(path, model_kind, feature_params, arrays, extra=None):
    """
    model_kind : the kind of model, which pred.py dispatches on ("stacked_ensemble", "logreg")
    arrays     : dict[str, np.ndarray], the model weights
    extra      : dict of settings stored with them (saved as JSON)
    """
    payload = {
        "model_kind": np.array(model_kind),
        "feature_params_json": np.array(features.params_to_json(feature_params)),
        "classes_json": np.array(json.dumps(features.CLASSES, ensure_ascii=False)),
        "extra_json": np.array(json.dumps(extra or {}, ensure_ascii=False)),
    }
    for k, v in arrays.items():
        payload[k] = np.asarray(v)
    np.savez_compressed(path, **payload)

    mb = os.path.getsize(path) / 1e6
    print(f"[bundle] saved {os.path.basename(path)} ({mb:.2f} MB)")
    if mb > 9.0:
        print("[bundle] warning: close to the 10 MB limit for all submitted files")
