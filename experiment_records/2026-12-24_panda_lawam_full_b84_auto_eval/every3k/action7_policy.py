"""Franka Action7 inference interface for the pretrained 32-wide flow projection."""
import numpy as np

def predict(model, example, stats):
    raw = np.asarray(model.predict_action([example])["normalized_actions"])
    assert raw.shape == (1, 8, 32)
    active = raw[0, :, :7]
    assert np.isfinite(active).all()
    lo, hi = (np.asarray(stats[k], np.float32) for k in ("q01", "q99"))
    assert lo.shape == hi.shape == (7,)
    actions = lo + (np.clip(active, -1, 1)+1)*0.5*(hi-lo)
    actions[:,6] = active[:,6]
    return {"actions":actions}
