from pathlib import Path
import numpy as np
import kalman_neural_tiny
from tracking import batch, linear, rmse


def size(module, limit):
    data = Path(module.__file__).read_bytes()
    assert all(b == 10 or 32 <= b <= 126 for b in data)
    assert len(data) < limit
    print(module.__name__, len(data), 'bytes')


def tracking():
    truth,z = batch(range(1000,1500))
    pred = kalman_neural_tiny.track(z)
    assert np.isfinite(pred).all()
    np.testing.assert_allclose(pred[:,0], kalman_neural_tiny.track(z[:,0]))
    # Frozen validation winners from train_tracking.py.
    cv = linear(z, .31622776601683794)
    spring = linear(z, .03162277660168379, .014)
    observed = np.isfinite(z[...,0])
    raw = rmse(truth[observed],z[observed])
    visible = rmse(truth[observed],pred[observed])
    full = rmse(truth,pred)
    print('500 trajectories, seeds 1000..1499, missing fraction', (~observed).mean())
    print('observed frames: raw RMSE',raw,'neural',visible,'reduction %',100*(1-visible/raw))
    print('all frames: neural',full,'linear velocity',rmse(truth,cv),'linear spring',rmse(truth,spring))
    assert max(full,visible) < raw/2
    assert full < min(rmse(truth,cv),rmse(truth,spring))


if __name__ == '__main__':
    size(kalman_neural_tiny,800)
    tracking()
