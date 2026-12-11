import numpy as np
import soundfile as sf

from speechlab.io import read_config
from speechlab.preprocessing import preprocess


def test_stereo_resampling_and_dc_removal(tmp_path):
    path = tmp_path / "stereo.wav"
    samples = np.full(8000, .04)
    samples[2400:4800] += .35 * np.sin(2*np.pi*180*np.arange(2400)/8000)
    sf.write(path, np.column_stack((samples, .5*samples)), 8000)
    audio = preprocess(path, read_config("configs/bt4.yaml"))
    assert audio.sample_rate == 16000
    assert audio.original.shape == (16000,)
    assert abs(audio.original.mean()) < 1e-12
    assert .2 < audio.start / audio.sample_rate < .33
    assert .58 < audio.stop / audio.sample_rate < .73
