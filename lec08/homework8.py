import numpy as np

def waveform_to_frames(waveform, frame_length, step):
    num_frames = max(0, 1 + (len(waveform) - frame_length) // step)
    starts = step * np.arange(num_frames)
    return waveform[starts[:, None] + np.arange(frame_length)]


def frames_to_mstft(frames):
    return np.abs(np.fft.fft(frames, axis=1))


def mstft_to_spectrogram(mstft):
    floor = 0.001 * np.amax(mstft)
    return 20 * np.log10(np.maximum(floor, mstft))
