import numpy as np

def VAD(waveform, Fs):
    frame_length = int(0.025 * Fs)
    step = int(0.01 * Fs)
    frames = waveform_to_frames(waveform, frame_length, step)
    energy = np.sum(np.square(frames.astype(float)), axis=1)
    active = energy > 0.1 * np.amax(energy)
    edges = np.diff(np.concatenate(([0], active.astype(int), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [waveform[s * step:e * step] for s, e in zip(starts, ends)]


def segments_to_models(segments, Fs):
    frame_length = int(0.004 * Fs)
    step = int(0.002 * Fs)
    models = []
    for segment in segments:
        x = segment.astype(float)
        emphasized = np.append(x[0], x[1:] - 0.97 * x[:-1])
        frames = waveform_to_frames(emphasized, frame_length, step)
        spectrogram = mstft_to_spectrogram(frames_to_mstft(frames))
        low = spectrogram[:, :frame_length // 2]
        models.append(np.mean(low, axis=0))
    return models


def recognize_speech(testspeech, Fs, models, labels):
    test_models = segments_to_models(VAD(testspeech, Fs), Fs)
    Y = np.array(models)
    X = np.array(test_models)
    Y = Y / np.linalg.norm(Y, axis=1, keepdims=True)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    sims = Y @ X.T
    test_outputs = [labels[i] for i in np.argmax(sims, axis=0)]
    return sims, test_outputs
