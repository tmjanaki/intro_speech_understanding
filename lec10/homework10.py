import numpy as np
import torch, torch.nn


def get_features(waveform, Fs):
    x = waveform.astype(float)

    emphasized = np.append(x[0], x[1:] - 0.97 * x[:-1])
    frames = waveform_to_frames(emphasized, int(0.004 * Fs), int(0.002 * Fs))
    spectrogram = mstft_to_spectrogram(frames_to_mstft(frames))
    features = spectrogram[:, :int(0.004 * Fs) // 2]

    vad_frames = waveform_to_frames(x, int(0.025 * Fs), int(0.01 * Fs))
    energy = np.sum(np.square(vad_frames), axis=1)
    active = energy > 0.1 * np.amax(energy)
    onsets = np.diff(np.concatenate(([0], active.astype(int)))) == 1
    labels = np.where(active, np.cumsum(onsets), 0)
    labels = np.repeat(labels, 5)

    num_frames = min(len(features), len(labels))
    return features[:num_frames], labels[:num_frames]


def train_neuralnet(features, labels, iterations):
    X = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    nfeats = X.shape[1]
    nlabels = int(y.max()) + 1

    model = torch.nn.Sequential(
        torch.nn.LayerNorm(nfeats),
        torch.nn.Linear(nfeats, nlabels),
    )
    loss_function = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    lossvalues = np.zeros(iterations)

    for i in range(iterations):
        optimizer.zero_grad()
        loss = loss_function(model(X), y)
        loss.backward()
        optimizer.step()
        lossvalues[i] = loss.item()

    return model, lossvalues


def test_neuralnet(model, features):
    X = torch.tensor(features, dtype=torch.float32)
    with torch.no_grad():
        probabilities = torch.softmax(model(X), dim=1)
    return probabilities.numpy()
