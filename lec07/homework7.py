import numpy as np

def major_chord(f, Fs):
    N = int(Fs * 0.5)
    t = np.arange(N) / Fs

    x = (np.cos(2 * np.pi * f * t) +
         np.cos(2 * np.pi * f * 2**(4/12) * t) +
         np.cos(2 * np.pi * f * 2**(7/12) * t))
    # raise RuntimeError("You need to write this part")
    return x
def dft_matrix(N):
    k = np.arange(N)
    n = np.arange(N)

    W = np.exp(-2j * np.pi * np.outer(k, n) / N)

    return W
    # raise RuntimeError("You need to write this part")

def spectral_analysis(x, Fs):
    N = len(x)

    W = dft_matrix(N)
    X = np.dot(W, x)

    magnitude = np.abs(X)

    magnitude[0] = 0

    indices = np.argsort(magnitude[:N//2])[-3:]

    frequencies = np.sort(indices * Fs / N)

    f1, f2, f3 = frequencies

    return f1, f2, f3
    # raise RuntimeError("You need to write this part")
