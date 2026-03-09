import numpy as np
from scipy.signal import butter, filtfilt
from config import SAMPLING_RATE

def bandpass_filter(signal, low=0.5, high=45):
    nyq = 0.5 * SAMPLING_RATE
    low /= nyq
    high /= nyq

    b, a = butter(4, [low, high], btype='band')
    return filtfilt(b, a, signal)