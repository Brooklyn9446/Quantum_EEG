import numpy as np
from scipy.signal import welch

def extract_classical_features(trial_data, fs=250):
    """
    Extracts classical EEG baseline features from a given trial.
    
    Args:
        trial_data (np.ndarray): The raw/preprocessed EEG trial data (channels x time).
        fs (int): Sampling frequency in Hz (typically 250Hz for motor imagery EEG).
        
    Returns:
        np.ndarray: A completely flattened 1D array of classical EEG features for this trial.
    """
    num_channels, __ = trial_data.shape
    trial_features = []
    
    for ch in range(num_channels):
        channel_data = trial_data[ch]
        
        # 1. Mean signal amplitude
        mean_amp = np.mean(channel_data)
        
        # 2. Signal variance
        variance = np.var(channel_data)
        
        # 3. Band Power representations (theta, alpha, beta) via Welch's method
        freqs, psd = welch(channel_data, fs=fs, nperseg=fs)
        
        # Define standard frequency bands
        theta_band = (freqs >= 4) & (freqs < 8)
        alpha_band = (freqs >= 8) & (freqs < 13)
        beta_band = (freqs >= 13) & (freqs < 30)
        
        theta_power = np.sum(psd[theta_band])
        alpha_power = np.sum(psd[alpha_band])
        beta_power = np.sum(psd[beta_band])
        
        # 4. FFT total spectral energy
        spectral_energy = np.sum(np.abs(np.fft.fft(channel_data)) ** 2) / len(channel_data)
        
        # Aggregate features for the current channel
        ch_features = [mean_amp, variance, theta_power, alpha_power, beta_power, spectral_energy]
        trial_features.extend(ch_features)
        
    return np.array(trial_features)
