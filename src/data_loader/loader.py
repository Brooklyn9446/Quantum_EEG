from scipy.io import loadmat
import os
from config import DATA_PATH


def load_subject(subject_id):

    subject_folder = f"sub-{subject_id:02d}"
    file_name = f"sub-{subject_id:02d}_task-motor-imagery_eeg.mat"

    path = os.path.join(DATA_PATH, subject_folder, file_name)

    if not os.path.exists(path):
        raise FileNotFoundError(f"EEG file not found: {path}")

    mat = loadmat(path)

    eeg_struct = mat["eeg"][0, 0]

    rawdata = eeg_struct["rawdata"]
    labels = eeg_struct["label"].flatten().astype(int)

    print("Loaded subject:", subject_id)
    print("Raw EEG shape:", rawdata.shape)
    print("Labels shape:", labels.shape)

    return rawdata, labels