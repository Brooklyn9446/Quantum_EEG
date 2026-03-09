from scipy.io import loadmat
import os
from config import DATA_PATH

def load_subject(subject_id):
    subject_folder = f"sub-{subject_id:02d}"
    file_name = f"sub-{subject_id:02d}_task-motor-imagery_eeg.mat"

    path = os.path.join(DATA_PATH, subject_folder, file_name)

    mat = loadmat(path)
    eeg = mat["eeg"]

    print("EEG type:", type(eeg))
    print("EEG shape:", eeg.shape)

    eeg_struct = mat["eeg"][0][0]

    rawdata = eeg_struct["rawdata"]
    labels = eeg_struct["label"].flatten()

    return rawdata, labels