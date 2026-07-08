"""
filter_data.py — Step 1: Load raw data and apply IIR bandpass filter

Filter (ND8 pipeline, zero-phase):
    HP 0.3 Hz (2nd-order Butterworth) → LP 35 Hz (3rd-order Butterworth)
    → Notch 50 Hz (Q=30)

Reads ND8 BDF and Curry8 CDT, applies the same filter to both,
saves filtered data as .npy for the next step.

Usage:
    conda activate eeg
    python filter_data.py
"""
import os
from pathlib import Path

import edfio
import numpy as np
from mne.io import read_raw_curry
from scipy.signal import iirnotch, butter, lfilter
import warnings
warnings.filterwarnings('ignore')

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = os.path.join(SCRIPT_DIR, 'aligned_data')
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 1. Load raw data
# ============================================================
print('Loading ND8 BDF...')
bdf = edfio.read_bdf(os.path.join(SCRIPT_DIR, 'ND8(single)', 'data.edf'))
nd8_sigs = [s for s in bdf.signals if s.sampling_frequency == 250 and s.label == 'CH7']
nd8_raw = nd8_sigs[0].data.astype(float)
nd8_fs = 250.0
print(f'  ND8 CH7: {len(nd8_raw)} samples @ {nd8_fs} Hz = {len(nd8_raw)/nd8_fs:.1f}s')

print('Loading Curry8 CDT...')
curry_mne = read_raw_curry(
    os.path.join(SCRIPT_DIR, 'NeuroScan Curry8(single)', 'Acquisition 01.cdt'),
    preload=True, verbose='ERROR')
curry_fs = curry_mne.info['sfreq']
curry_raw = curry_mne.get_data()[curry_mne.ch_names.index('F4')] * 1e6
curry_raw = -curry_raw  # invert polarity
print(f'  Curry8 F4: {len(curry_raw)} samples @ {curry_fs} Hz = {len(curry_raw)/curry_fs:.1f}s')

# ============================================================
# 2. Apply filter (ND8 pipeline: HP 0.3 → LP 35(3rd) → Notch 50, zero-phase)
# ============================================================
print('\nFiltering (HP 0.3 Hz, LP 35 Hz 3rd, Notch 50 Hz Q=30, zero-phase)...')

LP_ORDER = 3

def apply_filter(x, fs):
    b_hp, a_hp = butter(2, 0.3 / (fs / 2), btype='high')
    b_lp, a_lp = butter(LP_ORDER, 35 / (fs / 2), btype='low')
    b_n, a_n = iirnotch(50, Q=30, fs=fs)
    # Forward pass
    x = lfilter(b_hp, a_hp, x)
    x = lfilter(b_lp, a_lp, x)
    x = lfilter(b_n, a_n, x)
    # Backward pass (zero-phase)
    x = lfilter(b_hp, a_hp, x[::-1])[::-1]
    x = lfilter(b_lp, a_lp, x[::-1])[::-1]
    x = lfilter(b_n, a_n, x[::-1])[::-1]
    return x

nd8_filt = apply_filter(nd8_raw.copy(), nd8_fs)
curry_filt = apply_filter(curry_raw.copy(), curry_fs)

# AC-couple
nd8_filt -= nd8_filt.mean()
curry_filt -= curry_filt.mean()

# ============================================================
# 3. Save
# ============================================================
np.save(os.path.join(OUT_DIR, 'nd8_filt.npy'), nd8_filt)
np.save(os.path.join(OUT_DIR, 'curry_filt.npy'), curry_filt)

# Save metadata
with open(os.path.join(OUT_DIR, 'info.txt'), 'w') as f:
    f.write(f'nd8_fs={nd8_fs}\n')
    f.write(f'nd8_samples={len(nd8_filt)}\n')
    f.write(f'nd8_dur={len(nd8_filt)/nd8_fs:.3f}\n')
    f.write(f'curry_fs={curry_fs}\n')
    f.write(f'curry_samples={len(curry_filt)}\n')
    f.write(f'curry_dur={len(curry_filt)/curry_fs:.3f}\n')

print(f'\nDone → {OUT_DIR}/')
print(f'  nd8_filt.npy: {len(nd8_filt)} samples')
print(f'  curry_filt.npy: {len(curry_filt)} samples')
print(f'  info.txt')
