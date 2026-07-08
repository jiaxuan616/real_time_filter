"""
filter.py — IIR filter: 2nd-order notch (50Hz, Q=30) + 4th-order Butterworth bandpass (0.3~35Hz)

Reads annotated FIF from segmentation step, applies IIR filters (causal lfilter),
splits filtered EDFs into data_filtered/ inside the session folder.

Usage:
    python filter.py                                # auto-detect session
    python filter.py recording1                      # specific session
"""
import sys; sys.stdout.reconfigure(encoding='utf-8')
import os, shutil
from pathlib import Path
import mne, numpy as np
from scipy.signal import iirnotch, butter, lfilter

# ============================================================
# Paths — resolve session folder
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent  # 伪迹/ND8/

if len(sys.argv) > 1:
    SESSION = sys.argv[1]
else:
    # Auto-detect: find first session folder with an annotated.fif
    sessions = sorted([
        d for d in os.listdir(SCRIPT_DIR)
        if os.path.isdir(os.path.join(SCRIPT_DIR, d))
        and os.path.exists(os.path.join(SCRIPT_DIR, d, 'annotated.fif'))
    ])
    if not sessions:
        raise FileNotFoundError(
            f'No session with annotated.fif found under {SCRIPT_DIR}. '
            f'Run segmentation.py first.')
    SESSION = sessions[0]
    print(f'Auto-detected session: {SESSION}')

TARGET_DIR = os.path.join(SCRIPT_DIR, SESSION)
if not os.path.isdir(TARGET_DIR):
    raise FileNotFoundError(f'Session folder not found: {TARGET_DIR}')

FIF_PATH   = os.path.join(TARGET_DIR, 'annotated.fif')
FIF_PP     = os.path.join(TARGET_DIR, 'preprocessed.fif')
DATA_FILT  = os.path.join(TARGET_DIR, 'data_filtered')

SFREQ = 250.0

print(f'filter (IIR): {SESSION}')

# ============================================================
# 1. Load
# ============================================================
raw = mne.io.read_raw_fif(FIF_PATH, preload=True, verbose='ERROR')
N = len(raw.annotations)
ch_names = raw.ch_names
data = raw.get_data() * 1e6  # V → uV for scipy

picks = list(range(len(ch_names)))
print(f'  channels: {ch_names}  |  EEG picks: {picks}  |  annotations: {N}')

# ============================================================
# 2. IIR filters
# ============================================================
# 50Hz notch — 2nd-order IIR, Q=30
b_n, a_n = iirnotch(50, Q=30, fs=SFREQ)

# 0.3Hz highpass — 2nd-order Butterworth
b_hp, a_hp = butter(2, 0.3 / (SFREQ / 2), btype='high')

# 35Hz lowpass — 2nd-order Butterworth
b_lp, a_lp = butter(2, 35 / (SFREQ / 2), btype='low')

print(f'  notch:     iirnotch Q=30, order=2')
print(f'  bandpass:  butter highpass(0.3Hz) + lowpass(35Hz), order=4 total')

# Apply to each EEG channel (forward-only, causal)
for ch_idx in picks:
    x = data[ch_idx]
    x = lfilter(b_hp, a_hp, x)
    x = lfilter(b_lp, a_lp, x)
    x = lfilter(b_n,  a_n,  x)
    data[ch_idx] = x

# ============================================================
# 3. Save preprocessed FIF
# ============================================================
# Update raw data (uV → V)
for i, ch_idx in enumerate(picks):
    raw._data[ch_idx] = data[ch_idx] * 1e-6

raw.save(FIF_PP, overwrite=True, verbose='ERROR')
print(f'  saved → {os.path.basename(FIF_PP)}')

# ============================================================
# 4. Split filtered EDFs
# ============================================================
print(f'\nSplit filtered EDFs → data_filtered/')
shutil.rmtree(DATA_FILT, ignore_errors=True); os.makedirs(DATA_FILT)
for i, ann in enumerate(raw.annotations):
    label = str(ann['description'])
    tmin, tmax = max(ann['onset'], 0), min(ann['onset'] + ann['duration'], raw.times[-1])
    crop = raw.copy().crop(tmin=tmin, tmax=tmax)
    fname = os.path.join(DATA_FILT, f'{label}.edf')
    mne.export.export_raw(fname, crop, fmt='edf', overwrite=True, verbose='ERROR')
    print(f'  [{i+1:2d}/{N}] {label}.edf  ({tmax-tmin:.1f}s)')

print(f'\nfilter done! {N} filtered EDFs → data_filtered/')
