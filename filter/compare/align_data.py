"""
align_data.py — Step 2: Cross-correlation time alignment

Reads filtered .npy from filter_data.py, computes cross-correlation offset,
trims both signals to common time range, saves aligned data.

Usage:
    conda activate eeg
    python align_data.py
"""
import os
from pathlib import Path

import numpy as np
from scipy.signal import correlate, resample

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = os.path.join(SCRIPT_DIR, 'aligned_data')

# ============================================================
# 1. Load filtered data
# ============================================================
print('Loading filtered data...')
nd8_filt = np.load(os.path.join(DATA_DIR, 'nd8_filt.npy'))
curry_filt = np.load(os.path.join(DATA_DIR, 'curry_filt.npy'))

# Read metadata
info = {}
with open(os.path.join(DATA_DIR, 'info.txt')) as f:
    for line in f:
        k, v = line.strip().split('=')
        info[k] = float(v) if '.' in v else int(v)

nd8_fs = info['nd8_fs']
curry_fs = info['curry_fs']
print(f'  ND8: {len(nd8_filt)} samples @ {nd8_fs} Hz = {len(nd8_filt)/nd8_fs:.1f}s')
print(f'  Curry8: {len(curry_filt)} samples @ {curry_fs} Hz = {len(curry_filt)/curry_fs:.1f}s')

# ============================================================
# 2. Cross-correlation (skip first 4s to avoid filter transients)
# ============================================================
print('\nComputing cross-correlation...')

# Resample Curry to ND8 rate for correlation
curry_resampled = resample(curry_filt, int(len(curry_filt) * nd8_fs / curry_fs))

SKIP_CORR = int(4.0 * nd8_fs)
n_corr = min(int(60 * nd8_fs),
             len(nd8_filt) - SKIP_CORR,
             len(curry_resampled) - SKIP_CORR)

c = correlate(nd8_filt[SKIP_CORR:SKIP_CORR + n_corr],
              curry_resampled[SKIP_CORR:SKIP_CORR + n_corr],
              mode='full')
lags_samples = np.arange(-n_corr + 1, n_corr)
best_lag = lags_samples[np.argmax(np.abs(c))]
offset_s = best_lag / nd8_fs

lead_msg = 'ND8 leads' if offset_s > 0 else 'Curry8 leads'
print(f'  Best lag: {best_lag} samples')
print(f'  Offset: {offset_s:.3f}s ({lead_msg})')
print(f'  Correlation peak: {np.max(np.abs(c)):.1f}')

# ============================================================
# 3. Trim to common time range
# ============================================================
nd8_dur = len(nd8_filt) / nd8_fs
curry_dur = len(curry_filt) / curry_fs

# ND8 reference timeline
# If offset_s > 0: ND8 leads → common_start_nd8 = offset_s, common_start_curry = 0
# If offset_s < 0: Curry leads → common_start_nd8 = 0, common_start_curry = -offset_s
common_start_nd8 = max(0, offset_s)
common_end_nd8 = min(nd8_dur, curry_dur + offset_s)
common_dur = common_end_nd8 - common_start_nd8

# Extract ND8
nd8_i0 = int(common_start_nd8 * nd8_fs)
nd8_i1 = int(common_end_nd8 * nd8_fs)
nd8_aligned = nd8_filt[nd8_i0:nd8_i1]

# Extract Curry (in Curry time)
curry_i0 = int(max(0, -offset_s) * curry_fs)
curry_i1 = int((common_end_nd8 - offset_s) * curry_fs)
curry_seg = curry_filt[curry_i0:curry_i1]

# Resample Curry to ND8 sample count (time-based interpolation)
t_nd8 = np.arange(len(nd8_aligned)) / nd8_fs
t_curry = np.arange(len(curry_seg)) / curry_fs
curry_aligned = np.interp(t_nd8, t_curry, curry_seg)

print(f'\n  Trimming:')
print(f'    ND8:    [{common_start_nd8:.1f}s, {common_end_nd8:.1f}s] → {len(nd8_aligned)} samples')
print(f'    Curry8: [{curry_i0/curry_fs:.1f}s, {curry_i1/curry_fs:.1f}s] (Curry time) → {len(curry_aligned)} samples')
print(f'  Common duration: {common_dur:.1f}s')

# ============================================================
# 4. Save
# ============================================================
np.save(os.path.join(DATA_DIR, 'nd8_aligned.npy'), nd8_aligned)
np.save(os.path.join(DATA_DIR, 'curry_aligned.npy'), curry_aligned)

with open(os.path.join(DATA_DIR, 'align_info.txt'), 'w') as f:
    f.write(f'offset_s={offset_s}\n')
    f.write(f'common_dur={common_dur}\n')
    f.write(f'nd8_fs={nd8_fs}\n')
    f.write(f'nd8_aligned_samples={len(nd8_aligned)}\n')
    f.write(f'curry_aligned_samples={len(curry_aligned)}\n')

# Save the correlation for reference
np.save(os.path.join(DATA_DIR, 'correlation.npy'), c)
np.save(os.path.join(DATA_DIR, 'correlation_lags.npy'), lags_samples / nd8_fs)

print(f'\nDone → {DATA_DIR}/')
print(f'  nd8_aligned.npy + curry_aligned.npy + align_info.txt')
