"""
filter.py — IIR filter: 2nd-order notch (50Hz, Q=30) + 4th-order Butterworth bandpass (0.3~35Hz)
(Aligned with 伪迹 pipeline — causal lfilter, same filter design)

Reads segmented EDFs from data/, applies IIR filters per segment (much faster than
filtering the entire recording), saves to data_filtered/.  Skips already-filtered files.

Usage:
    conda activate eeg
    python filter.py                                # process all unfiltered segments
    python filter.py --subject sub-1 --run run-01   # specific subject/run only
"""
import os
import sys
import glob
from pathlib import Path

import numpy as np
import mne
from scipy.signal import iirnotch, butter, lfilter

# ---------------------------------------------------------------------------
# Paths (relative to this script)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_RAW  = os.path.join(SCRIPT_DIR, 'data')
DATA_FILT = os.path.join(SCRIPT_DIR, 'data_filtered')

os.makedirs(DATA_FILT, exist_ok=True)


def main():
    subject = None
    run = None
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == '--subject' and i + 1 < len(args):
            subject = args[i + 1]; i += 2
        elif args[i] == '--run' and i + 1 < len(args):
            run = args[i + 1]; i += 2
        else:
            i += 1

    # Build file pattern
    if subject and run:
        prefix = f'{subject}_{run}_'
    elif subject:
        prefix = f'{subject}_'
    else:
        prefix = ''

    pattern = os.path.join(DATA_RAW, f'{prefix}*.edf')
    edf_files = sorted(glob.glob(pattern))

    if not edf_files:
        print(f'No EDF files found matching: {pattern}')
        return

    # Collect EDFs that need filtering
    to_filter = []
    for f in edf_files:
        out_f = os.path.join(DATA_FILT, os.path.basename(f))
        if not os.path.exists(out_f):
            to_filter.append((f, out_f))

    if not to_filter:
        print(f'All {len(edf_files)} segments already filtered.')
        return

    N = len(to_filter)
    print(f'filter (IIR): {len(edf_files)} total, {N} need filtering')

    # -------------------------------------------------------------------
    # Design filters (once — all segments share the same sfreq)
    # -------------------------------------------------------------------
    # Read first EDF to get sfreq
    first_raw = mne.io.read_raw_edf(to_filter[0][0], preload=True, verbose='ERROR')
    sfreq = first_raw.info['sfreq']
    ch_names = first_raw.ch_names

    b_n, a_n = iirnotch(50, Q=30, fs=sfreq)
    b_hp, a_hp = butter(2, 0.3 / (sfreq / 2), btype='high')
    b_lp, a_lp = butter(2, 35 / (sfreq / 2), btype='low')

    print(f'  notch: iirnotch Q=30 @ {sfreq} Hz  |  '
          f'bandpass: HP 0.3 + LP 35 Hz  |  channels: {len(ch_names)}')

    # -------------------------------------------------------------------
    # Process each segment
    # -------------------------------------------------------------------
    for i, (src, dst) in enumerate(to_filter):
        raw = mne.io.read_raw_edf(src, preload=True, verbose='ERROR')
        data = raw.get_data() * 1e6  # V → uV
        picks = list(range(len(raw.ch_names)))

        for ch_idx in picks:
            x = data[ch_idx]
            x = lfilter(b_hp, a_hp, x)
            x = lfilter(b_lp, a_lp, x)
            x = lfilter(b_n,  a_n,  x)
            data[ch_idx] = x

        # Update raw data (uV → V) and save
        for j, ch_idx in enumerate(picks):
            raw._data[ch_idx] = data[ch_idx] * 1e-6

        mne.export.export_raw(dst, raw, fmt='edf', overwrite=True, verbose='ERROR')
        dur = raw.times[-1] - raw.times[0]
        print(f'  [{i+1:4d}/{N}] {os.path.basename(dst)}  ({dur:.1f}s)')

    print(f'\nfilter done! {N} filtered EDFs → data_filtered/')


if __name__ == '__main__':
    main()
