"""
visualization.py — time-domain waveforms + PSD + comparison plots
(Aligned with 伪迹 pipeline — per-artifact subfolders + comparison overlays)

Loads filtered EDFs from data_filtered/, generates per-artifact time.png + psd.png
and comparison plots across all artifact types.

Usage:
    conda activate eeg
    python visualization.py
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import os
import glob
from pathlib import Path

import numpy as np
import mne
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths (relative to this script)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILT = os.path.join(SCRIPT_DIR, 'data_filtered')
OUT_DIR   = os.path.join(SCRIPT_DIR, 'figures')

# Ensure output exists (incremental — never clears existing figures)
os.makedirs(OUT_DIR, exist_ok=True)

# Font
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

TARGET = 'PhysioMotion'
print(f'visualization: {TARGET}  ({SCRIPT_DIR})')

# ============================================================
# 1. Load filtered segments
# ============================================================
print('\nLoading filtered segments...')
edf_files = sorted(glob.glob(os.path.join(DATA_FILT, '*.edf')))
segments = {}

for f_ in edf_files:
    label = os.path.splitext(os.path.basename(f_))[0]
    r = mne.io.read_raw_edf(f_, preload=True, verbose='ERROR')
    d, t = r.get_data(return_times=True)
    d_ac = (d * 1e6) - (d * 1e6).mean(axis=1, keepdims=True)
    segments[label] = {
        'data': d_ac, 'times': t, 'sfreq': r.info['sfreq'],
        'ch_names': r.ch_names, 'duration': t[-1] - t[0]
    }
    chs = r.ch_names
    ac_str = '  '.join(
        f'{ch}=[{d_ac[chs.index(ch)].min():.0f},{d_ac[chs.index(ch)].max():.0f}]'
        for ch in chs[:3]
    )
    print(f'  OK {label:<40s} {ac_str} uV')

# All 8 bipolar channels
plot_chs = sorted(range(8), key=lambda i: int(
    segments[list(segments.keys())[0]]['ch_names'][i][2:].split(':')[0]
))

# ============================================================
# Helper: parse EDF label into artifact/subject/run/trial
# ============================================================
def parse_label(label):
    """Parse 'sub-1_run-01_blink_2' into (artifact='blink', subject='sub-1',
    run='run-01', trial=2)."""
    parts = label.split('_', 2)  # ['sub-1', 'run-01', 'blink_2']
    if len(parts) < 3:
        return label, 'unknown', 'unknown', 1
    subject, run, artifact_raw = parts[0], parts[1], parts[2]
    # Check for numeric trial suffix
    ap = artifact_raw.rsplit('_', 1)
    if len(ap) == 2 and ap[1].isdigit():
        artifact = ap[0]
        trial = int(ap[1])
    else:
        artifact = artifact_raw
        trial = 1
    return artifact, subject, run, trial


# ============================================================
# 2. Time + PSD per artifact (grouped in subfolders)
# ============================================================
n_plot = len(plot_chs)
ch_colors = plt.cm.tab10(np.linspace(0, 1, n_plot))

for label, seg in segments.items():
    artifact, subject, run, trial = parse_label(label)
    subdir = os.path.join(OUT_DIR, artifact, subject, run, f'trial_{trial:03d}')

    # Skip if already generated
    if os.path.exists(os.path.join(subdir, 'time.png')) and \
       os.path.exists(os.path.join(subdir, 'psd.png')):
        continue

    os.makedirs(subdir, exist_ok=True)

    data, times, chs = seg['data'], seg['times'], seg['ch_names']

    # ---- Time-domain ----
    fig, axes = plt.subplots(n_plot, 1, figsize=(14, 2.5 * n_plot), sharex=True)
    if n_plot == 1:
        axes = [axes]
    fig.suptitle(f'{TARGET}  {label} — Time Domain (filtered)',
                 fontsize=14, fontweight='bold')
    for i, ci in enumerate(plot_chs):
        axes[i].plot(times, data[ci], lw=0.6, color=ch_colors[i])
        axes[i].set_ylabel(f'{chs[ci]} (uV)', fontsize=9)
        axes[i].grid(True, alpha=0.3)
        axes[i].set_ylim(-200, 200)
    axes[-1].set_xlabel('Time (s)', fontsize=11)
    fig.savefig(os.path.join(subdir, 'time.png'), dpi=150,
                bbox_inches='tight')
    plt.close()

    # ---- PSD (MNE pipeline) ----
    f_ = os.path.join(DATA_FILT, f'{label}.edf')
    r = mne.io.read_raw_edf(f_, preload=True, verbose='ERROR')
    n_fft = min(int(seg['sfreq'] * 2), len(r))
    n_overlap = n_fft // 2
    # Guard: very short segments need smaller n_fft
    if n_fft >= len(r):
        n_fft = max(len(r) // 2, 16)
        n_overlap = n_fft // 4
    if n_overlap >= n_fft:
        n_overlap = max(n_fft - 1, 0)
    psd = r.compute_psd(method='welch', fmin=0.5, fmax=80, picks=plot_chs,
                         n_fft=n_fft, n_overlap=n_overlap, verbose='ERROR')
    fig2 = psd.plot(spatial_colors=False, average=False, show=False)
    # Recolor per channel
    psd_axes = fig2.get_axes()
    for j, ax in enumerate(psd_axes):
        if j < n_plot:
            for line in ax.get_lines():
                line.set_color(ch_colors[j])
    fig2.suptitle(f'{TARGET}  {label} — PSD', fontsize=14, fontweight='bold')
    fig2.savefig(os.path.join(subdir, 'psd.png'), dpi=150,
                 bbox_inches='tight')
    plt.close('all')

    print(f'  {label}')

print(f'  done ({len(segments)} artifact folders)')

# ============================================================
# 3. Comparison plots
# ============================================================
print('Comparison plots...')
ch0 = plot_chs[0]
ch0_name = segments[list(segments.keys())[0]]['ch_names'][ch0]
colors = plt.cm.tab10(np.linspace(0, 1, len(segments)))

# ---- Time-domain overlay ----
fig, ax = plt.subplots(figsize=(18, 7))
for idx, (label, seg) in enumerate(segments.items()):
    t = seg['times'] - seg['times'][0]
    ax.plot(t, seg['data'][ch0], lw=0.8, color=colors[idx],
            label=f'{label} ({seg["duration"]:.1f}s)', alpha=0.85)
ax.set_xlabel('Time (s)', fontsize=12)
ax.set_ylabel(f'Amplitude (uV) [{ch0_name}]', fontsize=12)
ax.set_title(f'{TARGET} — {ch0_name} All Artifacts Time Domain (filtered)',
             fontsize=14, fontweight='bold')
ax.set_ylim(-200, 200)
ax.legend(loc='upper right', fontsize=7, ncol=2)
ax.grid(True, alpha=0.3)
fig.savefig(os.path.join(OUT_DIR, 'compare_time_all.png'), dpi=150,
            bbox_inches='tight')
plt.close()

# ---- Frequency-domain overlay ----
fig, ax = plt.subplots(figsize=(18, 7))
for idx, (label, seg) in enumerate(segments.items()):
    f_ = os.path.join(DATA_FILT, f'{label}.edf')
    r = mne.io.read_raw_edf(f_, preload=True, verbose='ERROR')
    n_fft = min(int(seg['sfreq'] * 2), len(r))
    n_overlap = n_fft // 2
    if n_fft >= len(r):
        n_fft = max(len(r) // 2, 16)
        n_overlap = n_fft // 4
    if n_overlap >= n_fft:
        n_overlap = max(n_fft - 1, 0)
    p = r.compute_psd(method='welch', fmin=0.5, fmax=80, picks=[ch0],
                       n_fft=n_fft, n_overlap=n_overlap, verbose='ERROR')
    ax.semilogy(p.freqs, p.get_data()[0], lw=1.2, color=colors[idx],
                label=label, alpha=0.85)
ax.set_xlabel('Frequency (Hz)', fontsize=12)
ax.set_ylabel(f'Power (V^2/Hz) [{ch0_name}]', fontsize=12)
ax.set_title(f'{TARGET} — {ch0_name} All Artifacts PSD (0.5~80Hz)',
             fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=7, ncol=2)
ax.grid(True, alpha=0.3)
fig.savefig(os.path.join(OUT_DIR, 'compare_psd_all.png'), dpi=150,
            bbox_inches='tight')
plt.close()

print(f'  done (compare_time_all + compare_psd_all)')

n_files = sum(len(files) for _, _, files in os.walk(OUT_DIR))
print(f'\nvisualization done! {n_files} files → {OUT_DIR}/')
