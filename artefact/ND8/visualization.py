"""
visualization.py — time-domain waveforms + PSD + comparison plots

Loads filtered EDFs from the session's data_filtered/, generates per-artifact
time.png + psd.png and comparison plots across all artifact types.
All outputs go into the session's figures/ folder.

Usage:
    python visualization.py                             # auto-detect session
    python visualization.py recording1                   # specific session
"""
import sys; sys.stdout.reconfigure(encoding='utf-8')
import os, glob, shutil
from pathlib import Path
import mne, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================
# Paths — resolve session folder
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent  # 伪迹/ND8/

if len(sys.argv) > 1:
    SESSION = sys.argv[1]
else:
    # Auto-detect: find first session folder with data_filtered/
    sessions = sorted([
        d for d in os.listdir(SCRIPT_DIR)
        if os.path.isdir(os.path.join(SCRIPT_DIR, d))
        and os.path.exists(os.path.join(SCRIPT_DIR, d, 'data_filtered'))
    ])
    if not sessions:
        raise FileNotFoundError(
            f'No session with data_filtered/ found under {SCRIPT_DIR}. '
            f'Run filter.py first.')
    SESSION = sessions[0]
    print(f'Auto-detected session: {SESSION}')

TARGET_DIR = os.path.join(SCRIPT_DIR, SESSION)
if not os.path.isdir(TARGET_DIR):
    raise FileNotFoundError(f'Session folder not found: {TARGET_DIR}')

DATA_FILT = os.path.join(TARGET_DIR, 'data_filtered')
OUT_DIR   = os.path.join(TARGET_DIR, 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

# Font
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

print(f'visualization: {SESSION}  ({TARGET_DIR})')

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
    segments[label] = {'data': d_ac, 'times': t, 'sfreq': r.info['sfreq'],
                        'ch_names': r.ch_names, 'duration': t[-1]-t[0]}
    chs = r.ch_names
    ac_str = f'CH1=[{d_ac[chs.index("CH1")].min():.0f},{d_ac[chs.index("CH1")].max():.0f}] ...'
    print(f'  OK {label:<28s} {ac_str} uV')

# All 8 ND8 channels sorted by number
plot_chs = sorted(range(8), key=lambda i: int(
    segments[list(segments.keys())[0]]['ch_names'][i][2:]))

# ============================================================
# 2. Time + PSD per artifact (grouped in subfolders)
# ============================================================
n_plot = len(plot_chs)
ch_colors = plt.cm.tab10(np.linspace(0, 1, n_plot))
for label, seg in segments.items():
    subdir = os.path.join(OUT_DIR, label)
    os.makedirs(subdir, exist_ok=True)

    data, times, chs = seg['data'], seg['times'], seg['ch_names']

    # ---- Time-domain ----
    fig, axes = plt.subplots(n_plot, 1, figsize=(14, 2.5*n_plot), sharex=True)
    if n_plot == 1: axes = [axes]
    fig.suptitle(f'{SESSION}  {label} — Time Domain (filtered)',
                 fontsize=14, fontweight='bold')
    for i, ci in enumerate(plot_chs):
        axes[i].plot(times, data[ci], lw=0.6, color=ch_colors[i])
        axes[i].set_ylabel(f'{chs[ci]} (uV)', fontsize=9)
        axes[i].grid(True, alpha=0.3)
        axes[i].set_ylim(-200, 200)
    axes[-1].set_xlabel('Time (s)', fontsize=11)
    fig.savefig(os.path.join(subdir, 'time.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ---- PSD (MNE pipeline) ----
    f_ = os.path.join(DATA_FILT, f'{label}.edf')
    r = mne.io.read_raw_edf(f_, preload=True, verbose='ERROR')
    n_fft = min(int(seg['sfreq'] * 2), len(r))
    n_overlap = n_fft // 2
    if n_fft >= len(r):
        n_fft = max(len(r) // 2, 16)
        n_overlap = n_fft // 4
    if n_overlap >= n_fft:
        n_overlap = max(n_fft - 1, 0)
    psd = r.compute_psd(method='welch', fmin=0.3, fmax=35, picks=plot_chs,
                         n_fft=n_fft, n_overlap=n_overlap, verbose='ERROR')
    fig2 = psd.plot(spatial_colors=False, average=False, show=False)
    # Recolor per channel
    psd_axes = fig2.get_axes()
    for j, ax in enumerate(psd_axes):
        if j < n_plot:
            for line in ax.get_lines():
                line.set_color(ch_colors[j])
    fig2.suptitle(f'{SESSION}  {label} — PSD', fontsize=14, fontweight='bold')
    fig2.savefig(os.path.join(subdir, 'psd.png'), dpi=150, bbox_inches='tight')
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
ax.set_title(f'{SESSION} — {ch0_name} All Artifacts Time Domain (filtered)',
             fontsize=14, fontweight='bold')
ax.set_ylim(-200, 200)
ax.legend(loc='upper right', fontsize=7, ncol=2); ax.grid(True, alpha=0.3)
fig.savefig(os.path.join(OUT_DIR, 'compare_time_all.png'), dpi=150,
            bbox_inches='tight'); plt.close()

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
    p = r.compute_psd(method='welch', fmin=0.3, fmax=35, picks=[ch0],
                       n_fft=n_fft, n_overlap=n_overlap, verbose='ERROR')
    ax.semilogy(p.freqs, p.get_data()[0], lw=1.2, color=colors[idx],
                label=label, alpha=0.85)
ax.set_xlabel('Frequency (Hz)', fontsize=12)
ax.set_ylabel(f'Power (V^2/Hz) [{ch0_name}]', fontsize=12)
ax.set_title(f'{SESSION} — {ch0_name} All Artifacts PSD (0.3~35Hz)',
             fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=7, ncol=2); ax.grid(True, alpha=0.3)
fig.savefig(os.path.join(OUT_DIR, 'compare_psd_all.png'), dpi=150,
            bbox_inches='tight'); plt.close()

print(f'  done (compare_time_all + compare_psd_all)')

n_files = sum(len(files) for _, _, files in os.walk(OUT_DIR))
print(f'\nvisualization done! {n_files} files → {OUT_DIR}/')
