"""
visualize_aligned.py — Step 3: Plot aligned ND8+Curry8 comparison figures

Reads aligned .npy from align_data.py, skips first 2s, segments into 10s windows.
Each segment: ND8 CH7 (top) + Curry8 F4 inverted (bottom), shared x-axis.
Time axis starts at 0 (common aligned reference).

Output: figures/segments/seg_xxx/time.png + psd.png

Usage:
    conda activate eeg
    python visualize_aligned.py
"""
import os, shutil
from pathlib import Path

import numpy as np
from scipy.signal import welch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = os.path.join(SCRIPT_DIR, 'aligned_data')
OUT_DIR = os.path.join(SCRIPT_DIR, 'figures', 'segments')

if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ALIGN_SKIP_S = 4.0   # discard first N seconds of aligned data
SEG_DUR = 10.0        # seconds per segment

# ============================================================
# 1. Load aligned data
# ============================================================
print('Loading aligned data...')
nd8 = np.load(os.path.join(DATA_DIR, 'nd8_aligned.npy'))
curry = np.load(os.path.join(DATA_DIR, 'curry_aligned.npy'))

info = {}
with open(os.path.join(DATA_DIR, 'align_info.txt')) as f:
    for line in f:
        k, v = line.strip().split('=')
        info[k] = float(v)

nd8_fs = info['nd8_fs']
common_dur = info['common_dur']
offset_s = info['offset_s']

print(f'  ND8: {len(nd8)} samples @ {nd8_fs} Hz')
print(f'  Curry8: {len(curry)} samples')
print(f'  Common duration: {common_dur:.1f}s')
print(f'  Offset: {offset_s:.3f}s')

# ============================================================
# 2. Skip first N seconds, segment into windows
# ============================================================
skip_idx = int(ALIGN_SKIP_S * nd8_fs)
usable = common_dur - ALIGN_SKIP_S
n_seg = int(np.ceil(usable / SEG_DUR))

print(f'\nSkip {ALIGN_SKIP_S:.0f}s, {usable:.0f}s usable → {n_seg} segments')

for seg in range(n_seg):
    t_start = seg * SEG_DUR
    t_end = min((seg + 1) * SEG_DUR, usable)
    i0 = skip_idx + int(t_start * nd8_fs)
    i1 = skip_idx + int(t_end * nd8_fs)

    n_nd8 = nd8[i0:i1]
    n_curry = curry[i0:i1]

    if len(n_nd8) < 10:
        continue

    # AC-couple per segment
    nd8_ac = n_nd8 - n_nd8.mean()
    curry_ac = n_curry - n_curry.mean()

    t_rel = np.arange(len(nd8_ac)) / nd8_fs
    dur = len(nd8_ac) / nd8_fs

    seg_name = f'seg_{seg:03d}'
    seg_dir = os.path.join(OUT_DIR, seg_name)
    os.makedirs(seg_dir, exist_ok=True)

    # ---- Time-domain: stacked comparison ----
    fig, axes = plt.subplots(2, 1, figsize=(14, 5), sharex=True)
    fig.suptitle(f'Aligned ND8+Curry8 — {t_start:.0f}–{t_start + dur:.0f}s',
                 fontsize=14, fontweight='bold')

    axes[0].plot(t_rel, nd8_ac, lw=0.6, color='#d62728')
    axes[0].set_ylabel('ND8 CH7 (uV)', fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(-500, 500)

    axes[1].plot(t_rel, curry_ac, lw=0.6, color='#1f77b4')
    axes[1].set_ylabel('Curry8 F4 (uV)', fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(-500, 500)

    axes[-1].set_xlabel('Time (s)', fontsize=11)
    fig.savefig(os.path.join(seg_dir, 'time.png'), dpi=150,
                bbox_inches='tight')
    plt.close()

    # ---- PSD: overlay both ----
    fig, ax = plt.subplots(figsize=(12, 5))
    for label, sig, color in [
        ('ND8 CH7', nd8_ac, '#d62728'),
        ('Curry8 F4', curry_ac, '#1f77b4')]:
        nperseg = min(int(nd8_fs * 2), len(sig))
        noverlap = nperseg // 2
        if nperseg >= len(sig):
            nperseg = max(len(sig) // 2, 16)
            noverlap = nperseg // 4
        if noverlap >= nperseg:
            noverlap = max(nperseg - 1, 0)
        f_psd, p_psd = welch(sig, fs=nd8_fs, nperseg=nperseg,
                             noverlap=noverlap)
        mask = (f_psd >= 0.3) & (f_psd <= 35)
        ax.semilogy(f_psd[mask], p_psd[mask], lw=1.2, color=color,
                    label=label, alpha=0.85)
    ax.set_xlabel('Frequency (Hz)', fontsize=11)
    ax.set_ylabel('Power (uV^2/Hz)', fontsize=11)
    ax.set_title(f'PSD — {t_start:.0f}–{t_start + dur:.0f}s',
                 fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.savefig(os.path.join(seg_dir, 'psd.png'), dpi=150,
                bbox_inches='tight')
    plt.close()

    print(f'  {seg_name}  {t_start:.0f}–{t_start + dur:.0f}s  ({len(nd8_ac)} samples)')

# ============================================================
# 3. Full-timeline plots (stacked + overlaid)
# ============================================================
print('\nFull-timeline plots...')

# Extract usable range (after skip)
full_nd8 = nd8[skip_idx:skip_idx + int(usable * nd8_fs)]
full_curry = curry[skip_idx:skip_idx + int(usable * nd8_fs)]
full_t = np.arange(len(full_nd8)) / nd8_fs
full_nd8_ac = full_nd8 - full_nd8.mean()
full_curry_ac = full_curry - full_curry.mean()

# ---- Full stacked ----
fig, axes = plt.subplots(2, 1, figsize=(22, 8), sharex=True)
fig.suptitle(f'Aligned ND8+Curry8 — Full {usable:.0f}s (filtered)',
             fontsize=14, fontweight='bold')

axes[0].plot(full_t, full_nd8_ac, lw=0.3, color='#d62728')
axes[0].set_ylabel('ND8 CH7 (uV)', fontsize=11)
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim(-500, 500)

axes[1].plot(full_t, full_curry_ac, lw=0.3, color='#1f77b4')
axes[1].set_ylabel('Curry8 F4 (uV)', fontsize=11)
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim(-500, 500)

axes[-1].set_xlabel('Time (s)', fontsize=12)
fig.savefig(os.path.join(OUT_DIR, '..', 'full_stacked.png'), dpi=150,
            bbox_inches='tight')
plt.close()

# ---- Full overlaid ----
fig, ax = plt.subplots(figsize=(22, 6))
ax.plot(full_t, full_nd8_ac, lw=0.4, color='#d62728', label='ND8 CH7', alpha=0.85)
ax.plot(full_t, full_curry_ac, lw=0.4, color='#1f77b4', label='Curry8 F4', alpha=0.85)
ax.set_xlabel('Time (s)', fontsize=12)
ax.set_ylabel('Amplitude (uV)', fontsize=12)
ax.set_title(f'Aligned ND8+Curry8 — Full {usable:.0f}s Overlaid (filtered)',
             fontsize=14, fontweight='bold')
ax.set_ylim(-500, 500)
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)
fig.savefig(os.path.join(OUT_DIR, '..', 'full_overlaid.png'), dpi=150,
            bbox_inches='tight')
plt.close()

# ---- Full PSD overlay ----
fig, ax = plt.subplots(figsize=(14, 6))
for label, sig, color in [
    ('ND8 CH7', full_nd8_ac, '#d62728'),
    ('Curry8 F4', full_curry_ac, '#1f77b4')]:
    nperseg = min(int(nd8_fs * 4), len(sig))
    noverlap = nperseg // 2
    if noverlap >= nperseg:
        noverlap = max(nperseg - 1, 0)
    f_psd, p_psd = welch(sig, fs=nd8_fs, nperseg=nperseg, noverlap=noverlap)
    mask = (f_psd >= 0.3) & (f_psd <= 35)
    ax.semilogy(f_psd[mask], p_psd[mask], lw=1.2, color=color,
                label=label, alpha=0.85)
ax.set_xlabel('Frequency (Hz)', fontsize=12)
ax.set_ylabel('Power (uV^2/Hz)', fontsize=12)
ax.set_title(f'Full PSD — {usable:.0f}s (filtered)', fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)
fig.savefig(os.path.join(OUT_DIR, '..', 'full_psd.png'), dpi=150,
            bbox_inches='tight')
plt.close()

print(f'  full_stacked.png + full_overlaid.png + full_psd.png saved')

# Clean old separate figures
for old_dir in ['ND8(single)/figures', 'NeuroScan Curry8(single)/figures']:
    p = os.path.join(SCRIPT_DIR, old_dir)
    if os.path.exists(p):
        shutil.rmtree(p)

n_files = sum(1 for _ in Path(OUT_DIR).rglob('*.png'))
print(f'\ndone! {n_seg} segments, {n_files} figures → {OUT_DIR}/')
