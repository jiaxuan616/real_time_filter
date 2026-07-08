"""
compute_mse.py — Compare aligned ND8 vs Curry8: overlay plot + MSE

Reads aligned .npy from align_data.py, computes per-segment and overall
MSE between the two signals, plots overlaid comparison.

Usage:
    conda activate eeg
    python compute_mse.py
"""
import os
from pathlib import Path

import csv

import numpy as np
from scipy.signal import welch
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = os.path.join(SCRIPT_DIR, 'aligned_data')
OUT_DIR = os.path.join(SCRIPT_DIR, 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

SEG_DUR = 10.0
SKIP_S = 4.0

# ============================================================
# 1. Load aligned data
# ============================================================
nd8 = np.load(os.path.join(DATA_DIR, 'nd8_aligned.npy'))
curry = np.load(os.path.join(DATA_DIR, 'curry_aligned.npy'))

info = {}
with open(os.path.join(DATA_DIR, 'align_info.txt')) as f:
    for line in f:
        k, v = line.strip().split('=')
        info[k] = float(v)
fs = info['nd8_fs']

# Skip first N seconds
i0 = int(SKIP_S * fs)
nd8_use = nd8[i0:]
curry_use = curry[i0:]
total_s = len(nd8_use) / fs

# AC-couple globally
nd8_ac = nd8_use - nd8_use.mean()
curry_ac = curry_use - curry_use.mean()

t = np.arange(len(nd8_ac)) / fs

# ============================================================
# 2. Per-segment and overall MSE
# ============================================================
print(f'{"Segment":<12} {"Start(s)":>8} {"End(s)":>8} {"MSE(uV2)":>10} {"RMSE(uV)":>10} {"Pearson r":>10}')
print('-' * 64)

overall_mse = np.mean((nd8_ac - curry_ac) ** 2)
overall_r, overall_r_p = pearsonr(nd8_ac, curry_ac)
seg_mses = []
seg_rs = []

n_seg = int(np.ceil(total_s / SEG_DUR))
for seg in range(n_seg):
    s0 = int(seg * SEG_DUR * fs)
    s1 = int(min((seg + 1) * SEG_DUR, total_s) * fs)
    if s1 - s0 < fs:
        continue
    n = nd8_ac[s0:s1]
    c = curry_ac[s0:s1]
    mse = np.mean((n - c) ** 2)
    rmse = np.sqrt(mse)
    r_val, _ = pearsonr(n, c)
    seg_mses.append(mse)
    seg_rs.append(r_val)
    print(f'seg_{seg:03d}     {seg * SEG_DUR:>8.0f} {min((seg + 1) * SEG_DUR, total_s):>8.0f} {mse:>10.1f} {rmse:>10.1f} {r_val:>10.4f}')

overall_rmse = np.sqrt(overall_mse)
print('-' * 64)
print(f'{"OVERALL":<12} {0:>8} {total_s:>8.0f} {overall_mse:>10.1f} {overall_rmse:>10.1f} {overall_r:>10.4f}')

# ============================================================
# 3. Overlaid plot
# ============================================================
fig, ax = plt.subplots(figsize=(22, 7))
ax.plot(t, nd8_ac, lw=0.4, color='#d62728', label='ND8 CH7', alpha=0.85)
ax.plot(t, curry_ac, lw=0.4, color='#1f77b4', label='Curry8 F4', alpha=0.85)
ax.set_xlabel('Time (s)', fontsize=12)
ax.set_ylabel('Amplitude (uV)', fontsize=12)
ax.set_title(f'Aligned Comparison — {total_s:.0f}s  |  '
             f'MSE = {overall_mse:.0f} uV$^2$  |  RMSE = {overall_rmse:.0f} uV  |  '
             f'r = {overall_r:.4f}',
             fontsize=14, fontweight='bold')
ax.set_ylim(-500, 500)
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)
fig.savefig(os.path.join(OUT_DIR, 'mse_comparison.png'), dpi=150,
            bbox_inches='tight')
plt.close()

# ============================================================
# 4. MSE bar chart per segment
# ============================================================
fig, ax = plt.subplots(figsize=(14, 4))
x = np.arange(len(seg_mses))
bars = ax.bar(x, seg_mses, color='#9467bd', alpha=0.7)
ax.set_xticks(x)
ax.set_xticklabels([f'{i*SEG_DUR:.0f}s' for i in range(len(seg_mses))], rotation=45)
ax.set_ylabel('MSE (uV^2)', fontsize=11)
ax.set_title(f'MSE per 10s Segment  |  Overall MSE = {overall_mse:.0f} uV$^2$  |  Overall r = {overall_r:.4f}',
             fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
fig.savefig(os.path.join(OUT_DIR, 'mse_bars.png'), dpi=150,
            bbox_inches='tight')
plt.close()

# ============================================================
# 5. Pearson r bar chart per segment
# ============================================================
fig, ax = plt.subplots(figsize=(14, 4))
x = np.arange(len(seg_rs))
bars = ax.bar(x, seg_rs, color='#2ca02c', alpha=0.7)
ax.axhline(y=overall_r, color='#d62728', linestyle='--', lw=1.5,
           label=f'Overall r = {overall_r:.4f}')
ax.set_xticks(x)
ax.set_xticklabels([f'{i*SEG_DUR:.0f}s' for i in range(len(seg_rs))], rotation=45)
ax.set_ylabel("Pearson r", fontsize=11)
ax.set_ylim(0, 1)
ax.set_title(f'Pearson r per 10s Segment  |  Overall r = {overall_r:.4f}',
             fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.grid(True, alpha=0.3, axis='y')
fig.savefig(os.path.join(OUT_DIR, 'pearsonr_bars.png'), dpi=150,
            bbox_inches='tight')
plt.close()

# ============================================================
# 6. Save results to CSV
# ============================================================
csv_path = os.path.join(DATA_DIR, 'mse_results.csv')
with open(csv_path, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['segment', 'start_s', 'end_s', 'mse_uv2', 'rmse_uv', 'pearson_r'])
    for seg in range(n_seg):
        s0 = int(seg * SEG_DUR * fs)
        s1 = int(min((seg + 1) * SEG_DUR, total_s) * fs)
        if s1 - s0 < fs:
            continue
        writer.writerow([
            f'seg_{seg:03d}',
            f'{seg * SEG_DUR:.1f}',
            f'{min((seg + 1) * SEG_DUR, total_s):.1f}',
            f'{seg_mses[seg]:.2f}',
            f'{np.sqrt(seg_mses[seg]):.2f}',
            f'{seg_rs[seg]:.4f}',
        ])
    writer.writerow([
        'OVERALL',
        '0.0',
        f'{total_s:.1f}',
        f'{overall_mse:.2f}',
        f'{overall_rmse:.2f}',
        f'{overall_r:.4f}',
    ])

print(f'\nDone → {OUT_DIR}/')
print(f'  mse_comparison.png — overlaid waveform with MSE + r')
print(f'  mse_bars.png — MSE per segment bar chart')
print(f'  pearsonr_bars.png — Pearson r per segment bar chart')
print(f'  mse_results.csv — per-segment + overall metrics → {csv_path}')
