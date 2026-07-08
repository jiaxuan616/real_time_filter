"""
plot.py — Plot Butterworth HP (N=1,2,3,4) & DC Removal frequency responses

Standard test method: unit impulse → IOnlineFilter.Process() → FFT.
Uses the same recursive code path as real-time filtering.

Usage:
    python plot.py
"""
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
CSV_PATH = SCRIPT_DIR / 'filter_data.csv'
OUT_DIR = SCRIPT_DIR / 'figures'
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

if not CSV_PATH.exists():
    print(f'ERROR: {CSV_PATH} not found. Run IIRFilterDemo first.')
    exit(1)

data = defaultdict(lambda: defaultdict(list))
with open(CSV_PATH) as f:
    f.readline()
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split(',')
        if len(parts) < 4:
            continue
        filt, domain, x, y = parts[0], parts[1], float(parts[2]), float(parts[3])
        data[filt][domain].append((x, y))

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
FMAX_MAG = 1.0    # magnitude: show roll-off region 0–1 Hz
FMAX_PHASE = 2.0  # phase: 0–2 Hz for transition-band detail

FILTERS = ['BW_HP_N1', 'BW_HP_N2', 'BW_HP_N3', 'BW_HP_N4', 'DC_Removal']
LABELS = {
    'BW_HP_N1': 'Butterworth HP N=1 (0.3 Hz)',
    'BW_HP_N2': 'Butterworth HP N=2 (0.3 Hz)',
    'BW_HP_N3': 'Butterworth HP N=3 (0.3 Hz)',
    'BW_HP_N4': 'Butterworth HP N=4 (0.3 Hz) — UNSTABLE',
    'DC_Removal': 'DC Removal (pole=0.998)',
}
COLORS = {
    'BW_HP_N1': '#1f77b4', 'BW_HP_N2': '#ff7f0e',
    'BW_HP_N3': '#2ca02c', 'BW_HP_N4': '#9467bd', 'DC_Removal': '#d62728',
}
STABLE = ['BW_HP_N1', 'BW_HP_N2', 'BW_HP_N3', 'DC_Removal']

# ============================================================================
# Figure 1: Stable filters — magnitude + phase
# ============================================================================
fig, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(14, 10))

for filt in STABLE:
    if 'mag' in data[filt]:
        pts = data[filt]['mag']
        x = [p[0] for p in pts if p[0] <= FMAX_MAG + 0.001]
        y = [p[1] for p in pts if p[0] <= FMAX_MAG + 0.001]
        ax_mag.plot(x, y, lw=1.2, color=COLORS[filt], label=LABELS[filt], alpha=0.85)

ax_mag.set_xlabel('Frequency (Hz)', fontsize=12)
ax_mag.set_ylabel('Magnitude (dB)', fontsize=12)
ax_mag.set_title(f'Magnitude Response (0–{FMAX_MAG:.0f} Hz) — Stable Filters',
                 fontsize=13, fontweight='bold')
ax_mag.grid(True, alpha=0.3)
ax_mag.set_xlim(0, FMAX_MAG)
ax_mag.axhline(y=-3, color='red', lw=0.8, ls='--', alpha=0.5)
ax_mag.axvline(x=0.3, color='red', lw=1.0, ls='--', alpha=0.7)
ax_mag.annotate('-3 dB', xy=(0.98, -3), xytext=(4, 4),
                textcoords='offset points', fontsize=9, color='red', ha='right',
                xycoords=('axes fraction', 'data'))
ax_mag.annotate('fc=0.3 Hz', xy=(0.3, 0.02), xytext=(6, -6),
                textcoords='offset points', fontsize=9, color='red',
                xycoords=('data', 'axes fraction'), va='top')

ax_mag.legend(loc='center right', fontsize=8)

for filt in STABLE:
    if 'phase' in data[filt]:
        pts = data[filt]['phase']
        x = [p[0] for p in pts if p[0] <= FMAX_PHASE + 0.001]
        y = [p[1] for p in pts if p[0] <= FMAX_PHASE + 0.001]
        ax_phase.plot(x, y, lw=1.2, color=COLORS[filt], label=LABELS[filt], alpha=0.85)

ax_phase.set_xlabel('Frequency (Hz)', fontsize=12)
ax_phase.set_ylabel('Phase (degrees)', fontsize=12)
ax_phase.set_title(f'Phase Response (0–{FMAX_PHASE:.0f} Hz) — Stable Filters',
                   fontsize=13, fontweight='bold')
ax_phase.grid(True, alpha=0.3)
ax_phase.set_xlim(0, FMAX_PHASE)

ax_phase.legend(loc='upper right', fontsize=8)

fig.suptitle('IIR Filter Frequency Response  —  Impulse → IOnlineFilter.Process() → FFT\n'
             '(BW N=4 omitted — diverges to 400+ dB)',
             fontsize=15, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / 'freq_response.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print('Saved: freq_response.png')

# ============================================================================
# Figure 2: N=4 instability — all filters + 0–0.1 Hz zoom
# ============================================================================
fig, (ax_full, ax_zoom) = plt.subplots(2, 1, figsize=(14, 10))

for filt in FILTERS:
    if 'mag' in data[filt]:
        pts = data[filt]['mag']
        x = [p[0] for p in pts if p[0] <= FMAX_MAG + 0.001]
        y = [p[1] for p in pts if p[0] <= FMAX_MAG + 0.001]
        ls = '--' if 'UNSTABLE' in LABELS.get(filt, '') else '-'
        ax_full.plot(x, y, lw=1.2, color=COLORS[filt], ls=ls,
                     label=LABELS[filt], alpha=0.85)

ax_full.set_xlabel('Frequency (Hz)', fontsize=12)
ax_full.set_ylabel('Magnitude (dB)', fontsize=12)
ax_full.set_title(f'All Filters (0–{FMAX_MAG:.0f} Hz) — N=4 dominates at 400+ dB',
                  fontsize=13, fontweight='bold')
ax_full.legend(loc='lower right', fontsize=8)
ax_full.grid(True, alpha=0.3)
ax_full.set_xlim(0, FMAX_MAG)
ax_full.axvline(x=0.3, color='red', lw=1.0, ls='--', alpha=0.5)

for filt in FILTERS:
    if 'mag' in data[filt]:
        pts = data[filt]['mag']
        x = [p[0] for p in pts if p[0] <= 1.001]
        y = [p[1] for p in pts if p[0] <= 1.001]
        ls = '--' if 'UNSTABLE' in LABELS.get(filt, '') else '-'
        ax_zoom.plot(x, y, lw=1.5, color=COLORS[filt], ls=ls,
                     label=LABELS[filt], alpha=0.85)

ax_zoom.set_xlabel('Frequency (Hz)', fontsize=12)
ax_zoom.set_ylabel('Magnitude (dB)', fontsize=12)
ax_zoom.set_title('Zoom 0–1 Hz — N=4 ~487 dB plateau, stable filters approach 0 dB',
                  fontsize=13, fontweight='bold')
ax_zoom.legend(loc='lower right', fontsize=8)
ax_zoom.grid(True, alpha=0.3)
ax_zoom.set_xlim(0, 0.5)

fig.suptitle('BW N=4 Numerical Instability — Direct-Form IIR at fc=0.3 Hz, fs=250 Hz\n'
             '487 dB plateau = pole outside unit circle (single-precision coefficient quantization)',
             fontsize=15, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / 'freq_instability_detail.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print('Saved: freq_instability_detail.png')

# ============================================================================
# Figure 3: Ideal (theoretical) Butterworth HP frequency response
# ============================================================================
FC = 0.3       # cutoff frequency (Hz)
FS = 250.0     # sampling rate (Hz) — used only for DC Removal

# Frequency grid for smooth ideal curves
f_mag_ideal = np.linspace(0.001, FMAX_MAG, 2000)  # avoid f=0 for log
f_phase_ideal = np.linspace(0.001, FMAX_PHASE, 2000)

IDEAL_COLORS = {
    'BW_HP_N1': '#1f77b4', 'BW_HP_N2': '#ff7f0e',
    'BW_HP_N3': '#2ca02c', 'BW_HP_N4': '#9467bd', 'DC_Removal': '#d62728',
}
IDEAL_LABELS = {
    'BW_HP_N1': 'Butterworth HP N=1 (ideal)',
    'BW_HP_N2': 'Butterworth HP N=2 (ideal)',
    'BW_HP_N3': 'Butterworth HP N=3 (ideal)',
    'BW_HP_N4': 'Butterworth HP N=4 (ideal)',
    'DC_Removal': 'DC Removal pole=0.998 (ideal)',
}


def butterworth_hp_ideal(f, fc, N):
    """Compute ideal analog Butterworth HP magnitude (dB) and phase (deg).

    Evaluates the continuous-time transfer function
        H(s) = s^N / prod(s - p_hp_k)
    where p_hp_k = 2π·fc / p_lp_k  (LP→HP transformation of Butterworth poles).
    """
    omega_c = 2 * np.pi * fc

    # Normalised Butterworth LP poles (left half-plane)
    k = np.arange(1, N + 1)
    p_lp = np.exp(1j * np.pi * (2 * k + N - 1) / (2 * N))

    # HP poles via s → ωc/s transformation
    p_hp = omega_c / p_lp

    mag_db = np.zeros_like(f)
    phase_deg = np.zeros_like(f)

    for i, freq in enumerate(f):
        w = 2 * np.pi * freq
        s = 1j * w
        H = s ** N
        for pk in p_hp:
            H = H / (s - pk)
        mag_db[i] = 20 * np.log10(np.abs(H))
        phase_deg[i] = np.angle(H, deg=True)

    return mag_db, phase_deg


def dc_removal_ideal(f, fs, pole):
    """Compute ideal DC Removal filter magnitude (dB) and phase (deg).

    H(z) = (1 - z⁻¹) / (1 - pole·z⁻¹)  evaluated at z = e^{j·2π·f/fs}.
    """
    mag_db = np.zeros_like(f)
    phase_deg = np.zeros_like(f)

    for i, freq in enumerate(f):
        w = 2 * np.pi * freq / fs
        z = np.exp(1j * w)
        H = (z - 1) / (z - pole)
        mag_db[i] = 20 * np.log10(np.abs(H))
        phase_deg[i] = np.angle(H, deg=True)

    return mag_db, phase_deg


fig, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(14, 10))

# --- Magnitude ---
for N in [1, 2, 3, 4]:
    key = f'BW_HP_N{N}'
    mag, _ = butterworth_hp_ideal(f_mag_ideal, FC, N)
    ax_mag.plot(f_mag_ideal, mag, lw=1.5, color=IDEAL_COLORS[key],
                label=IDEAL_LABELS[key])

# DC Removal
mag_dc, _ = dc_removal_ideal(f_mag_ideal, FS, pole=0.998)
ax_mag.plot(f_mag_ideal, mag_dc, lw=1.5, color=IDEAL_COLORS['DC_Removal'],
            label=IDEAL_LABELS['DC_Removal'], ls='--')

ax_mag.set_xlabel('Frequency (Hz)', fontsize=12)
ax_mag.set_ylabel('Magnitude (dB)', fontsize=12)
ax_mag.set_title(f'Ideal Magnitude Response (0–{FMAX_MAG:.0f} Hz) — Analog Prototype',
                 fontsize=13, fontweight='bold')
ax_mag.grid(True, alpha=0.3)
ax_mag.set_xlim(0, FMAX_MAG)
ax_mag.axhline(y=-3, color='red', lw=0.8, ls='--', alpha=0.5)
ax_mag.axvline(x=0.3, color='red', lw=1.0, ls='--', alpha=0.7)
ax_mag.annotate('-3 dB', xy=(0.98, -3), xytext=(4, 4),
                textcoords='offset points', fontsize=9, color='red', ha='right',
                xycoords=('axes fraction', 'data'))
ax_mag.annotate('fc=0.3 Hz', xy=(0.3, 0.02), xytext=(6, -6),
                textcoords='offset points', fontsize=9, color='red',
                xycoords=('data', 'axes fraction'), va='top')
ax_mag.legend(loc='lower left', fontsize=8)

# --- Phase ---
for N in [1, 2, 3, 4]:
    key = f'BW_HP_N{N}'
    _, phase = butterworth_hp_ideal(f_phase_ideal, FC, N)
    ax_phase.plot(f_phase_ideal, phase, lw=1.5, color=IDEAL_COLORS[key],
                  label=IDEAL_LABELS[key])

# DC Removal
_, phase_dc = dc_removal_ideal(f_phase_ideal, FS, pole=0.998)
ax_phase.plot(f_phase_ideal, phase_dc, lw=1.5, color=IDEAL_COLORS['DC_Removal'],
              label=IDEAL_LABELS['DC_Removal'], ls='--')

ax_phase.set_xlabel('Frequency (Hz)', fontsize=12)
ax_phase.set_ylabel('Phase (degrees)', fontsize=12)
ax_phase.set_title(f'Ideal Phase Response (0–{FMAX_PHASE:.0f} Hz) — Analog Prototype',
                   fontsize=13, fontweight='bold')
ax_phase.grid(True, alpha=0.3)
ax_phase.set_xlim(0, FMAX_PHASE)
ax_phase.legend(loc='upper right', fontsize=8)

fig.suptitle('Ideal (Theoretical) Filter Frequency Response — Butterworth HP Analog Prototype\n'
             'fc = 0.3 Hz,  DC Removal pole = 0.998, fs = 250 Hz',
             fontsize=15, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(OUT_DIR / 'freq_ideal_response.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print('Saved: freq_ideal_response.png')

print(f'\nDone! {len(list(OUT_DIR.iterdir()))} files → {OUT_DIR}/')
