"""
compare_single.py — Cross-subject comparison per single artifact type

For each single-type artifact (blink, chew, hor_headm, etc.), picks one trial
per subject (preferring run-01), overlays time-domain + PSD for all 8 subjects.

Output: figures/compare/{artifact}_time.png + {artifact}_psd.png
"""
import os, glob
from pathlib import Path

import numpy as np
import mne
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILT = os.path.join(SCRIPT_DIR, 'data_filtered')
OUT_DIR   = os.path.join(SCRIPT_DIR, 'figures', 'compare')
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---- Compound artifacts (skip) ----
COMPOUND = {
    'blink_eyebrow', 'blink_hor_headm', 'blink_ver_headm',
    'blink_speak', 'swallow_eyebrow', 'tongue_eyebrow',
    'walk_speak', 'walk_speak_blink', 'head_turn_blink',
    'walk_speak_blink_head_turn', 'blink_ver',
}

# ---- Colours for up to 8 subjects ----
SUBJ_COLORS = plt.cm.tab10(np.linspace(0, 1, 10))

# ============================================================
# 1. Group EDFs by artifact type → subject → file
# ============================================================
all_edfs = sorted(glob.glob(os.path.join(DATA_FILT, '*.edf')))
artifacts = {}  # {artifact: {subject: edf_path}}

for f in all_edfs:
    name = os.path.basename(f).replace('.edf', '')
    parts = name.split('_', 2)
    subject, run, artifact_raw = parts[0], parts[1], parts[2]
    # Strip numeric trial suffix
    ap = artifact_raw.rsplit('_', 1)
    if len(ap) == 2 and ap[1].isdigit():
        artifact = ap[0]
    else:
        artifact = artifact_raw
    if artifact in COMPOUND:
        continue
    # Skip compound-looking names
    if artifact.count('_') >= 2:
        continue

    artifacts.setdefault(artifact, {})
    # Prefer run-01
    if subject not in artifacts[artifact]:
        artifacts[artifact][subject] = (run, f)

print(f'Artifact types to compare: {len(artifacts)}')
for name in sorted(artifacts):
    subs = sorted(artifacts[name].keys())
    print(f'  {name:<16s} {len(subs)} subjects: {subs}')

# ============================================================
# 2. Plot per artifact type
# ============================================================
CH_IDX = 0  # use first channel

for artifact in sorted(artifacts):
    subj_data = artifacts[artifact]
    subjects = sorted(subj_data.keys())
    n_subj = len(subjects)
    if n_subj < 2:
        continue

    colors = SUBJ_COLORS[:n_subj]
    segs = {}  # {subject: {'data':..., 'times':..., 'ch_name':..., 'duration':...}}

    for subj in subjects:
        run, edf_path = subj_data[subj]
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose='ERROR')
        d, t = raw.get_data(return_times=True)
        d_ac = (d * 1e6) - (d * 1e6).mean(axis=1, keepdims=True)
        segs[subj] = {
            'data': d_ac, 'times': t - t[0],
            'ch_name': raw.ch_names[CH_IDX],
            'duration': t[-1] - t[0],
            'sfreq': raw.info['sfreq'],
        }

    ch_name = segs[subjects[0]]['ch_name']

    # Output subfolder per artifact
    art_dir = os.path.join(OUT_DIR, artifact)
    os.makedirs(art_dir, exist_ok=True)

    # Truncate all subjects to the shortest duration
    min_dur = min(s['duration'] for s in segs.values())

    # ---- Time-domain: stacked subplots (one row per subject) ----
    fig, axes = plt.subplots(n_subj, 1, figsize=(14, 2.5 * n_subj),
                             sharex=True, squeeze=True)
    if n_subj == 1:
        axes = [axes]
    fig.suptitle(f'{artifact} — Time Domain ({n_subj} subjects)',
                 fontsize=14, fontweight='bold')
    for i, subj in enumerate(subjects):
        s = segs[subj]
        # Truncate to min_dur
        mask = s['times'] <= min_dur
        t = s['times'][mask]
        d = s['data'][CH_IDX][mask]
        axes[i].plot(t, d, lw=0.6, color=colors[i])
        axes[i].set_ylabel(f'{subj} (uV)', fontsize=9)
        axes[i].grid(True, alpha=0.3)
        axes[i].set_ylim(-200, 200)
    axes[-1].set_xlabel('Time (s)', fontsize=11)
    fig.savefig(os.path.join(art_dir, 'time.png'), dpi=150,
                bbox_inches='tight')
    plt.close()

    # ---- PSD: stacked subplots (one row per subject) ----
    fig, axes = plt.subplots(n_subj, 1, figsize=(10, 2.2 * n_subj),
                             sharex=True, squeeze=True)
    if n_subj == 1:
        axes = [axes]
    fig.suptitle(f'{artifact} — PSD ({n_subj} subjects)',
                 fontsize=14, fontweight='bold')
    for i, subj in enumerate(subjects):
        s = segs[subj]
        f_path = subj_data[subj][1]
        raw = mne.io.read_raw_edf(f_path, preload=True, verbose='ERROR')
        n_fft = min(int(s['sfreq'] * 2), len(raw))
        n_overlap = n_fft // 2
        if n_fft >= len(raw):
            n_fft = max(len(raw) // 2, 16)
            n_overlap = n_fft // 4
        if n_overlap >= n_fft:
            n_overlap = max(n_fft - 1, 0)
        psd = raw.compute_psd(method='welch', fmin=0.5, fmax=80,
                               picks=[CH_IDX], n_fft=n_fft,
                               n_overlap=n_overlap, verbose='ERROR')
        axes[i].semilogy(psd.freqs, psd.get_data()[0], lw=0.7,
                          color=colors[i])
        axes[i].set_ylabel(f'{subj}', fontsize=8)
        axes[i].grid(True, alpha=0.3)
    axes[-1].set_xlabel('Frequency (Hz)', fontsize=11)
    fig.savefig(os.path.join(art_dir, 'psd.png'), dpi=150,
                bbox_inches='tight')
    plt.close()

    print(f'  {artifact}: time + psd saved ({n_subj} subjects)')

print(f'\ndone → {OUT_DIR}/')
print(f'files: {len(os.listdir(OUT_DIR))} PNGs')
