"""
segmentation.py — PhysioMotion: raw 59-ch EDF → bipolar derivations → annotated FIF + split EDFs

Reads the 59-channel raw EDF (DC-coupled, 0–250 Hz), computes 8 bipolar channels
(frontal electrode minus TP7), applies annotations from Manual_Annotations CSV
(deduplicated by start/stop time), then saves:
  1. Annotated FIF (for filter.py)
  2. Individual bipolar EDFs in data/ (one per artifact trial)

File names include subject/run prefix so multiple subjects/runs can coexist.

Usage:
    conda activate eeg
    python segmentation.py                                  # sub-1 run-01
    python segmentation.py --subject sub-1 --run run-02     # specific run
    python segmentation.py --subject sub-10 --run run-01    # another subject
    python segmentation.py --edf <path> --annotations <path>  # manual paths
"""
import argparse
import os
import sys
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from mne.io import read_raw_edf

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR  # 伪迹/PhysioMotion/

# Root of the PhysioMotion_Artifact dataset (sibling of 伪迹/)
PHYSIO_ROOT = os.path.abspath(os.path.join(
    PROJECT_ROOT, '..', '..', 'PhysioMotion_Artifact', 'ds006386'))

# ---------------------------------------------------------------------------
# Bipolar derivation: frontal_electrode − TP7
# ---------------------------------------------------------------------------
REFERENCE_NAME = "TP7"
REFERENCE_IDX  = 40  # 0-based index inside the 59-channel raw EDF

CHANNELS = [
    (1,  "Fp1",  1),
    (2,  "F7",  14),
    (3,  "F3",  10),
    (4,  "Fz",   7),
    (5,  "F4",  11),
    (6,  "Fpz",  0),
    (7,  "Fp2",  2),
    (8,  "F8",  15),
]


# ---------------------------------------------------------------------------
def subject_to_flat(subject):
    """'sub-1' → 'sub1', 'sub-10' → 'sub10'"""
    return subject.replace('-', '')


def run_to_str(run):
    """'run-01' → 'run01', 'run-12' → 'run12'"""
    parts = run.split('-')
    return f'{parts[0]}{parts[1]}'


def build_default_paths(subject, run):
    """Build default EDF and CSV paths from subject and run."""
    sub_flat = subject_to_flat(subject)
    run_str = run_to_str(run)

    edf_name = f'{subject}_task-artifact_{run}_eeg.edf'
    edf_path = os.path.join(PHYSIO_ROOT, subject, 'eeg', edf_name)

    csv_name = f'{sub_flat}_{run_str}_with_samples.csv'
    csv_path = os.path.join(PHYSIO_ROOT, 'derivatives', 'Manual_Annotations', csv_name)

    # Fallback: try without _with_samples suffix
    if not os.path.exists(csv_path):
        csv_name2 = f'{sub_flat}_{run_str}.csv'
        csv_path2 = os.path.join(PHYSIO_ROOT, 'derivatives', 'Manual_Annotations',
                                 csv_name2)
        if os.path.exists(csv_path2):
            csv_path = csv_path2

    return edf_path, csv_path


# ---------------------------------------------------------------------------
def compute_bipolar_full(raw):
    """Compute 8 bipolar derivations for the full recording.
    Returns data (8, n_samples), labels, sfreq."""
    sfreq = raw.info['sfreq']
    data = raw.get_data()
    tp7 = data[REFERENCE_IDX, :]

    bipolar_list, labels = [], []
    for ch_num, elec, idx in CHANNELS:
        bipolar_list.append(data[idx, :] - tp7)
        labels.append(f"CH{ch_num}: {elec} - {REFERENCE_NAME}")

    bipolar_data = np.stack(bipolar_list, axis=0)  # volts
    return bipolar_data, labels, sfreq


# ---------------------------------------------------------------------------
def load_and_dedup_annotations(csv_path):
    """Read Manual_Annotations CSV; deduplicate by (start_time, stop_time).
    Returns sorted DataFrame with unique segments."""
    df = pd.read_csv(csv_path)
    # Deduplicate — same artifact often annotated on multiple channels
    df = df.drop_duplicates(subset=['start_time', 'stop_time'])
    df = df.sort_values('start_time').reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='PhysioMotion: raw EDF → bipolar + annotations → segmented EDFs'
    )
    parser.add_argument('--subject', default='sub-1',
                        help='Subject ID (default: sub-1)')
    parser.add_argument('--run', default='run-01',
                        help='Run ID (default: run-01)')
    parser.add_argument('--edf', default=None,
                        help='Path to 59-channel raw EDF (overrides --subject/--run)')
    parser.add_argument('--annotations', default=None,
                        help='Path to Manual_Annotations CSV (overrides --subject/--run)')
    args = parser.parse_args()

    # Build paths
    prefix = f'{args.subject}_{args.run}'  # e.g. "sub-1_run-01"

    if args.edf:
        edf_path = os.path.abspath(args.edf)
        # Try to infer prefix from filename
        csv_path = args.annotations if args.annotations else None
    else:
        edf_path, csv_path = build_default_paths(args.subject, args.run)
        if args.annotations:
            csv_path = os.path.abspath(args.annotations)
        print(f'Subject: {args.subject}  |  Run: {args.run}')
        print(f'  EDF : {edf_path}')
        print(f'  CSV : {csv_path}')

    # Validate
    if not os.path.exists(edf_path):
        sys.exit(f'ERROR: EDF not found: {edf_path}')
    if not csv_path or not os.path.exists(csv_path):
        sys.exit(f'ERROR: CSV not found: {csv_path}')

    DATA_RAW = os.path.join(PROJECT_ROOT, 'data')
    SEG_RESULT = os.path.join(PROJECT_ROOT, 'seg_result', args.subject, args.run)
    os.makedirs(SEG_RESULT, exist_ok=True)
    FIF_PATH = os.path.join(SEG_RESULT, 'annotated.fif')

    # ---- Step 1: Load raw EDF --------------------------------------------
    print('=' * 60)
    print('Step 1: Load raw EDF')
    print(f'  {edf_path}')
    raw = read_raw_edf(edf_path, preload=True, verbose='ERROR')
    sfreq = raw.info['sfreq']
    print(f'  Channels : {len(raw.ch_names)}')
    print(f'  Sampling : {sfreq} Hz')
    print(f'  Duration : {raw.times[-1]:.1f} s')

    # ---- Step 2: Compute bipolar -----------------------------------------
    print('\n' + '=' * 60)
    print('Step 2: Compute bipolar derivations (frontal - TP7)')
    bipolar_data, labels, sfreq = compute_bipolar_full(raw)
    print(f'  Bipolar channels: {len(labels)}')
    for i, label in enumerate(labels):
        d = bipolar_data[i] * 1e6
        print(f'    {label:30s}  DC={d.mean():+.1f} uV  '
              f'AC=[{d.min():.0f}, {d.max():.0f}] uV')

    # Create MNE Raw for bipolar data
    info = mne.create_info(ch_names=labels, sfreq=sfreq, ch_types='eeg')
    raw_bipolar = mne.io.RawArray(bipolar_data, info, verbose='ERROR')

    # ---- Step 3: Load & dedup annotations --------------------------------
    print('\n' + '=' * 60)
    print('Step 3: Load & deduplicate annotations')
    print(f'  {csv_path}')
    df = load_and_dedup_annotations(csv_path)
    print(f'  Total deduplicated segments: {len(df)}')
    print(f'  Artifact types: {df["label"].nunique()}')
    for atype in sorted(df['label'].unique()):
        count = len(df[df['label'] == atype])
        dur = df[df['label'] == atype]['duration_sec'].sum() \
            if 'duration_sec' in df.columns else \
            (df[df['label'] == atype]['stop_time'] -
             df[df['label'] == atype]['start_time']).sum()
        print(f'    {atype:<25s}  {count:3d} segments  {dur:7.1f}s total')

    # ---- Step 4: Create MNE Annotations & save FIF -----------------------
    print('\n' + '=' * 60)
    print('Step 4: Create MNE Annotations & save FIF')

    onsets, durations, descriptions = [], [], []
    for _, row in df.iterrows():
        onsets.append(row['start_time'])
        durations.append(row['stop_time'] - row['start_time'])
        descriptions.append(row['label'])

    annot = mne.Annotations(onset=onsets, duration=durations,
                            description=descriptions)
    raw_bipolar.set_annotations(annot)
    raw_bipolar.save(FIF_PATH, overwrite=True, verbose='ERROR')
    N = len(annot)
    print(f'  Annotations: {N}')
    print(f'  Saved → {os.path.basename(FIF_PATH)}')

    # ---- Step 5: Split into individual EDFs → data/ ----------------------
    print('\n' + '=' * 60)
    print('Step 5: Split bipolar EDFs → data/')

    if not os.path.exists(DATA_RAW):
        os.makedirs(DATA_RAW, exist_ok=True)

    # Don't clear data/ — allow multiple subjects/runs to accumulate
    saved_count = 0
    for i, ann in enumerate(annot):
        label = str(ann['description'])
        tmin = max(ann['onset'], 0)
        tmax = min(ann['onset'] + ann['duration'], raw_bipolar.times[-1])
        crop = raw_bipolar.copy().crop(tmin=tmin, tmax=tmax)
        # Add trial index for uniqueness within same label
        base = f'{prefix}_{label}'
        existing = [f for f in os.listdir(DATA_RAW)
                    if f.startswith(base) and f.endswith('.edf')]
        if existing:
            fname = f'{base}_{len(existing)+1}.edf'
        else:
            fname = f'{base}.edf'
        fpath = os.path.join(DATA_RAW, fname)
        mne.export.export_raw(fpath, crop, fmt='edf', overwrite=True,
                              verbose='ERROR')
        saved_count += 1
        print(f'  [{i+1:3d}/{N}] {fname}  ({tmax-tmin:.1f}s)')

    print(f'\nsegmentation done! {saved_count} segments → data/ + '
          f'{os.path.basename(FIF_PATH)}')


if __name__ == '__main__':
    main()
