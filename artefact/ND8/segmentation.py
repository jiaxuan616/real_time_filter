"""
segmentation.py — Step1-3: BDF load → label pairing → annotations → split raw EDFs

Reads the BDF file and experiment log (.xlsx), pairs Chinese start/end markers,
creates MNE annotations, then splits into individual raw EDFs per artifact trial.
All outputs go into the session folder (e.g. recording1/).

Usage:
    python segmentation.py                          # auto-detect session
    python segmentation.py recording1                # specific session
"""
import sys; sys.stdout.reconfigure(encoding='utf-8')
import os, glob, html, shutil
from collections import defaultdict
from pathlib import Path
import edfio, mne, numpy as np, openpyxl

# ============================================================
# Chinese → English label mapping
# ============================================================
LABEL_MAP = {
    '眨眼': 'blink', '喝水': 'drink', '说话': 'speak', '咀嚼': 'chew',
    '走动': 'walk', '扭头': 'head_turn', '点头': 'nod',
    '眼动': 'eye_move',  # discard for ND8
    '眼球水平运动': 'eye_horizontal', '眼球竖直运动': 'eye_vertical',
    '眨眼+说话': 'blink_speak', '扭头+眨眼': 'head_turn_blink',
    '走动+说话': 'walk_speak', '走动+说话+眨眼': 'walk_speak_blink',
    '走动+说话+眨眼+扭头': 'walk_speak_blink_head_turn',
}

def en(label):
    """Translate Chinese label to English, keeping '+' → '_' """
    if label in LABEL_MAP:
        return LABEL_MAP[label]
    parts = [LABEL_MAP.get(p.strip(), p.strip().replace(' ', '_'))
             for p in label.split('+')]
    return '_'.join(parts)

# ============================================================
# Paths — resolve session folder
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent  # 伪迹/ND8/

if len(sys.argv) > 1:
    SESSION = sys.argv[1]
else:
    # Auto-detect: find first session-named subfolder
    sessions = sorted([
        d for d in os.listdir(SCRIPT_DIR)
        if os.path.isdir(os.path.join(SCRIPT_DIR, d))
        and not d.startswith('.') and not d.startswith('_')
        and d not in ('__pycache__',)
    ])
    if not sessions:
        raise FileNotFoundError(f'No session folder found under {SCRIPT_DIR}')
    SESSION = sessions[0]
    print(f'Auto-detected session: {SESSION}')

TARGET_DIR = os.path.join(SCRIPT_DIR, SESSION)
if not os.path.isdir(TARGET_DIR):
    raise FileNotFoundError(f'Session folder not found: {TARGET_DIR}')

BDF_PATH  = os.path.join(TARGET_DIR, 'data.edf')
FIF_PATH  = os.path.join(TARGET_DIR, 'annotated.fif')
DATA_RAW  = os.path.join(TARGET_DIR, 'data')

log_files = glob.glob(os.path.join(TARGET_DIR, '*.xlsx'))
LOG_PATH  = log_files[0] if log_files else None

os.makedirs(DATA_RAW, exist_ok=True)

print(f'segmentation: {SESSION}  ({TARGET_DIR})')

# ============================================================
# 1. BDF load
# ============================================================
print('\n' + '='*60)
print('Step 1: BDF load')
bdf = edfio.read_bdf(BDF_PATH)
sigs_250 = [s for s in bdf.signals if s.sampling_frequency == 250.0]
ch_names = [s.label for s in sigs_250]
data_uv = np.array([s.data for s in sigs_250])
sfreq, n_samp = 250.0, data_uv.shape[1]

info = mne.create_info(ch_names, sfreq, ch_types='eeg')
raw = mne.io.RawArray(data_uv * 1e-6, info, verbose='ERROR')
print(f'  channels: {ch_names}  |  {n_samp/sfreq:.0f}s')
for i, ch in enumerate(ch_names):
    d = data_uv[i]; dac = d - d.mean()
    print(f'  {ch}: DC={d.mean():.0f} uV  AC=[{dac.min():.0f}, {dac.max():.0f}] uV')

# ============================================================
# 2. Parse log → pair → filter → English annotations
# ============================================================
print('\n' + '='*60)
print('Step 2: parse log, pair events, filter, create annotations')

wb = openpyxl.load_workbook(LOG_PATH); ws = wb['研究日志']
raw_rows = []
for r in ws.iter_rows(min_row=2, values_only=True):
    lbl = str(r[3]).strip() if r[3] else None
    ms  = int(r[4]) if r[4] else None
    if lbl and ms is not None: raw_rows.append((ms, lbl))

pairs = defaultdict(list)
cur_s, cur_b = None, None
for ms, lbl in raw_rows:
    if '结束' in lbl:
        base = lbl.replace(' - 结束', '').replace('- 结束', '')
        if cur_s is not None and cur_b == base:
            pairs[base].append((cur_s, ms)); cur_s, cur_b = None, None
    else:
        cur_s, cur_b = ms, lbl

# Filter rules (ND8-specific)
NB_DISCARD    = ['眼动']
NB_SKIP_FIRST = ['说话', '眨眼']

filtered = {}
for base, plist in pairs.items():
    if base in NB_DISCARD:
        print(f'  X discard: {en(base)}'); continue
    if base in NB_SKIP_FIRST and len(plist) >= 2:
        filtered[base] = plist[1:]; print(f'  -> {en(base)}: keep pair 2+')
    else:
        filtered[base] = plist; print(f'  OK {en(base)} ({len(plist)} pair(s))')

onsets, durations, descriptions = [], [], []
for base, plist in filtered.items():
    for i, (s_ms, e_ms) in enumerate(plist):
        onsets.append(s_ms / 1000.0)
        durations.append((e_ms - s_ms) / 1000.0)
        desc = en(base) if i == 0 else f'{en(base)}_{i+1}'
        descriptions.append(desc)
        print(f'  {desc:<30s} {onsets[-1]:8.3f}s ~ {onsets[-1]+durations[-1]:8.3f}s  ({durations[-1]:.1f}s)')

annot = mne.Annotations(onset=onsets, duration=durations, description=descriptions)
raw.set_annotations(annot)
raw.save(FIF_PATH, overwrite=True, verbose='ERROR')
N = len(annot)
print(f'\n  annotations: {N} → {os.path.basename(FIF_PATH)}')

# ============================================================
# 3. Split raw EDFs
# ============================================================
print('\n' + '='*60)
print('Step 3: split raw EDFs → data/')
shutil.rmtree(DATA_RAW, ignore_errors=True); os.makedirs(DATA_RAW)
for i, ann in enumerate(annot):
    label = str(ann['description'])
    tmin, tmax = max(ann['onset'], 0), min(ann['onset']+ann['duration'], raw.times[-1])
    crop = raw.copy().crop(tmin=tmin, tmax=tmax)
    fname = os.path.join(DATA_RAW, f'{label}.edf')
    mne.export.export_raw(fname, crop, fmt='edf', overwrite=True, verbose='ERROR')
    print(f'  [{i+1:2d}/{N}] {label}.edf  ({tmax-tmin:.1f}s)')

print(f'\nsegmentation done! {N} annotations, .fif + data/ generated')
