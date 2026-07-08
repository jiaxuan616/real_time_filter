"""Check which EDFs have generated figures and which are missing."""
import os, glob

data_filt = 'data_filtered'
fig_dir = 'figures'

# Count EDFs per subject
subjects = {}
for f in glob.glob(os.path.join(data_filt, '*.edf')):
    parts = os.path.basename(f).split('_', 2)
    subj = parts[0]
    subjects.setdefault(subj, {'edf': 0, 'figs': 0})
    subjects[subj]['edf'] += 1

# Count completed figures per subject (walk new hierarchy)
for artifact in os.listdir(fig_dir):
    ap = os.path.join(fig_dir, artifact)
    if not os.path.isdir(ap):
        continue
    for subj in os.listdir(ap):
        sp = os.path.join(ap, subj)
        if not os.path.isdir(sp):
            continue
        for run in os.listdir(sp):
            rp = os.path.join(sp, run)
            if not os.path.isdir(rp):
                continue
            for trial in os.listdir(rp):
                tp = os.path.join(rp, trial)
                if not os.path.isdir(tp):
                    continue
                has_time = os.path.exists(os.path.join(tp, 'time.png'))
                has_psd = os.path.exists(os.path.join(tp, 'psd.png'))
                if has_time and has_psd:
                    subjects.setdefault(subj, {'edf': 0, 'figs': 0})
                    subjects[subj]['figs'] += 1

# Report
header = f"{'Subject':<12} {'EDFs':>6} {'Figs':>6} {'Missing':>8}"
print(header)
print('-' * len(header))
for subj in sorted(subjects):
    s = subjects[subj]
    missing = s['edf'] - s['figs']
    print(f"{subj:<12} {s['edf']:>6} {s['figs']:>6} {missing:>8}")
total_edf = sum(s['edf'] for s in subjects.values())
total_fig = sum(s['figs'] for s in subjects.values())
print('-' * len(header))
print(f"{'TOTAL':<12} {total_edf:>6} {total_fig:>6} {total_edf-total_fig:>8}")
