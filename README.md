# Real-Time EEG Filter

A multi-device EEG artifact processing and real-time filter analysis pipeline, supporting ND8 (custom 8-channel), PhysioMotion (59-channel), and NeuroScan Curry8 systems.

## Project Structure

```
real_time_filter/
├── artefact/                     # EEG artifact processing pipelines
│   ├── ND8/                      # ND8 custom 8-channel device
│   │   ├── segmentation.py       # BDF → annotation pairing → raw EDF split
│   │   ├── filter.py             # IIR notch (50Hz) + bandpass (0.3–35Hz)
│   │   ├── visualization.py      # Time-domain + PSD plots per artifact
│   │   └── recording1/           # Session data (auto-detected)
│   │
│   └── PhysioMotion/             # PhysioMotion_Artifact dataset (ds006386)
│       ├── segmentation.py       # 59-ch raw → 8 bipolar (frontal − TP7) + annotations
│       ├── filter.py             # IIR filter per segment (same design as ND8)
│       ├── visualization.py      # Per-artifact time + PSD + cross-subject comparison
│       ├── compare_single.py     # Cross-subject comparison per artifact type
│       └── check_missing.py      # Check which EDFs are missing figures
│
└── filter/                       # Filter analysis & cross-device comparison
    ├── IIR_filter/               # Real-time IIR filter frequency response analysis
    │   ├── Program.cs            # C# (.NET 8) — impulse → IOnlineFilter.Process() → FFT
    │   ├── plot.py               # Python — plot measured vs ideal frequency responses
    │   └── IIRFilterDemo.csproj  # .NET project (NWaves 0.9.6)
    │
    └── compare/                  # ND8 vs NeuroScan Curry8 cross-device comparison
        ├── filter_data.py        # Load & filter both devices with same pipeline
        ├── align_data.py         # Cross-correlation time alignment
        ├── compute_mse.py        # MSE computation + overlay plots
        └── visualize_aligned.py  # Segmented aligned comparison figures
```

## Pipelines

### ND8 — Custom 8-Channel EEG

```
segmentation.py           filter.py              visualization.py
  ↓                        ↓                      ↓
BDF load          →    IIR filter:          Time-domain plots
Label pairing     →    Notch 50Hz (Q=30)    PSD (Welch)
Annotations       →    BP 0.3–35Hz          Comparison overlays
Split raw EDFs    →    Split filtered EDFs  Per-artifact figures
```

**Usage:**
```bash
cd artefact/ND8
python segmentation.py              # auto-detect session
python filter.py
python visualization.py
```

### PhysioMotion — 59-Channel Dataset (ds006386)

```
segmentation.py           filter.py              visualization.py
  ↓                        ↓                      ↓
Raw 59-ch EDF      →    IIR filter per      Time-domain plots
Bipolar derivation →    segment (same        PSD (Welch)
(frontal − TP7)    →    design as ND8)      Cross-subject
Manual annotations →                         comparison
Split bipolar EDFs →
```

**Usage:**
```bash
conda activate eeg
cd artefact/PhysioMotion
python segmentation.py --subject sub-1 --run run-01
python filter.py --subject sub-1 --run run-01
python visualization.py
```

### IIR Filter Analysis (C# + Python)

Compares real-time IIR filter frequency responses (via impulse → `IOnlineFilter.Process()` → FFT) against ideal analog prototypes:

| Filter | Orders | Notes |
|--------|--------|-------|
| Butterworth HP (0.3 Hz) | N=1–4 | N=4 unstable in single-precision direct-form IIR |
| Bessel HP (0.3 Hz) | N=1–3 | |
| DC Removal (pole=0.998) | — | |

**Usage:**
```bash
# C# — generate filter_data.csv
cd filter/IIR_filter
dotnet run -c Release

# Python — plot frequency responses
python plot.py
```

### ND8 vs Curry8 Comparison

Aligns simultaneous ND8 + NeuroScan Curry8 recordings via cross-correlation, computes MSE per segment, and generates overlay comparison figures.

**Pipeline:** `filter_data.py` → `align_data.py` → `visualize_aligned.py` → `compute_mse.py`

```bash
conda activate eeg
cd filter/compare
python filter_data.py
python align_data.py
python visualize_aligned.py
python compute_mse.py
```

## Dependencies

### Python
| Package | Purpose |
|---------|---------|
| `mne` | EEG data I/O, PSD computation, annotations |
| `scipy` | Signal processing (`iirnotch`, `butter`, `lfilter`, `correlate`, `welch`) |
| `numpy` | Numerical arrays |
| `matplotlib` | Visualization |
| `edfio` | BDF file reading (24-bit) |
| `openpyxl` | Experiment log parsing (.xlsx) |
| `pandas` | CSV annotations |

### C# (.NET 8)
| Package | Purpose |
|---------|---------|
| `HG.NWaves` 0.9.6 | Real-time IIR filter implementation |

## Filter Design

All pipelines use the same IIR filter cascade:

| Stage | Type | Parameters |
|-------|------|------------|
| Highpass | Butterworth 2nd-order | fc = 0.3 Hz |
| Lowpass | Butterworth (2nd or 3rd-order) | fc = 35 Hz |
| Notch | IIR notch (Q=30) | 50 Hz |

- **Artefact pipelines (ND8 & PhysioMotion):** 2nd-order LP
- **Cross-device comparison (compare):** 3rd-order LP on Curry8
- All filters use **causal `lfilter`** (forward-only, for real-time feasibility)
- Sampling rate: 250 Hz (ND8) / 256 Hz (Curry8)
- IIR_filter C# project analyzes HP 0.3 Hz stability for real-time single-precision direct-form IIR

## Key Design Decisions

- **Real-time feasibility:** Causal IIR (`lfilter`, not `filtfilt`) — same filter code path usable in real-time systems. C# IIR analysis verifies single-precision direct-form IIR behavior via NWaves.
- **Bipolar derivations (PhysioMotion):** 8 frontal electrodes referenced to TP7 to suppress common far-field noise, matching ND8's 8-channel layout.
- **No silent overwrites:** `segmentation.py` clears `data/` on re-run; `filter.py` skips already-filtered files; `visualization.py` skips existing figures.
