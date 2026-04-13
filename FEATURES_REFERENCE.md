# Feature Extraction Quick Reference

## ✅ Implemented in main.py (Part 2)

**Location:** Lines 87-171 of `main.py`  
**Status:** Complete and tested

### Feature Categories and Count

| Category | Feature Name | Description | Count |
|----------|-------------|-------------|-------|
| **Time Domain** | Mean | Average amplitude | 1 |
| | Std Dev | Signal variability | 1 |
| | Max | Peak value | 1 |
| | Min | Minimum value | 1 |
| | Median | Middle value | 1 |
| | Q25 | 25th percentile | 1 |
| | Q75 | 75th percentile | 1 |
| | Peak-to-Peak | Max - Min range | 1 |
| **Subtotal** | | | **8** |
| **Frequency - Absolute Power** | Delta Power | 0.5-4 Hz band power | 1 |
| | Theta Power | 4-8 Hz band power | 1 |
| | Alpha Power | 8-13 Hz band power | 1 |
| | Beta Power | 13-30 Hz band power | 1 |
| **Frequency - Relative Power** | Delta Relative | Normalized delta | 1 |
| | Theta Relative | Normalized theta | 1 |
| | Alpha Relative | Normalized alpha | 1 |
| | Beta Relative | Normalized beta | 1 |
| **Frequency - Ratios** | Alpha/Theta | Relaxation indicator | 1 |
| | Beta/Delta | Alertness indicator | 1 |
| **Frequency - Advanced** | SEF-95 | Spectral edge freq | 1 |
| | Spectral Entropy | Signal complexity | 1 |
| **Subtotal** | | | **12** |
| **TOTAL** | | | **20** |

## EEG Band Interpretations

- **Delta (0.5-4 Hz)**: Deep sleep, unconscious
- **Theta (4-8 Hz)**: Drowsiness, meditation, creativity
- **Alpha (8-13 Hz)**: Relaxed wakefulness (eyes closed)
- **Beta (13-30 Hz)**: Active thinking, focus, concentration

## Why These Features Work for BCI Classification

1. **Relax State**: Higher alpha power (relaxed wakefulness)
2. **Focus State**: Higher beta power (active concentration)
3. **Blink State**: Sharp time-domain changes (high peak-to-peak)

## Code Implementation

All features are stored in `current_feature` array by concatenating:
```python
current_feature = np.concatenate([time_features, freq_features])
```

This creates a feature vector of shape (20,) for each EEG segment.

## Verification

To verify the implementation is working:
```bash
cd /mnt/c/Users/user/Desktop/BCI_example_code
python main.py
```

Expected output:
- Loads 3 subjects with 720 segments each
- Overall accuracy: ~73.8%
- Generates `bci_results_raw_data.png`

## Code Snippet (from main.py)

```python
# Lines 14-15: Imports
from scipy import signal
from scipy.fft import fft, fftfreq

# Lines 101-105: FFT Implementation
N = len(seg)
yf = fft(seg)
xf = fftfreq(N, 1/Config.SAMPLING_RATE)[:N//2]
power_spectrum = 2.0/N * np.abs(yf[:N//2])

# Lines 170: Feature Concatenation
current_feature = np.concatenate([time_features, freq_features])
```
