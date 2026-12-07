## Experiment 001 – Baseline Onset Detection

**Date:** 7 December 2026

**Objective:** Evaluate the accuracy of the initial DSP-based onset detection pipeline against a synthetic audio recording with known ground-truth timing.

**Methodology:**

- Audio duration: 15 seconds
- Ground-truth tempo: 120 BPM
- Sample rate: 44,100 Hz
- Hop length: 256 samples
- Expected onsets: 29
- Onset matching tolerance: 50 ms

**Results:**

| Metric | Result |
|---|---|
| Precision | 1.0000 |
| Recall | 1.0000 |
| F1 score | 1.0000 |
| Mean signed error | +3.85 ms |
| Mean absolute error | 3.85 ms |
| Maximum absolute error | 6.67 ms |
| Standard deviation | 1.66 ms |

**Conclusion:**

The initial onset detection implementation successfully identified all expected musical events without false positive detections under controlled experimental conditions. The mean absolute timing error of 3.85 ms demonstrates promising temporal accuracy and establishes an initial baseline for subsequent synchronisation experiments.

**Limitations:**

The experiment utilised a synthetic metronome recording with consistent tempo, uniform transients and minimal background noise. Further experiments are required to evaluate performance across different instruments, rhythmic complexities, tempos and recording conditions.

**Next steps:**

Implement automated regression tests and develop a multi-track synchronisation analysis module capable of measuring relative timing differences between independent audio recordings.