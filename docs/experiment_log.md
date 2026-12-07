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


## Experiment 002 – Fixed-Offset Synchronisation Analysis

**Date:** 7 December 2026

**Objective:** Evaluate the accuracy of the initial synchronisation engine when measuring known temporal offsets between independent audio recordings.

**Methodology:**

- Sample rate: 44,100 Hz
- Recording duration: 15 seconds
- Tempo: 120 BPM
- Hop length: 256 samples
- Matching tolerance: 150 ms
- Matching algorithm: One-to-one greedy nearest-neighbour matching
- Number of experimental conditions: 9
- Ground-truth offset range: −100 ms to +100 ms

**Results:**

| Metric | Result |
|---|---|
| Mean absolute offset estimation error | 0.22 ms |
| Maximum offset estimation error | 0.38 ms |
| Maximum observed jitter | 2.86 ms |
| Reference event match rate | 100% |
| Early/late classification accuracy | 100% |

**Conclusion:**

The synchronisation engine successfully identified relative timing differences across all nine controlled experimental conditions. The mean absolute offset estimation error of approximately 0.22 ms exceeded the initial accuracy objective of 10 ms. All reference events were successfully matched, establishing a promising statistical baseline for subsequent machine learning development.

**Limitations:**

The recordings consisted of identical synthetic transients with constant timing offsets. Consequently, systematic onset detection errors may cancel out during relative timing calculations. The results cannot yet be generalised to authentic musical performances involving different instrumental characteristics, rhythmic subdivisions, recording latency or expressive timing variations.

**Next steps:**

Evaluate variable timing offsets, implement automated synchronisation tests and extend the synthetic dataset to represent more complex performance conditions.