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

**Date:** 9 December 2026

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


## Experiment 003 – Initial Supervised Machine Learning Classification

**Date:** 14 December 2026

**Objective:** Evaluate the effectiveness of supervised machine learning algorithms in classifying seven distinct musical timing behaviours and compare their performance against a conventional rule-based classifier.

**Methodology:**

- Total dataset: 7,000 synthetic performances
- Training dataset: 5,600 performances
- Testing dataset: 1,400 performances
- Classification categories: 7
- Numerical features: 15
- Validation method: Five-fold stratified cross-validation
- Random seed: 42

**Cross-validation results:**

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Support Vector Machine | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 |
| Decision Tree | 1.0000 | 1.0000 |
| Neural Network | 1.0000 | 1.0000 |
| Logistic Regression | 0.9996 | 0.9996 |
| Rule-Based Classifier | 0.9695 | 0.9691 |
| Dummy Classifier | 0.1429 | 0.0357 |

**Held-out test results:**

- Selected model: Support Vector Machine
- Accuracy: 1.0000
- Macro F1: 1.0000
- Correct classifications: 1,400/1,400
- Rule-based macro F1: 0.9674
- Improvement over rule-based classification: 3.26 percentage points

**Conclusion:**

The initial experiment demonstrated that supervised machine learning could successfully distinguish the seven synthetic timing behaviours. Four machine learning algorithms achieved perfect cross-validation performance. The selected Support Vector Machine correctly classified every held-out test sample and outperformed the conventional rule-based classifier.

**Limitations:**

The perfect classification results suggest that the synthetic classes are highly separable. Both training and testing data were generated using the same methodology, limiting conclusions regarding generalisation. Furthermore, features were extracted directly from synthetic timestamps rather than audio-derived onset detections.

**Next steps:**

Evaluate the trained model using independently generated audio recordings, introduce instrumental variation and background noise, and investigate classification performance under more challenging experimental conditions.


## Experiment 004 – End-to-End Synthetic Audio Classification

**Date:** 15 December 2026

**Objective:** Evaluate whether the trained Support Vector Machine maintains classification accuracy when processing audio-derived synchronisation features rather than directly generated timestamps.

**Methodology:**

- Validation performances: 140
- Performances per class: 20
- Audio signals generated: 280
- Sample rate: 44,100 Hz
- Reference transient frequency: 1,000 Hz
- Target transient frequency: 500 Hz
- Random seed: 123
- Model retraining: None

**Results:**

| Metric | Result |
|---|---|
| Accuracy | 1.0000 |
| Macro F1 | 1.0000 |
| Correct classifications | 140/140 |
| Processing failures | 0 |
| Rule-based macro F1 | 0.9637 |
| ML improvement | 3.63 percentage points |

**Conclusion:**

The trained Support Vector Machine maintained perfect classification accuracy when processing synthetic audio signals through the complete TEMPO analysis pipeline. This demonstrates that the initial audio-processing and feature extraction components can preserve sufficient timing information for successful classification under controlled conditions.

**Limitations:**

Although the validation performances were generated using a different random seed, they followed the same underlying generation methodology as the training dataset. The audio consisted of simplified synthetic transients without realistic instrumental attack characteristics, background noise or complex rhythmic structures.

**Next steps:**

Conduct robustness experiments incorporating background noise, amplitude variation and different instrumental attack characteristics. Investigate the limitations of onset detection and classification under increasingly realistic recording conditions.


## Experiment 005 – Audio Robustness Evaluation

**Date:** 15 December 2026

**Objective:** Investigate the robustness of the trained Support Vector Machine when exposed to increasingly challenging synthetic audio conditions.

**Methodology:**

- Unique synthetic performances: 140
- Experimental conditions: 4
- Total performance evaluations: 560
- Audio signals processed: 1,120
- Random seed: 456
- Model retraining: None
- Background noise levels: 15 dB and 10 dB SNR
- Variable attack duration: 5–35 ms
- Variable decay time constant: 30–120 ms
- Variable amplitude: 0.3–1.0

**Results:**

| Condition | Accuracy | ML Macro F1 | Rule-Based Macro F1 |
|---|---|---|---|
| Clean | 0.9643 | 0.9641 | 0.8316 |
| Background noise | 0.9000 | 0.9011 | 0.7383 |
| Variable attack | 0.1357 | 0.0348 | 0.0357 |
| Combined | 0.1500 | 0.0478 | 0.0357 |

**Conclusion:**

The machine learning classifier demonstrated reasonable robustness against background noise, outperforming the rule-based classifier by 16.28 percentage points in macro F1. However, both classification approaches exhibited substantial performance degradation when exposed to variable instrumental characteristics.

The shared reduction in performance suggests that limitations within the audio-processing or feature extraction pipeline may be contributing to inaccurate classification.

**Limitations:**

The variable-attack condition simultaneously introduced variations in attack, decay and amplitude. Further controlled experimentation is required to determine the individual influence of each parameter. The generated audio remains synthetic and does not fully represent authentic instrumental recordings.

**Next steps:**

Investigate detected onset counts, classification distributions and synchronisation feature values to identify the underlying cause of performance degradation. Subsequently evaluate improvements to onset detection and audio preprocessing before retraining the machine learning model.


## Experiment 006 – Onset Detection Isolation and Synthetic Audio Artefacts

**Date:** 15 December 2026

**Objective:** Identify the audio characteristics responsible for onset detection inaccuracies observed during the robustness evaluation.

**Methodology:**

- Experimental conditions: 6
- Audio evaluations: 120
- Expected onsets per recording: 29
- Sample rate: 44,100 Hz
- Hop length: 256 samples
- Matching tolerance: 50 ms
- Frequencies: 500 Hz and 1,000 Hz
- Smooth-ending fade duration: 20 ms

**Results:**

| Condition | False Positives | False Negatives | F1 Score | Timing MAE (ms) |
|---|---:|---:|---:|---:|
| Clean | 29.00 | 0 | 0.6667 | 4.6493 |
| Attack only | 32.05 | 0 | 0.6444 | 6.8212 |
| Decay only | 27.70 | 0 | 0.6768 | 5.3143 |
| Amplitude only | 29.00 | 0 | 0.6667 | 4.9696 |
| Smooth ending | 0.00 | 0 | 1.0000 | 4.6493 |
| All variations | 28.15 | 0 | 0.6736 | 7.5205 |

**Conclusion:**

All experimental conditions achieved perfect recall, demonstrating that genuine onsets were successfully detected. However, substantial numbers of false positive detections occurred when synthetic notes terminated abruptly.

Applying a 20 ms fade-out eliminated all false positives in the controlled smooth-ending condition and increased the onset detection F1 score from 0.6667 to 1.0000 without adversely affecting timing accuracy.

These findings suggest that artificial signal discontinuities introduced during synthetic audio generation contributed substantially to the previously observed onset detection inaccuracies.

**Limitations:**

The smooth-ending condition did not simultaneously incorporate variable attack, decay, amplitude or background noise. Additionally, deterministic conditions contained repeated measurements rather than independent recordings.

**Next steps:**

Extend the isolation experiment to incorporate smooth note endings alongside variable instrumental characteristics. Repeat the robustness evaluation using corrected synthetic audio generation whilst retaining the original trained classifier and onset detection implementation.