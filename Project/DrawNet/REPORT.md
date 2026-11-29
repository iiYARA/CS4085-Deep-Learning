# DrawNet experiment and implementation review

This revision integrates the improved notebook, stroke-based canvas, validation ablations, learning curves, per-class F1 and confusion matrices. The 98.4% in the supplied design screenshot came from a test harness that generated sketches and used stand-in classifiers. It is not a result for Quick, Draw!. The screenshots and comparison chart in this repository were regenerated with the packaged TFLite models and their actual measurements.

## What the measurements support

| Question | Evidence from this run | Interpretation |
| --- | --- | --- |
| Did augmentation improve clean accuracy by at least one percentage point? | M0 correctly classified 3,252 / 4,500, M1 classified 2,954 / 4,500. | No. M1 lost 6.62 percentage points. |
| Did training with rotation and translation help on changed sketches? | On the same 4,500 validation drawings after fixed-seed rotation and translation, accuracy was 48.24% for M0 and 64.20% for M1. On unmodified validation images it was 71.67% and 65.69%, respectively. | M1 did better on this specific stress test. It does not establish better user-drawing accuracy. |
| Did INT8 meet the 60% size-reduction target and retain half of a positive M1 gain? | The file went from 23,612 to 10,056 bytes, a 57.41% reduction. M2 correctly classified 2,957 / 4,500, three more than M1. | No. The size threshold was missed and M1 had no positive gain over M0. Near-equal accuracy is useful but is not evidence of a quantization accuracy gain. |
| Did the smaller model respond faster? | M1 median 0.0283 ms; M2 median 0.0620 ms on this CPU. | No on this setup. These measure interpreter invocation, not drawing-to-screen latency or performance on an iPad. |

[Results CSV](trained_results/results.csv) · [Validation comparison](trained_results/ablation_validation.csv) · [Hypotheses](trained_results/hypotheses.json) · [Learning curves](previews/learning_curves.png) · [Confusion matrices](previews/confusion_matrices.png)

## What was verified

- Downloaded the ten official 28 × 28 bitmap class files. The full primary experiment used 30,000 nonblank, globally deduplicated drawings, the fixed stratified split and 15 epochs per trained model. The optional A1–A4 runs were disabled for these packaged models. Environment, settings, class counts and training histories are under `trained_results/`.
- Ran real TensorFlow training, float TFLite conversion, training-only INT8 calibration and prediction on CPU. The notebook checks float-export parity against Keras and checks that M2 has INT8 input/output and no floating-point tensors. Benchmarks used one interpreter thread, batch size 1, 30 warm-ups and 300 timed invocations.
- Reloaded the exported artifacts, independently rebuilt the test split from the official bitmaps and reproduced all three accuracy and macro F1 values. A separate **short real-data run** exercised all four optional ablations plus all plotting and export code. Its performance numbers are not published as research results.
- Exercised the local browser canvas with the real inference backend: free drawing, explicit class choices, random suggestions, three top-three lists, rendered input, Predict, Undo, Clear, and touch input at a 390-pixel viewport. Verified that choosing the prompt does not transmit a class label or change model scores. The local and embedded notebook versions use identical drawing code and canvas markup. A signed-in hosted Colab session and native Safari on a physical iPad were not tested.
- Replaced the synthetic preview with a real house sketch. When models disagree or top scores tie, the screen makes that visible. A single live sketch illustrates behavior and is not an accuracy test.

## Limits and next test

Only one training seed was used. Exact deduplication cannot rule out near-duplicates or drawings from the same person across splits. The test set was already used in the previous project version: this run checks the fixed experiment and is not independent confirmation on new data. For stronger evidence, preselect training seeds and collect a separate set of labelled volunteer sketches before changing the model or preprocessing. Benchmark on the target device before making speed claims.

[Prior packaged experiment at its original commit](https://github.com/iiYARA/CS4085-Deep-Learning/tree/e66b0e078b83a21e16f27df077c2a74799d24b46/Project/DrawNet/trained_results). Its accuracy and macro F1 were also reproduced before integrating the new version. The new canvas and analyses are improvements to the project, not a claim that test accuracy increased.

## Repeat the checks

From this directory, with training dependencies installed:

```sh
python -m unittest discover -s tests -v
python tests/verify_packaged.py --data-dir DrawNet_results/data
```

For the optional browser test, install Playwright and Chromium (`python -m pip install playwright`, then `python -m playwright install chromium`). Run `python tests/browser_check.py`. To use an existing Chromium binary or save fresh screenshots, pass `--chromium PATH` or `--screenshots DIRECTORY`. The browser check launches its own local server and closes it afterward.
