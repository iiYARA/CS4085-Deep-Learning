# DrawNet

A small CNN that recognizes ten hand-drawn objects. Draw once and see how three model versions classify the exact same 28 × 28 image.

**[Open DrawNet in Google Colab](https://colab.research.google.com/github/iiYARA/CS4085-Deep-Learning/blob/main/Project/DrawNet/DrawNet.ipynb)** · [Experiment review](REPORT.md) · [Measured results](trained_results/results.csv)

## Try the canvas, no training

On an iPad or computer, open the Colab link, connect to a runtime, scroll to **13 Interactive drawing demo** and run **both code cells** there, in order. A fresh session downloads only the small saved models and their measurement files. You do not need to download the dataset or run the rest of the notebook. If you already trained the models in that session, the canvas uses that run instead.

Keep **Free draw**, pick a class from the menu, or press **Suggest one**. Draw with a finger, pen or mouse. Lift the pen or press **Predict** to see the three guesses. The prompt is never sent to the models. Compare the **model input** preview with your drawing and use **Undo stroke** or **Clear canvas** to try again.

![A house drawn on the real canvas, with the model input, three predictions and measured test results](previews/demo.png)

The ten classes are tree, cup, bicycle, apple, cat, car, house, fish, flower and umbrella. There is no “unknown” class. Percentages next to a guess are scores for that sketch. The accuracy below a card is measured on labelled test images.

## The experiment

We sampled 3,000 unique nonblank sketches per class from the official [Google Quick, Draw! bitmap dataset](https://github.com/googlecreativelab/quickdraw-dataset). After excluding exact duplicates across classes, we made a stratified 70/15/15 split (21,000 training, 4,500 validation, 4,500 test) with seed 42. M0 and M1 started from the same weights, used the same data order and trained for 15 epochs. Checkpoints were selected by validation loss. M2 was converted from M1 using training images for calibration, without retraining.

| Version | What changes | Test accuracy | Macro F1 | Model size (KiB) | Median CPU invoke (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| M0 baseline | Small two-block CNN | 72.27% | 0.723 | 23.06 | 0.0281 |
| M1 augmented | Same CNN, training-only rotation and translation | 65.64% | 0.648 | 23.06 | 0.0283 |
| M2 INT8 | M1 with full integer post-training quantization | 65.71% | 0.650 | 9.82 | 0.0620 |

M0 performed best on original test sketches. On a **separate, rotated and shifted copy of the validation set**, M1 scored 64.20% versus 48.24% for M0. This suggests a trade-off: augmentation helped on that specific transformation but reduced clean accuracy in this run. M2 was 57.41% smaller than M1 and slower on the measured CPU. Neither original hypothesis met its target. These are one-seed results, not guarantees for new users or devices.

![Comparison of test accuracy, macro F1, file size and CPU timing](previews/model_comparison.png)

## Run the experiment

In Colab choose **Runtime > Run all**. In section 1, set `QUICK_RUN = True` for a 300-per-class, two-epoch pipeline check. Leave it false for the full experiment. `RUN_ABLATION` enables four extra validation-only training runs. For the packaged experiment the optional four were disabled; see [what was tested](REPORT.md). `USE_DRIVE = True` keeps the results in your own Drive.

Ten official bitmap files (about 1 GB total) are downloaded once and validated before reuse. Every run gets a fresh `quick-*` or `full-*` directory under `DrawNet_results/`. The last cell exports the models, figures, predictions, split indices and metrics in a ZIP, excluding the raw dataset.

## Run on your computer

With Python 3.12, open a terminal in `Project/DrawNet`. Use a virtual environment. For the **demo only**:

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-demo.txt
python app.py
```

Open the local URL printed in the terminal. `app.py` uses the packaged models without training or contacting a service. To use a different run, pass `--results-dir PATH` with its three TFLite files, classes.json, config.json and results.csv.

For training, install `requirements.txt`, then run `python drawnet.py` or open `DrawNet.ipynb` in a Jupyter environment. The command runs the same notebook code. `python drawnet.py --quick` checks the pipeline; `python drawnet.py --no-ablation` runs the primary experiment without the four extra training runs. If you already have the official bitmaps, set `DRAWNET_DATA_DIR` to their folder.

Drawings: Google Quick, Draw!, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Research sources and AI assistance are disclosed in the notebook.
