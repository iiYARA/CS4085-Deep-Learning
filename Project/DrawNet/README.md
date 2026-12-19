# DrawNet

**Improving Geometric Robustness in a Tiny CNN for Hand-Drawn Sketch Recognition**

CS4085 Deep Learning, Effat University | Yara Mohammad, Lama Alturki, Amal Shuaileh

A 5,130-parameter CNN recognizes ten categories of hand-drawn sketches from Google's [Quick, Draw! bitmap dataset](https://github.com/googlecreativelab/quickdraw-dataset).

[Original video demo](https://youtu.be/NR3sY8-cjRU) | [Original project and interactive demo (archived commit)](https://github.com/iiYARA/CS4085-Deep-Learning/tree/939cb1a44bf3ee570935c6e37e45cc133dfe6fdd/Project/DrawNet)

## Conference revision: executed notebooks

The three notebooks below contain the team's retained Colab outputs. The summaries are cumulative because the runs share a Google Drive results folder. Seed 42 shows the first 6 of 18 training runs, seed 123 shows 12 of 18, and seed 2026 shows all 18. Use the final three-seed table for the paper.

| Training seed | Executed notebook | Open in Colab |
| --- | --- | --- |
| 42 | [View code and outputs](DrawNet_seed_42.ipynb) | [Colab](https://colab.research.google.com/github/iiYARA/CS4085-Deep-Learning/blob/main/Project/DrawNet/DrawNet_seed_42.ipynb) |
| 123 | [View code and outputs](DrawNet_seed_123.ipynb) | [Colab](https://colab.research.google.com/github/iiYARA/CS4085-Deep-Learning/blob/main/Project/DrawNet/DrawNet_seed_123.ipynb) |
| 2026 | [View code and outputs](DrawNet_seed_2026.ipynb) | [Colab](https://colab.research.google.com/github/iiYARA/CS4085-Deep-Learning/blob/main/Project/DrawNet/DrawNet_seed_2026.ipynb) |

[Combine results](DrawNet_Combine_Results.ipynb) | [All-seeds runner](DrawNet_All_Seeds.ipynb) (reproducibility code; the executed evidence is in the three notebooks above).

## Results

The following are means and sample standard deviations over training seeds 42, 123 and 2026. Metrics are percentages. M2 is the full INT8 version of M1.

| Epochs | Model | Clean accuracy | Transformed accuracy | Macro F1 (clean) | Cat F1 (clean) | INT8 clean accuracy |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 15 | M0 | 72.71 ± 0.40 | 51.58 ± 2.11 | 72.69 ± 0.46 | 62.69 ± 4.21 | 72.70 ± 0.53 |
| 15 | M1 | 65.41 ± 0.63 | 65.26 ± 0.74 | 64.84 ± 0.97 | 43.81 ± 8.33 | 65.53 ± 0.80 |
| 30 | M0 | 78.96 ± 1.51 | 55.95 ± 3.35 | 78.95 ± 1.50 | 72.72 ± 5.38 | 79.04 ± 1.32 |
| 30 | M1 | 73.27 ± 0.63 | 73.96 ± 0.83 | 73.32 ± 0.64 | 65.73 ± 1.79 | 72.81 ± 0.96 |
| 60 | M0 | 84.41 ± 0.78 | 57.25 ± 4.46 | 84.40 ± 0.84 | 78.35 ± 2.99 | 84.18 ± 1.01 |
| 60 | M1 | 80.49 ± 0.79 | 79.77 ± 1.53 | 80.50 ± 0.74 | 73.25 ± 2.61 | 80.07 ± 0.80 |

At 60 epochs, augmentation improved transformed test accuracy by 22.52 percentage points and reduced clean accuracy by 3.92 percentage points. M2 achieved 79.58 ± 1.52% transformed test accuracy. Clean cat F1 declined with augmentation, but the gap narrowed with longer training. FP32 models occupy 23,824 bytes and full INT8 models occupy 10,416 bytes (56.28% smaller). No speed-up was observed. TensorFlow 2.22.0 and Keras 3.15.1 were used for the new experiments.

![Accuracy and clean cat F1 across the training budgets](results/accuracy_and_cat_f1.png)

- [All 36 evaluation rows from 18 training runs](results/all_run_metrics.csv)
- [All 18 paired runs](results/paired_run_metrics.csv)
- [Conference summary table](results/conference_table.csv)
- [Paired means and sample SD](results/paired_mean_std.csv)
- [All models, including both INT8 variants](results/all_models_mean_std.csv)
- [Per-seed robustness trade-off](results/robustness_tradeoff_per_seed.csv)
- [Seed 42 observed CPU latency](results/seed42_latency.png)

## Reproduce the study

- Ten balanced categories, with 3,000 unique nonblank 28 × 28 grayscale sketches each. Data sampling and the stratified 70/15/15 split are fixed at seed 42.
- M0 and M1 use the same architecture and initial weights. M1 applies training-only rotation up to ±18 degrees and translation up to 8%.
- Run the individual notebooks in order with the same Google Drive account, or use the all-seeds runner. Both models use independent 15-, 30- and 60-epoch budgets for each training seed, with Adam (learning rate 0.001) and batch size 64.
- Pick the checkpoint by the lowest clean validation loss; evaluate the fixed clean and transformed test sets afterward. The original test split has been used in prior work and is not an external holdout.
- Full INT8 calibration uses 500 fixed training images. CPU timing uses one thread, batch size one, 30 warmups and 300 invocations.
- Choose a GPU runtime in Colab and select **Runtime > Run all**. Allow Google Drive access. The runs are saved under MyDrive/DrawNet_Conference_v1. Compatible completed runs are reused after disconnections.
- Execute the combine notebook after all training runs are present. The checked-in CSVs and plots are the measured results from the completed Colab experiments, not preset training outputs.

The original single-seed project, its saved models, and interactive demo remain accessible at the archived commit linked above. The demo video was recorded for that original prototype and is not a new 60-epoch evaluation. The conference manuscript is prepared separately for instructor review.

## AI-use disclosure

Claude and Gemini assisted with concept clarification, code troubleshooting and demo-video preparation. ChatGPT assisted with extending the training, evaluation and result-aggregation code, reviewing the literature, and revising the manuscript and poster. The notebooks retain the actual Colab execution outputs.

Dataset drawings: Google Quick, Draw!, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
