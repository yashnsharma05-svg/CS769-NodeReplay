# NodeReplay: Adaptive Nodewise Replay for Federated Continual Learning

**CS769 Course Project**

## Overview

Federated continual learning involves training a shared global model across multiple clients (nodes), each holding data from a potentially different domain. As the model learns from different nodes, it can lose previously acquired general knowledge — a phenomenon known as **catastrophic forgetting**.

Replay-based methods help mitigate forgetting by mixing general-purpose examples into local training. However, a single fixed replay ratio may not be suitable for every node: different domains can require different amounts of replay.

**NodeReplay** explores an adaptive, node-specific replay allocation strategy. Instead of assigning the same replay ratio to every node throughout training, NodeReplay adjusts each node's replay ratio based on two signals:

- **Forgetting:** How much the locally trained model's loss on a general anchor dataset has increased relative to the initial model.
- **Domain improvement:** How much the locally trained model improves on its own domain validation dataset relative to the global model at the beginning of the round.

The objective is to investigate whether adaptive replay allocation can balance general knowledge retention and domain-specific learning.

## Key Features

- Federated training across four heterogeneous data nodes.
- Adaptive replay ratios maintained independently for each node.
- A discrete replay-ratio grid: `0.00`, `0.05`, `0.10`, `0.20`, `0.40`.
- Forgetting-aware and domain-improvement-aware replay control.
- Federated aggregation using Federated Averaging (FedAvg).
- Fixed-ratio baselines for comparison.
- Evaluation using general-domain loss, domain-specific loss, perplexity and replay cost.
- Experiment logging, result aggregation and visualization.

## System Architecture

The project consists of four main stages:

1. **Local training:** Each node trains a copy of the current global model on its domain-specific data mixed with replay examples.
2. **Signal measurement:** The locally trained model is evaluated on a general anchor dataset and its own domain validation dataset.
3. **Adaptive replay allocation:** The controller determines the replay ratio for the node's next training round.
4. **Federated aggregation:** Local models are combined using FedAvg to produce the next global model.

### NodeReplay Controller

Each node maintains its own replay ratio, denoted by \(\rho_i\).

The controller uses the following signals:

- \(F_i\): Local anchor loss minus the initial model's anchor loss.
- \(P_i\): Global domain-validation loss at the beginning of the round minus the locally trained model's domain-validation loss.

The update rule is:

| Condition | Action |
|---|---|
| \(F_i > \tau_f\) | Increase replay ratio by one grid step |
| \(F_i < \tau_{low}\) and \(P_i < \tau_s\) | Decrease replay ratio by one grid step |
| Otherwise | Keep the current replay ratio |

The replay ratio is bounded by the predefined grid.

This allows different nodes to follow different replay schedules according to their observed training signals.

## Model and Datasets

### Base Model

- Qwen2.5-1.5B
- Maximum sequence length: 512 tokens
- Optimizer: AdamW
- Learning rate: \(1 \times 10^{-5}\)

The pretrained model checkpoint is expected locally at:

`./pretrained/Qwen2.5-1.5B`

Model weights are not included in this repository.

### Data Nodes

| Node | Dataset | Domain |
|---|---|---|
| 1 | [PubMed Abstracts](https://huggingface.co/datasets/slinusc/PubMedAbstractsSubset) | Biomedical research |
| 2 | [Indian Court Decisions](https://huggingface.co/datasets/overthelex/indian-court-decisions) | Legal documents |
| 3 | [CodeSearchNet](https://huggingface.co/datasets/code-search-net/code_search_net) | Source code |
| 4 | [S2ORC arXiv](https://huggingface.co/datasets/AlgorithmicResearchGroup/s2orc_arxiv) | Scientific research |

### Replay Dataset

General-purpose replay examples are obtained from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), using the `sample-10BT` configuration.

The implementation uses streaming dataset access and random sampling from the loaded replay pool.

**Important:** Replay-example selection is random in the current implementation. NodeReplay adapts the quantity of replay data allocated to each node rather than selecting individual examples using uncertainty, diversity or other sophisticated selection algorithms.

## Experiments

Two main experimental settings are implemented.

### Experiment A2: Fixed Replay Baselines

This experiment evaluates federated training with a globally fixed replay ratio.

Replay ratios:

`0.00, 0.05, 0.10, 0.20, 0.40`

Configuration:

| Parameter | Value |
|---|---:|
| Nodes | 4 |
| Federated rounds | 10 |
| Seeds | 42, 43, 44 |
| Local training steps | 100 |
| Batch size | 2 |
| Training examples per node per round | 200 |
| Local training samples | 1,000 |
| Replay samples | 1,000 |
| Evaluation samples | 500 |
| Maximum sequence length | 512 |

### Experiment B: Adaptive NodeReplay

This experiment evaluates per-node adaptive replay allocation against fixed-ratio baselines under a common federated protocol.

The adaptive controller starts each node at a replay ratio of `0.10` and updates it according to the measured forgetting and domain-improvement signals.

The recorded controller thresholds are:

- `tau_f = 0.001`
- `tau_low = 0.0003`
- `tau_s = 0.02538`

The controller uses separate validation slices for its signals, while final evaluation uses held-out slices.

Three adaptive runs are recorded, using seeds 42, 43 and 44.

## Results

The following table reports the mean general-domain forgetting across the three recorded seeds.

Forgetting is defined as:

\[
\Delta L_{\text{general}} =
L_{\text{after}} - L_{\text{before}}
\]

A lower value indicates less increase in general-domain loss.

| Method | Mean general forgetting |
|---|---:|
| Fixed replay 0% | 0.008298 |
| Fixed replay 5% | 0.004759 |
| Fixed replay 10% | 0.002927 |
| Fixed replay 20% | 0.001061 |
| Fixed replay 40% | -0.000261 |
| **NodeReplay (adaptive)** | **0.000097** |

### Adaptive Replay Statistics

Across the three recorded NodeReplay runs:

- Initial replay ratio: 10%
- Mean replay ratio across nodes and rounds: approximately 26.8%
- Mean replay examples: approximately 2,147
- Mean replay tokens: approximately 900,281
- Federated rounds: 10

These results are descriptive of the recorded runs. They suggest that adaptive replay substantially reduced general-domain loss increase compared with the lower fixed replay ratios in these experiments. The 40% fixed baseline also achieved slightly negative forgetting, so the results should not be interpreted as proving that NodeReplay is universally superior.

## Repository Structure

```text
NodeReplay/
│
├── src/
│   ├── data.py
│   ├── replay.py
│   ├── mixer.py
│   ├── model.py
│   ├── trainer.py
│   ├── evaluator.py
│   ├── federated.py
│   ├── controller.py
│   └── nodereplay.py
│
├── experiments/
│   ├── results/
│   │   ├── experimentA/
│   │   ├── experimentA2/
│   │   └── experimentB/
│   └── evaluator_demo/
│
├── run_experimentA1.py
├── run_experimentA2.py
├── run_experimentB.py
├── local_trainer.py
│
├── test_data.py
├── test_datasets.py
├── test_model.py
├── test_mixer.py
├── test_replay.py
├── test_trainer.py
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/yashnsharma05-svg/CS769-NodeReplay.git
cd CS769-NodeReplay
```

### 2. Create a Python environment

```bash
python -m venv venv
source venv/bin/activate
```

On Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

Install PyTorch using the instructions appropriate for your CUDA environment, then install the remaining packages:

```bash
pip install transformers datasets matplotlib
```

### 4. Set up the pretrained model

Place the Qwen2.5-1.5B checkpoint in:

```text
pretrained/Qwen2.5-1.5B/
```

The training scripts expect this local directory.

The datasets are loaded through Hugging Face Datasets, so internet access is required when fetching them.

## Running Experiments

### Fixed Replay Baseline

For example, to run Experiment A2 with a 10% replay ratio and seed 42:

```bash
python run_experimentA2.py --rho 0.10 --seed 42
```

To aggregate completed runs:

```bash
python run_experimentA2.py --aggregate
```

### Adaptive NodeReplay

First, calibrate the controller signals:

```bash
python run_experimentB.py --mode calibrate --seed 42
```

Generate suggested thresholds:

```bash
python run_experimentB.py --mode suggest
```

Run adaptive NodeReplay:

```bash
python run_experimentB.py --mode run --seed 42 \
    --tau_f 0.001 \
    --tau_low 0.0003 \
    --tau_s 0.02538
```

Repeat with other seeds to evaluate variability.

### Summarize Results

```bash
python run_experimentB.py --mode summarize
```

Results and experiment histories are stored under `experiments/results/`.

## Limitations and Future Work

- The current implementation uses random replay-example sampling rather than more advanced sample-selection strategies.
- The experiments use four particular data domains and one base model.
- The controller thresholds are empirical and may need recalibration for other datasets or training configurations.
- Additional seeds and model scales would help establish the robustness of the findings.
- More extensive comparisons with alternative replay-selection and adaptive-allocation methods would strengthen the evaluation.

## Contributors

CS769 course project.

**Project contributors:** [Add all project contributors and their roles here.]

Please retain appropriate credit for all original code and research contributions.

## Acknowledgements

- Hugging Face for the Datasets and Transformers libraries.
- The creators and maintainers of the datasets used in this project.
- The Qwen team for the base language model.

## License

No license has been specified for this repository. Please add one only after confirming that the project contributors and course policies permit the chosen license.
