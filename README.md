# GCWNet

## Channel-Temporal Separation for EEG Signal Extraction and Classification in Motor Imagery Tasks

This repository contains the official implementation of **GCWNet**, a deep learning framework for motor imagery EEG decoding across heterogeneous electrode configurations.

## Overview

Motor imagery EEG is non-stationary, band-limited, and highly sensitive to differences in electrode layouts across datasets. GCWNet is designed to better align neural network structure with the physical characteristics of EEG signals by explicitly separating **channel modeling** and **temporal modeling**.

The framework combines:

- **Power-Graph Convolution** to adaptively model inter-electrode relationships from power descriptors.
- **Multiband Gaussian Wavelet Convolution** to capture non-stationary temporal patterns within canonical EEG frequency bands.
- **Multi-Head Attention** to fuse cross-band dependencies and long-range temporal dynamics with modest parameter cost.

GCWNet is evaluated on three public motor imagery datasets with different channel configurations:

- **BCI Competition IV-2a**: 22 channels, 4 classes
- **BCI Competition IV-2b**: 3 channels, 2 classes
- **High Gamma Dataset (HGD)**: 44 channels, 4 classes

## Abstract

Brain-computer interfaces (BCIs) based on non-invasive electroencephalography (EEG) are constrained by heterogeneous electrode montages and the non-stationary, band-limited nature of motor imagery (MI) signals, which limits the generalisability of existing deep models. The proposed framework, GCWNet, is an electrode channel temporal separation model that aligns the design of the model with the physical principles underlying EEG to enhance the robustness of the model across different datasets and channel configurations. Firstly, a power-graph convolution module adaptively models inter-electrode relationships from data-driven power descriptors. This mitigates dependence on fixed layouts and enhances spatial denoising before any temporal processing. Secondly, a multiband Gaussian wavelet convolution explicitly captures nonstationary time-frequency patterns within canonical EEG bands, in contrast to purely learned temporal filters commonly used in popular deep learning frameworks. In conclusion, a multi-head attention layer has been developed which fuses cross-band dependencies and long-range temporal dynamics with a modest parameter cost. The evaluation of GCWNet is conducted on three publicly available MI datasets, characterised by distinctly disparate channel counts and tasks: The BCI Competition IV-2a (22 channels, 4-class), the BCI Competition IV-2b (3 channels, 2 class), and the High Gamma Dataset (44 channels, 4-class) are the focal points of this study. Utilising the standard train/test protocols and subject-wise paired significance testing, GCWNet attains 86.82%, 91.39%, and 96.64% accuracy, respectively, and demonstrably surpasses competitive baselines based on prevalent frameworks in the majority of comparisons. The results of the study provide analytical evidence that electrode channel-temporal decoupling, adaptive power-graph connectivity, and explicit multiband wavelet modelling collectively enhance the performance of motor imagery decoding and generalisation across a range of heterogeneous electrode configurations.

## GCWNet Architecture

![GCWNet Architecture](docs/GCWNet.png)

## Repository Structure

```text
GCWNet/
├── docs/
│   ├── GCWNet.png
│   └── gcwnet.txt
├── GCWNet.py          # Main GCWNet architecture
├── Power_GCN.py       # Power graph convolution module
├── process.py         # Data loading and preprocessing
├── plt.py             # Visualization utilities
├── main.py            # Training and evaluation entry point
└── requirements.txt   # Python dependencies
```

## Requirements

Install the dependencies with:

```bash
pip install -r requirements.txt
```

Main packages used in this project include:

- `numpy==1.26.3`
- `scikit-learn==1.6.0`
- `einops==0.8.0`
- `matplotlib==3.8.2`
- `scipy==1.14.1`
- `Braindecode==0.4.8`
- `mne==1.8.0`
- `torch` and CUDA support when available

## Datasets

This project supports the following datasets:

- `BCI2a`
- `BCI2b`
- `HGD`

Please download the corresponding public datasets separately and update the dataset path in [`main.py`](main.py).

Current dataset configuration is defined in the `EEGExperiment.configure_dataset()` function.

## Quick Start

Run training and evaluation with:

```bash
python main.py
```

By default, the script launches:

```python
experiment = EEGExperiment(dataset_name='BCI2a', model_name='GCWNet')
experiment.run_experiment()
```

You can modify the dataset name, training settings, and data paths in [`main.py`](main.py) as needed.

## Results

According to the paper abstract, GCWNet achieves:

- **86.82%** accuracy on **BCI Competition IV-2a**
- **91.39%** accuracy on **BCI Competition IV-2b**
- **96.64%** accuracy on **High Gamma Dataset**

During training and evaluation, the repository saves:

- Best model paths for each subject
- Subject-wise logs
- Performance arrays for all runs
- Confusion matrix and performance plots

## Notes

- The codebase is organized around subject-wise training and evaluation.
- Data preprocessing for each dataset is handled in `process.py`.
- The current implementation is designed for research use and reproducibility of the proposed framework.

## Citation

If you use this repository in your research, please cite the corresponding paper.

```bibtex
@article{gcwnet,
  title={Channel-Temporal Separation for EEG Signal Extraction and Classification in Motor Imagery Tasks},
  author={Yingjie Yang, Xiu Zhang, Xin Zhang, Lihua Zhang, Jiaoying Huang},
  journal={Expert Systems With Applications},
  year={2026}
}
```

## Contact

If you would like to collaborate, report an issue, or discuss the work, feel free to open an issue on GitHub.
