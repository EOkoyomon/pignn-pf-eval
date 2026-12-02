# Evaluating Physics-Informed Graph Neural Networks for Robust Power Flow Prediction

Code for the paper *"Evaluating Physics-Informed Graph Neural Networks for Robust Power Flow Prediction"* ([preprint](https://arxiv.org/abs/2509.25158)).

This project benchmarks physics-informed machine learning models for voltage prediction in power grid systems. We compare various Graph Neural Network (GNN) architectures with different physics-informed extensions to evaluate their performance on real-world power grid datasets.

## Dependencies

Create and activate a conda environment with all required dependencies:

```bash
# Create conda environment from environment.yml
conda env create -f environment.yml

# Activate the environment
conda activate pignn-pf-eval
```

## Data Setup

The project uses the ENGAGE dataset from [Zenodo](https://zenodo.org/records/15464235). 

1. Download the (full) dataset and extract it to `data/ENGAGE_dataset/`
2. The original dataset contains power grid simulation data with voltage measurements
3. We have transformed the data to store slack bus information globally as well as some pandapower network characteristics, creating a graph learning problem where we can focus on PQ buses and compute accurate physics informed losses.

Expected directory structure:
```
data/
└── ENGAGE_dataset/
    ├── 1-LV-rural1--1-no_sw/
    ├── 1-LV-rural2--1-no_sw/
    ├── 1-MV-comm--1-no_sw/
    └── ... (other grid configurations)
```

**NOTE**: You will need to run `python prepare_data.py` after this full dataset is extracted, to add the relevant information to the data objects. This is necessary to be able to run the physics informed loss model.

## Models

The `models/` folder contains different GNN architectures being compared:

- **Standard GNN**: Baseline graph neural network without physics constraints
- **Residuals GNN**: GNN using skip connections to frame voltage prediction as residuals task
- **Physics-Informed Loss GNN**: GNN with physics-informed loss functions based on AC power flow equations (can be run completed unsupervised, or in addition to standard supervised loss)
- **Complex-Valued GNN**: GNN using complex-valued neural networks to couple voltage magnitude and angle components

All models use PyTorch Geometric for graph-based operations and are designed to predict voltage magnitudes and angles at power grid buses.

## Utils

The `utils/` folder contains key utilities:

- `data_utils.py`: Data loading, preprocessing, and transformation functions
- `training_utils.py`: Training routines, metrics, standard and physics-informed loss functions

## Running Experiments

### Hyperparameter Tuning

We first performed hyperparameter tuning to determine an optimal learning protocol (ex. GNN layers, batch size, learning rate, etc.):

```bash
python tune.py
```

### Benchmarking

Main models:
- `n-gnn`: Standard GNN
- `n-gnn-residuals`: Residuals GNN
- `n-gnn-loss-supervised`: Physics-informed GNN, trained with supervised loss and physics loss added for fine-tuning.
- `n-gnn-complex`: Complex-Valued GNN

For a quick test run of a single model:

```bash
python run_benchmark.py --data_dir data/ENGAGE_dataset/ --model <MODEL_TYPE> --epochs 5
```

For a full benchmark run of all models:

```bash
time python run_benchmark.py --data_dir data/ENGAGE_dataset/ --model n-gnn n-gnn-residuals n-gnn-loss-supervised n-gnn-complex --epochs 3000 --batch_size 128 --save_results --plot
```

The `time` command tracks total experiment duration. Results are automatically saved with timestamps for later analysis.

Note: Can run `python run_benchmark.py --help` for full list

## License

This project is released under the **Apache License 2.0**.

The full paper is currently under review. If you find this study and its code useful, please cite our preprint:
```
@article{okoyomon2025physics,
  title={Evaluating Physics-Informed Graph Neural Networks for Robust Power Flow Prediction},
  author={Okoyomon, Ehimare and Yaniv, Arbel and Goebel, Christoph},
  journal={arXiv preprint arXiv:2509.25158},
  year={2025},
  eprint={2509.25158},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2509.25158}, 
}
