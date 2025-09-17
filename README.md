# Graph Neural Network for Node Classification

A simple implementation of a Graph Convolutional Network (GCN) for node classification on benchmark graph datasets.

## Features

- **Graph Convolutional Network (GCN)** implementation using PyTorch Geometric
- **Multiple benchmark datasets**: Cora, CiteSeer, and PubMed
- **Comprehensive evaluation**: Training/validation/test splits with accuracy metrics
- **Visualization**: Training curves and node embeddings visualization using t-SNE
- **Configurable architecture**: Adjustable hidden dimensions, number of layers, and dropout
- **Command-line interface**: Easy to run with different parameters

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. For better performance, you can optionally install additional PyTorch Geometric extensions:
```bash
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.0.0+cpu.html
```

## Usage

### Basic Usage

Run with default parameters on the Cora dataset:
```bash
python gnn_node_classification.py
```

### Advanced Usage

Run with custom parameters:
```bash
python gnn_node_classification.py --dataset CiteSeer --hidden_dim 128 --num_layers 3 --epochs 300 --lr 0.005
```

### Command-line Arguments

- `--dataset`: Dataset to use ('Cora', 'CiteSeer', 'PubMed') - default: 'Cora'
- `--hidden_dim`: Hidden dimension size - default: 64
- `--num_layers`: Number of GCN layers - default: 2
- `--dropout`: Dropout rate - default: 0.5
- `--lr`: Learning rate - default: 0.01
- `--epochs`: Number of training epochs - default: 200
- `--seed`: Random seed for reproducibility - default: 42
- `--save_plots`: Save training plots to files

### Example Commands

```bash
# Run on Cora dataset with default settings
python gnn_node_classification.py

# Run on CiteSeer with deeper network
python gnn_node_classification.py --dataset CiteSeer --hidden_dim 128 --num_layers 3

# Run on PubMed with custom learning rate and save plots
python gnn_node_classification.py --dataset PubMed --lr 0.005 --epochs 300 --save_plots

# Run with different random seed
python gnn_node_classification.py --seed 123
```

## Model Architecture

The GCN model consists of:
- **Input layer**: Projects node features to hidden dimension
- **Hidden layers**: Graph convolution + ReLU + Dropout
- **Output layer**: Final graph convolution for classification

```
Input Features → GCN → ReLU → Dropout → GCN → ReLU → Dropout → GCN → Output Classes
```

## Datasets

The implementation supports three standard benchmark datasets:

1. **Cora**: 2,708 nodes, 5,429 edges, 7 classes, 1,433 features
2. **CiteSeer**: 3,327 nodes, 4,732 edges, 6 classes, 3,703 features  
3. **PubMed**: 19,717 nodes, 44,338 edges, 3 classes, 500 features

## Output

The script provides:
- Dataset statistics and model architecture information
- Training progress with loss and validation accuracy
- Final test accuracy and classification report
- Training history plots (loss and accuracy curves)
- Node embeddings visualization using t-SNE

## Expected Results

Typical performance on the datasets:
- **Cora**: ~80-85% test accuracy
- **CiteSeer**: ~70-75% test accuracy
- **PubMed**: ~75-80% test accuracy

*Note: Results may vary depending on random initialization and hyperparameters.*

## File Structure

```
.
├── gnn_node_classification.py    # Main implementation
├── requirements.txt              # Dependencies
├── README.md                     # This file
└── plots/                        # Generated plots (if --save_plots is used)
    ├── training_history.png
    └── embeddings_visualization.png
```

## Dependencies

- Python 3.7+
- PyTorch 2.0+
- PyTorch Geometric 2.3+
- NumPy
- Matplotlib
- Scikit-learn

## License

This project is open source and available under the MIT License.
