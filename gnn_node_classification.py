"""
Simple Graph Neural Network for Node Classification
==================================================

This script implements a Graph Convolutional Network (GCN) for node classification
on benchmark graph datasets like Cora, CiteSeer, and PubMed.

Author: AI Assistant
Date: 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.datasets import Planetoid
from torch_geometric.loader import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import argparse
import os

class GCN(nn.Module):
    """
    Graph Convolutional Network for node classification.
    
    Args:
        input_dim (int): Number of input features per node
        hidden_dim (int): Number of hidden units in the GCN layers
        output_dim (int): Number of output classes
        num_layers (int): Number of GCN layers
        dropout (float): Dropout rate for regularization
    """
    
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.5):
        super(GCN, self).__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # Create GCN layers
        self.convs = nn.ModuleList()
        
        # First layer: input_dim -> hidden_dim
        self.convs.append(GCNConv(input_dim, hidden_dim))
        
        # Hidden layers: hidden_dim -> hidden_dim
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        # Output layer: hidden_dim -> output_dim
        if num_layers > 1:
            self.convs.append(GCNConv(hidden_dim, output_dim))
        else:
            self.convs.append(GCNConv(input_dim, output_dim))
    
    def forward(self, x, edge_index):
        """
        Forward pass through the GCN.
        
        Args:
            x (torch.Tensor): Node feature matrix [num_nodes, input_dim]
            edge_index (torch.Tensor): Graph connectivity [2, num_edges]
            
        Returns:
            torch.Tensor: Node predictions [num_nodes, output_dim]
        """
        # Apply GCN layers with ReLU activation and dropout
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Final layer without activation (for classification)
        x = self.convs[-1](x, edge_index)
        
        return x

def load_dataset(dataset_name='Cora', root='./data'):
    """
    Load a benchmark graph dataset.
    
    Args:
        dataset_name (str): Name of the dataset ('Cora', 'CiteSeer', 'PubMed')
        root (str): Root directory to store the dataset
        
    Returns:
        torch_geometric.data.Data: The loaded dataset
    """
    print(f"Loading {dataset_name} dataset...")
    
    if dataset_name.lower() == 'cora':
        dataset = Planetoid(root=root, name='Cora')
    elif dataset_name.lower() == 'citeseer':
        dataset = Planetoid(root=root, name='CiteSeer')
    elif dataset_name.lower() == 'pubmed':
        dataset = Planetoid(root=root, name='PubMed')
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from 'Cora', 'CiteSeer', 'PubMed'")
    
    data = dataset[0]
    print(f"Dataset: {dataset_name}")
    print(f"Number of nodes: {data.num_nodes}")
    print(f"Number of edges: {data.num_edges}")
    print(f"Number of features: {data.num_node_features}")
    print(f"Number of classes: {dataset.num_classes}")
    print(f"Has isolated nodes: {data.has_isolated_nodes()}")
    print(f"Has self loops: {data.has_self_loops()}")
    print(f"Is undirected: {data.is_undirected()}")
    
    return data, dataset.num_classes

def train_model(model, data, optimizer, criterion, train_mask, val_mask, epochs=200):
    """
    Train the GCN model.
    
    Args:
        model: The GCN model
        data: Graph data object
        optimizer: PyTorch optimizer
        criterion: Loss function
        train_mask: Boolean mask for training nodes
        val_mask: Boolean mask for validation nodes
        epochs: Number of training epochs
        
    Returns:
        list: Training losses
        list: Validation accuracies
    """
    model.train()
    train_losses = []
    val_accuracies = []
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Forward pass
        out = model(data.x, data.edge_index)
        
        # Compute loss only on training nodes
        loss = criterion(out[train_mask], data.y[train_mask])
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Validation
        if epoch % 10 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_out = model(data.x, data.edge_index)
                val_pred = val_out[val_mask].argmax(dim=1)
                val_acc = accuracy_score(data.y[val_mask].cpu(), val_pred.cpu())
                val_accuracies.append(val_acc)
                train_losses.append(loss.item())
                
                if epoch % 50 == 0:
                    print(f'Epoch {epoch:03d}, Loss: {loss:.4f}, Val Acc: {val_acc:.4f}')
            
            model.train()
    
    return train_losses, val_accuracies

def evaluate_model(model, data, test_mask):
    """
    Evaluate the trained model on test set.
    
    Args:
        model: The trained GCN model
        data: Graph data object
        test_mask: Boolean mask for test nodes
        
    Returns:
        float: Test accuracy
        dict: Classification report
    """
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        test_pred = out[test_mask].argmax(dim=1)
        test_acc = accuracy_score(data.y[test_mask].cpu(), test_pred.cpu())
        
        # Generate classification report
        report = classification_report(
            data.y[test_mask].cpu(), 
            test_pred.cpu(), 
            target_names=[f'Class {i}' for i in range(data.y.max().item() + 1)],
            output_dict=True
        )
    
    return test_acc, report

def plot_training_history(train_losses, val_accuracies, save_path=None):
    """
    Plot training history.
    
    Args:
        train_losses: List of training losses
        val_accuracies: List of validation accuracies
        save_path: Path to save the plot (optional)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Plot training loss
    ax1.plot(train_losses)
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch (x10)')
    ax1.set_ylabel('Loss')
    ax1.grid(True)
    
    # Plot validation accuracy
    ax2.plot(val_accuracies)
    ax2.set_title('Validation Accuracy')
    ax2.set_xlabel('Epoch (x10)')
    ax2.set_ylabel('Accuracy')
    ax2.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    
    plt.show()

def visualize_predictions(model, data, test_mask, save_path=None):
    """
    Visualize node predictions using t-SNE.
    
    Args:
        model: The trained GCN model
        data: Graph data object
        test_mask: Boolean mask for test nodes
        save_path: Path to save the plot (optional)
    """
    from sklearn.manifold import TSNE
    
    model.eval()
    with torch.no_grad():
        # Get node embeddings from the last hidden layer
        x = data.x
        for i, conv in enumerate(model.convs[:-1]):
            x = conv(x, data.edge_index)
            x = F.relu(x)
        
        # Convert to numpy for t-SNE
        embeddings = x.cpu().numpy()
        labels = data.y.cpu().numpy()
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42)
        embeddings_2d = tsne.fit_transform(embeddings)
        
        # Plot
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                            c=labels, cmap='tab10', alpha=0.7)
        plt.colorbar(scatter)
        plt.title('Node Embeddings Visualization (t-SNE)')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Embeddings visualization saved to {save_path}")
        
        plt.show()

def main():
    """Main function to run the GNN node classification experiment."""
    parser = argparse.ArgumentParser(description='GNN Node Classification')
    parser.add_argument('--dataset', type=str, default='Cora', 
                       choices=['Cora', 'CiteSeer', 'PubMed'],
                       help='Dataset to use (default: Cora)')
    parser.add_argument('--hidden_dim', type=int, default=64,
                       help='Hidden dimension (default: 64)')
    parser.add_argument('--num_layers', type=int, default=2,
                       help='Number of GCN layers (default: 2)')
    parser.add_argument('--dropout', type=float, default=0.5,
                       help='Dropout rate (default: 0.5)')
    parser.add_argument('--lr', type=float, default=0.01,
                       help='Learning rate (default: 0.01)')
    parser.add_argument('--epochs', type=int, default=200,
                       help='Number of epochs (default: 200)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--save_plots', action='store_true',
                       help='Save training plots')
    
    args = parser.parse_args()
    
    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    data, num_classes = load_dataset(args.dataset)
    data = data.to(device)
    
    # Create model
    model = GCN(
        input_dim=data.num_node_features,
        hidden_dim=args.hidden_dim,
        output_dim=num_classes,
        num_layers=args.num_layers,
        dropout=args.dropout
    ).to(device)
    
    print(f"\nModel architecture:")
    print(model)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup training
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    
    # Get masks
    train_mask = data.train_mask
    val_mask = data.val_mask
    test_mask = data.test_mask
    
    print(f"\nTraining nodes: {train_mask.sum().item()}")
    print(f"Validation nodes: {val_mask.sum().item()}")
    print(f"Test nodes: {test_mask.sum().item()}")
    
    # Train model
    print(f"\nStarting training for {args.epochs} epochs...")
    train_losses, val_accuracies = train_model(
        model, data, optimizer, criterion, train_mask, val_mask, args.epochs
    )
    
    # Evaluate model
    test_acc, report = evaluate_model(model, data, test_mask)
    print(f"\nTest Accuracy: {test_acc:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(
        data.y[test_mask].cpu(), 
        model(data.x, data.edge_index)[test_mask].argmax(dim=1).cpu(),
        target_names=[f'Class {i}' for i in range(num_classes)]
    ))
    
    # Plot results
    if args.save_plots:
        os.makedirs('plots', exist_ok=True)
        plot_training_history(train_losses, val_accuracies, 'plots/training_history.png')
        visualize_predictions(model, data, test_mask, 'plots/embeddings_visualization.png')
    else:
        plot_training_history(train_losses, val_accuracies)
        visualize_predictions(model, data, test_mask)
    
    print("\nTraining completed successfully!")

if __name__ == "__main__":
    main()
