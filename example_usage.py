"""
Example usage of the GNN Node Classification script
==================================================

This script demonstrates how to use the GNN implementation programmatically
instead of using the command-line interface.
"""

import torch
from gnn_node_classification import GCN, load_dataset, train_model, evaluate_model

def run_example():
    """Run a simple example of GNN node classification."""
    
    print("=" * 60)
    print("GNN Node Classification Example")
    print("=" * 60)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load Cora dataset
    print("\n1. Loading Cora dataset...")
    data, num_classes = load_dataset('Cora', root='./data')
    data = data.to(device)
    
    # Create a simple 2-layer GCN
    print("\n2. Creating GCN model...")
    model = GCN(
        input_dim=data.num_node_features,
        hidden_dim=64,
        output_dim=num_classes,
        num_layers=2,
        dropout=0.5
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup training
    print("\n3. Setting up training...")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = torch.nn.CrossEntropyLoss()
    
    # Train the model
    print("\n4. Training model...")
    train_losses, val_accuracies = train_model(
        model, data, optimizer, criterion, 
        data.train_mask, data.val_mask, epochs=100
    )
    
    # Evaluate the model
    print("\n5. Evaluating model...")
    test_acc, report = evaluate_model(model, data, data.test_mask)
    
    print(f"\nResults:")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Final Training Loss: {train_losses[-1]:.4f}")
    print(f"Final Validation Accuracy: {val_accuracies[-1]:.4f}")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    run_example()
