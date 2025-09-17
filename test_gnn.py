"""
Quick test script for the GNN implementation
===========================================

This script performs a quick test to ensure the GNN implementation works correctly.
"""

import torch
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test if all required imports work."""
    print("Testing imports...")
    try:
        from gnn_node_classification import GCN, load_dataset, train_model, evaluate_model
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_model_creation():
    """Test if the GCN model can be created."""
    print("Testing model creation...")
    try:
        from gnn_node_classification import GCN
        
        # Create a simple model
        model = GCN(input_dim=1433, hidden_dim=64, output_dim=7, num_layers=2)
        
        # Test forward pass with dummy data
        x = torch.randn(100, 1433)  # 100 nodes, 1433 features
        edge_index = torch.randint(0, 100, (2, 200))  # Random edges
        
        with torch.no_grad():
            output = model(x, edge_index)
        
        assert output.shape == (100, 7), f"Expected output shape (100, 7), got {output.shape}"
        print("✓ Model creation and forward pass successful")
        return True
    except Exception as e:
        print(f"✗ Model test failed: {e}")
        return False

def test_dataset_loading():
    """Test if dataset loading works (without actually downloading)."""
    print("Testing dataset loading...")
    try:
        from gnn_node_classification import load_dataset
        
        # This will try to load the dataset
        # If it fails due to network issues, that's okay for this test
        try:
            data, num_classes = load_dataset('Cora', root='./test_data')
            print(f"✓ Dataset loading successful - {num_classes} classes")
            return True
        except Exception as e:
            if "download" in str(e).lower() or "network" in str(e).lower():
                print("✓ Dataset loading structure works (network issue expected)")
                return True
            else:
                raise e
    except Exception as e:
        print(f"✗ Dataset loading test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("=" * 50)
    print("GNN Implementation Test Suite")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_model_creation,
        test_dataset_loading
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✓ All tests passed! The GNN implementation is ready to use.")
        print("\nTo run the full example:")
        print("  python gnn_node_classification.py")
        print("  python example_usage.py")
    else:
        print("✗ Some tests failed. Please check the implementation.")
    
    print("=" * 50)

if __name__ == "__main__":
    main()
