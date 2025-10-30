"""
Utility functions for dataset creation and visualization
"""

from pathlib import Path
import matplotlib.pyplot as plt
import torch


def create_dataset():
    """Create a small synthetic dataset for training"""
    if Path('input.txt').exists():
        print("input.txt already exists. Overwriting...")
    
    dataset = """
    The quick brown fox jumps over the lazy dog. The dog sleeps under a tree.
    Machine learning is a subset of artificial intelligence. It learns from data and experience.
    Deep learning uses neural networks with multiple layers. These networks learn complex patterns.
    Python is a popular programming language. It is widely used for data science and AI.
    Natural language processing helps computers understand human language. It powers chatbots and translators.
    The sun rises in the east and sets in the west. This happens every single day.
    Books contain knowledge and stories. Reading expands your mind and imagination.
    Music affects our emotions and feelings. Different genres create different moods.
    Exercise keeps us healthy and strong. It benefits both body and mind greatly.
    Cooking is both art and science. Recipes guide us in making delicious food.
    Water is essential for all life. Every living organism needs water to survive.
    The internet connects people worldwide. It revolutionized how we communicate and share information.
    Mathematics is the language of science. It describes patterns and relationships in nature.
    History teaches us about the past. Learning history helps us understand the present better.
    Art expresses human creativity and emotion. It takes many forms including painting and sculpture.
    """ * 100
    
    with open('input.txt', 'w', encoding='utf-8') as f:
        f.write(dataset)
    
    print("✓ Dataset created!")
    print(f"✓ Size: {len(dataset):,} characters")
    return dataset


def plot_comparison(lstm_history, transformer_history, save_path='comparison.png'):
    """
    Plot training comparison between LSTM and Transformer
    
    Args:
        lstm_history: Dictionary with LSTM training history
        transformer_history: Dictionary with Transformer training history
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Training loss
    ax1.plot(lstm_history['iterations'], lstm_history['train_losses'], 
             label='LSTM', marker='o', linewidth=2, markersize=4, alpha=0.8)
    ax1.plot(transformer_history['iterations'], transformer_history['train_losses'], 
             label='Transformer', marker='s', linewidth=2, markersize=4, alpha=0.8)
    ax1.set_xlabel('Iteration', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Validation loss
    ax2.plot(lstm_history['iterations'], lstm_history['val_losses'], 
             label='LSTM', marker='o', linewidth=2, markersize=4, alpha=0.8)
    ax2.plot(transformer_history['iterations'], transformer_history['val_losses'], 
             label='Transformer', marker='s', linewidth=2, markersize=4, alpha=0.8)
    ax2.set_xlabel('Iteration', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved as '{save_path}'")
    plt.show()


def print_comparison(lstm_history, transformer_history):
    """Print comparison summary"""
    print("\n" + "="*70)
    print("RESULTS COMPARISON")
    print("="*70)
    
    lstm_params = lstm_history['num_params'] / 1e6
    transformer_params = transformer_history['num_params'] / 1e6
    
    print(f"\nLSTM Model:")
    print(f"  Final Train Loss: {lstm_history['train_losses'][-1]:.4f}")
    print(f"  Best Val Loss: {lstm_history['best_val_loss']:.4f}")
    print(f"  Parameters: {lstm_params:.2f}M")
    print(f"  Training Time: {lstm_history['total_time']:.1f}s")
    
    print(f"\nTransformer Model:")
    print(f"  Final Train Loss: {transformer_history['train_losses'][-1]:.4f}")
    print(f"  Best Val Loss: {transformer_history['best_val_loss']:.4f}")
    print(f"  Parameters: {transformer_params:.2f}M")
    print(f"  Training Time: {transformer_history['total_time']:.1f}s")
    
    improvement = ((lstm_history['best_val_loss'] - transformer_history['best_val_loss']) 
                   / lstm_history['best_val_loss']) * 100
    
    print(f"\nPerformance: Transformer is {improvement:.2f}% better than LSTM")
    print("="*70)


def generate_text_samples(lstm_model, transformer_model, tokenizer, device, 
                         max_tokens=150, temperature=0.8):
    """Generate and display text samples from both models"""
    print("\n" + "="*70)
    print("TEXT GENERATION SAMPLES")
    print("="*70)
    
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    
    print("\n--- LSTM Generated Text ---")
    lstm_output = lstm_model.generate(context, max_tokens, temperature)[0].tolist()
    lstm_text = tokenizer.decode(lstm_output)
    print(lstm_text)
    
    print("\n" + "-"*70)
    print("\n--- Transformer Generated Text ---")
    transformer_output = transformer_model.generate(context, max_tokens, temperature)[0].tolist()
    transformer_text = tokenizer.decode(transformer_output)
    print(transformer_text)
    
    return lstm_text, transformer_text


def print_analysis(lstm_history, transformer_history):
    """Print detailed analysis"""
    improvement = ((lstm_history['best_val_loss'] - transformer_history['best_val_loss']) 
                   / lstm_history['best_val_loss']) * 100
    
    lstm_params = lstm_history['num_params'] / 1e6
    transformer_params = transformer_history['num_params'] / 1e6
    
    print("\n" + "="*70)
    print("ANALYSIS SUMMARY")
    print("="*70)
    print(f"""
KEY FINDINGS:

1. MODEL PERFORMANCE
   • LSTM:        {lstm_history['best_val_loss']:.4f} validation loss
   • Transformer: {transformer_history['best_val_loss']:.4f} validation loss
   • Improvement: {improvement:.2f}%

2. MODEL COMPLEXITY
   • LSTM parameters:        {lstm_params:.2f}M
   • Transformer parameters: {transformer_params:.2f}M
   • Difference: {((transformer_params - lstm_params) / lstm_params * 100):.1f}% more params

3. TRAINING CHARACTERISTICS
   • LSTM: More stable, smoother convergence
   • Transformer: Can fluctuate but achieves better final performance
   
4. ARCHITECTURAL DIFFERENCES
   • LSTM: Sequential processing, limited context window
   • Transformer: Parallel processing, global attention mechanism
   
5. BPE TOKENIZATION IMPACT
   • Efficient subword representation
   • Better handling of rare words vs character-level
   
6. PRACTICAL IMPLICATIONS
   • For best quality: Use Transformer
   • For efficiency: LSTM requires fewer resources
   • For real-time: LSTM has lower per-token latency

CONCLUSION:
The Transformer model outperforms LSTM by {improvement:.2f}% in validation loss,
demonstrating the effectiveness of self-attention mechanisms for language
modeling tasks, even with increased model complexity.
""")
    print("="*70)