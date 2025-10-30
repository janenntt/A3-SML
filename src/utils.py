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
    If your view of the world comes from watching the news and reading newspapers, you could be forgiven for lying awake at night worrying about the future. Apparently, rising violence and population rates mean humans are both killing each other in ever larger numbers and being born at rates the world's resources can't sustain. To make matters worse, all the wealth is concentrated on a handful of people in the world's richest countries. People in low-income countries live in poverty while the West gets richer. Depressing, isn't it?

    But do the statistics support our negative world view or is the world actually improving?

    Let's take global population first. It's around 7 billion now, in line with figures predicted by the UN in 1958. By the year 2100, the same experts predict it will be around 11 billion. But did you know that 11 billion is probably as high as that number will get? The rate of increase will slow down in the second half of this century thanks to falling birth rates today.

    Falling birth rates? Yes, that's right.

    In the last two centuries, improvements in technology and health meant fewer children died young, fuelling rapid population growth. These large families produced even more children who survived into adulthood and had their own children. But with the wider availability of contraception in the 1960s, the global average number of babies per woman has declined from six babies per woman to as low as two.

    The biggest factor in child mortality is poverty. And while it's still true that only 20 per cent of the world takes about 74 per cent of the world's income, 60 per cent of the world now falls into a middle-income group, with 11.6 per cent – the smallest amount of people in history – still living in conditions of extreme poverty. If the majority of the world's people have money, international aid could realistically achieve the UN target of eradicating poverty by 2030. As poverty goes down, life expectancy goes up, birth rates go down because parents can expect their existing children to survive, and the global population stabilises.

    As for news stories that make us think the world is an increasingly violent place, there is cause for some optimism too. Between the end of World War II and 1990, there were 30 wars that killed more than 100,000 people. Today there are still civil wars, but countries are mostly co-existing more peacefully than in the past. However, terrorism has shot up in the last few years and, since World War II, wars have killed many more civilians than soldiers. Even for civilians, though, the statistics are not all bad. Although deaths are nine times more likely to be a result of violent crime than political conflict, the global murder rate fell slightly, from 8 per 100,000 people in 2000 to about 5.3 in 2015.

    Of course, none of this means the world is perfect, and whether you personally are affected by war and poverty is often down to the lottery of where you're born. Also, we still face huge problems of our own making, particularly environmental ones like global warming, and wealth and natural resources need to be distributed more fairly. But not all the news is bad news, whatever the TV and newspapers might say.
    """ * 100
    
    with open('input.txt', 'w', encoding='utf-8') as f:
        f.write(dataset)
    
    print("Dataset created!")
    print(f"Size: {len(dataset):,} characters")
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
    print(f"\nPlot saved as '{save_path}'")
    plt.show()


def print_comparison(lstm_history, transformer_history):
    """Print comparison summary"""
    print("RESULTS COMPARISON")
    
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
