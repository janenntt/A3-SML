"""
Training functions and utilities for language models
"""

import torch
import torch.nn as nn
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import time


def train_bpe_tokenizer(train_text, vocab_size=5000):
    """Train a BPE tokenizer on the training text"""
    print(f"Training BPE tokenizer with vocab size {vocab_size}...")
    
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
        min_frequency=2
    )
    
    tokenizer.train_from_iterator([train_text], trainer)
    tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
    
    actual_vocab_size = tokenizer.get_vocab_size()
    print(f"✓ Tokenizer trained with vocab size: {actual_vocab_size}")
    
    return tokenizer


def prepare_data(text, tokenizer, split_ratio=0.9):
    """Split and tokenize the data"""
    split_idx = int(split_ratio * len(text))
    train_text = text[:split_idx]
    val_text = text[split_idx:]
    
    train_tokens = tokenizer.encode(train_text).ids
    val_tokens = tokenizer.encode(val_text).ids
    
    train_data = torch.tensor(train_tokens, dtype=torch.long)
    val_data = torch.tensor(val_tokens, dtype=torch.long)
    
    print(f"Train tokens: {len(train_data):,} | Val tokens: {len(val_data):,}")
    
    return train_data, val_data


def get_batch(data, block_size, batch_size, device):
    """Generate a batch of data"""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, 
                  eval_iters, device, pad_idx):
    """Estimate loss on train and val sets"""
    out = {}
    model.eval()
    
    for split in ['train', 'val']:
        data = train_data if split == 'train' else val_data
        losses = torch.zeros(eval_iters)
        
        for k in range(eval_iters):
            X, Y = get_batch(data, block_size, batch_size, device)
            logits, loss = model(X, Y, pad_idx=pad_idx)
            losses[k] = loss.item()
        
        out[split] = losses.mean()
    
    model.train()
    return out


def train_model(model, train_data, val_data, config, model_name="Model"):
    """
    Train a language model
    
    Args:
        model: The model to train
        train_data: Training data tensor
        val_data: Validation data tensor
        config: Dictionary with training configuration
        model_name: Name for logging
    
    Returns:
        Dictionary with training history
    """
    print(f"\n{'='*70}")
    print(f"TRAINING {model_name}")
    print(f"{'='*70}")
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {num_params / 1e6:.2f}M")
    
    # Training setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'])
    
    train_losses = []
    val_losses = []
    iterations = []
    
    start_time = time.time()
    best_val_loss = float('inf')
    
    # Training loop
    for iter in range(config['max_iters']):
        # Evaluate
        if iter % config['eval_interval'] == 0 or iter == config['max_iters'] - 1:
            losses = estimate_loss(
                model, train_data, val_data,
                config['block_size'], config['batch_size'],
                config['eval_iters'], config['device'],
                config['pad_idx']
            )
            
            train_loss = losses['train'].item()
            val_loss = losses['val'].item()
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            iterations.append(iter)
            
            elapsed = time.time() - start_time
            print(f"step {iter:4d} | train {train_loss:.4f} | val {val_loss:.4f} | {elapsed:.1f}s")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
        
        # Training step
        xb, yb = get_batch(train_data, config['block_size'], config['batch_size'], config['device'])
        logits, loss = model(xb, yb, pad_idx=config['pad_idx'])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    
    total_time = time.time() - start_time
    print(f"\n✓ Training completed in {total_time:.1f}s")
    print(f"✓ Best validation loss: {best_val_loss:.4f}")
    
    return {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'iterations': iterations,
        'best_val_loss': best_val_loss,
        'total_time': total_time,
        'num_params': num_params
    }