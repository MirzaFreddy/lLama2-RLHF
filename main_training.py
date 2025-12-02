# =============================================================================
# Cell 8: Main Training Loop with Full Monitoring
# =============================================================================
# This cell contains the full training process with detailed logging and monitoring

import torch
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
import json
import os

# Result storage structure
class TrainingMonitor:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        self.metrics = defaultdict(list)
        self.best_val_acc = 0.0
        self.best_model_path = None
        
    def log_epoch(self, epoch, train_metrics, val_metrics):
        """Record metrics for each epoch."""
        self.metrics['epoch'].append(epoch)
        
        # Train metrics
        for key, value in train_metrics.items():
            self.metrics[f'train_{key}'].append(value)
        
        # Validation metrics  
        for key, value in val_metrics.items():
            self.metrics[f'val_{key}'].append(value)
        
        # Track best model
        if val_metrics['accuracy'] > self.best_val_acc:
            self.best_val_acc = val_metrics['accuracy']
            self.best_model_path = f"{self.save_dir}/best_model_epoch_{epoch}.pt"
            
        # Save metrics
        with open(f"{self.save_dir}/training_metrics.json", 'w') as f:
            json.dump(dict(self.metrics), f, indent=2)
    
    def plot_metrics(self):
        """Plot training charts."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = self.metrics['epoch']
        
        # Loss plot
        axes[0,0].plot(epochs, self.metrics['train_loss'], 'b-', label='Train Loss')
        axes[0,0].plot(epochs, self.metrics['val_loss'], 'r-', label='Val Loss')
        axes[0,0].set_title('Training & Validation Loss')
        axes[0,0].set_xlabel('Epoch')
        axes[0,0].set_ylabel('Loss')
        axes[0,0].legend()
        axes[0,0].grid(True)
        
        # Accuracy plot
        axes[0,1].plot(epochs, self.metrics['train_accuracy'], 'b-', label='Train Acc')
        axes[0,1].plot(epochs, self.metrics['val_accuracy'], 'r-', label='Val Acc')
        axes[0,1].set_title('Training & Validation Accuracy')
        axes[0,1].set_xlabel('Epoch')
        axes[0,1].set_ylabel('Accuracy')
        axes[0,1].legend()
        axes[0,1].grid(True)
        
        # Learning Rate plot
        if 'learning_rate' in self.metrics:
            axes[1,0].plot(epochs, self.metrics['learning_rate'], 'g-')
            axes[1,0].set_title('Learning Rate Schedule')
            axes[1,0].set_xlabel('Epoch')
            axes[1,0].set_ylabel('LR')
            axes[1,0].grid(True)
        
        # Margin stats plot
        if 'train_mean_margin' in self.metrics:
            axes[1,1].plot(epochs, self.metrics['train_mean_margin'], 'b-', label='Train')
            axes[1,1].plot(epochs, self.metrics['val_mean_margin'], 'r-', label='Val')
            axes[1,1].set_title('Mean Score Margin')
            axes[1,1].set_xlabel('Epoch')
            axes[1,1].set_ylabel('Margin')
            axes[1,1].legend()
            axes[1,1].grid(True)
        
        plt.tight_layout()
        plt.savefig(f"{self.save_dir}/training_plots.png", dpi=300, bbox_inches='tight')
        plt.show()

# Create monitor
monitor = TrainingMonitor(f"{CHECKPOINTS_DIR}/reward_model_training")
os.makedirs(monitor.save_dir, exist_ok=True)

# =============================================================================
# Main training loop
# =============================================================================

logger.info("🚀 Starting Reward Model training...")
logger.info("="*80)

# Save config
config = {
    'model_name': MODEL_NAME,
    'max_length': MAX_LENGTH,
    'batch_size': BATCH_SIZE,
    'epochs': EPOCHS,
    'learning_rate': LEARNING_RATE,
    'warmup_ratio': WARMUP_RATIO,
    'weight_decay': WEIGHT_DECAY,
    'lora_r': lora_config.r,
    'lora_alpha': lora_config.lora_alpha,
    'total_train_pairs': len(train_dataset),
    'total_val_pairs': len(val_dataset)
}

with open(f"{monitor.save_dir}/config.json", 'w') as f:
    json.dump(config, f, indent=2)

# Start training
start_time = time.time()

for epoch in range(EPOCHS):
    epoch_start_time = time.time()
    
    # =============================================================================
    # Training phase
    # =============================================================================
    
    reward_model.train()
    train_losses = []
    train_accuracies = []
    train_margins = []
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} - Training")
    
    for step, batch in enumerate(progress_bar):
        # Move data to GPU
        input_ids_chosen = batch["input_ids_chosen"].to(DEVICE)
        attention_mask_chosen = batch["attention_mask_chosen"].to(DEVICE)
        input_ids_rejected = batch["input_ids_rejected"].to(DEVICE)
        attention_mask_rejected = batch["attention_mask_rejected"].to(DEVICE)
        
        # Forward pass
        chosen_scores = reward_model(input_ids_chosen, attention_mask_chosen)
        rejected_scores = reward_model(input_ids_rejected, attention_mask_rejected)
        
        # Compute loss
        loss = pairwise_ranking_loss(chosen_scores, rejected_scores)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(reward_model.parameters(), MAX_GRAD_NORM)
        
        optimizer.step()
        scheduler.step()
        
        # Compute metrics
        accuracy = calculate_accuracy(chosen_scores, rejected_scores)
        margin_stats = calculate_margin_stats(chosen_scores, rejected_scores)
        
        # Save metrics
        train_losses.append(loss.item())
        train_accuracies.append(accuracy)
        train_margins.append(margin_stats['mean_margin'])
        
        # Update progress bar
        current_lr = scheduler.get_last_lr()[0]
        progress_bar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{accuracy:.3f}',
            'Margin': f'{margin_stats["mean_margin"]:.3f}',
            'LR': f'{current_lr:.2e}',
            'Grad': f'{grad_norm:.3f}'
        })
        
        # Log detailed info every 50 steps
        if step % 50 == 0:
            detailed_logger.log_training_step(
                epoch + 1, step, loss.item(), current_lr, grad_norm
            )
    
    # =============================================================================
    # Validation phase
    # =============================================================================
    
    reward_model.eval()
    val_losses = []
    val_accuracies = []
    val_margins = []
    
    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} - Validation")
        
        for batch in progress_bar:
            # Move data to GPU
            input_ids_chosen = batch["input_ids_chosen"].to(DEVICE)
            attention_mask_chosen = batch["attention_mask_chosen"].to(DEVICE)
            input_ids_rejected = batch["input_ids_rejected"].to(DEVICE)
            attention_mask_rejected = batch["attention_mask_rejected"].to(DEVICE)
            
            # Forward pass
            chosen_scores = reward_model(input_ids_chosen, attention_mask_chosen)
            rejected_scores = reward_model(input_ids_rejected, attention_mask_rejected)
            
            # Compute loss and metrics
            loss = pairwise_ranking_loss(chosen_scores, rejected_scores)
            accuracy = calculate_accuracy(chosen_scores, rejected_scores)
            margin_stats = calculate_margin_stats(chosen_scores, rejected_scores)
            
            val_losses.append(loss.item())
            val_accuracies.append(accuracy)
            val_margins.append(margin_stats['mean_margin'])
            
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{accuracy:.3f}',
                'Margin': f'{margin_stats["mean_margin"]:.3f}'
            })
    
    # =============================================================================
    # Epoch summary
    # =============================================================================
    
    epoch_time = time.time() - epoch_start_time
    
    train_metrics = {
        'loss': np.mean(train_losses),
        'accuracy': np.mean(train_accuracies),
        'mean_margin': np.mean(train_margins)
    }
    
    val_metrics = {
        'loss': np.mean(val_losses),
        'accuracy': np.mean(val_accuracies),
        'mean_margin': np.mean(val_margins)
    }
    
    # Log epoch results
    logger.info(f"\n📊 Epoch {epoch+1}/{EPOCHS} Results:")
    logger.info(f"  ⏱️  Time: {epoch_time:.1f}s")
    logger.info(f"  🏋️  Train - Loss: {train_metrics['loss']:.4f} | Acc: {train_metrics['accuracy']:.3f} | Margin: {train_metrics['mean_margin']:.3f}")
    logger.info(f"  ✅ Val   - Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']:.3f} | Margin: {val_metrics['mean_margin']:.3f}")
    
    # Save to monitor
    monitor.log_epoch(epoch + 1, train_metrics, val_metrics)
    
    # Save checkpoint
    if val_metrics['accuracy'] > 0.6:  # only if accuracy is good
        checkpoint_path = f"{monitor.save_dir}/checkpoint_epoch_{epoch+1}.pt"
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': reward_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'config': config
        }, checkpoint_path)
        logger.info(f"💾 Checkpoint saved: {checkpoint_path}")

# =============================================================================
# End of training
# =============================================================================

total_time = time.time() - start_time
logger.info(f"\n🎉 Training completed!")
logger.info(f"⏱️ Total time: {total_time/3600:.2f} hours")
logger.info(f"🏆 Best Val Accuracy: {monitor.best_val_acc:.3f}")

# Save final model
final_model_path = f"{monitor.save_dir}/final_reward_model.pt"
torch.save(reward_model.state_dict(), final_model_path)
logger.info(f"💾 Final model saved: {final_model_path}")

# Save logs
detailed_logger.save_logs()

# Plot charts
monitor.plot_metrics()

print("🎯 Reward Model training completed successfully!")
