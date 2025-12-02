# ===============================================================================
# Cell 9: Reward Model Evaluation and Testing
# ===============================================================================
# This cell includes comprehensive tests for the reward model and preparation for PPO

import torch
import json
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import pandas as pd

def load_trained_reward_model(checkpoint_path, reward_model):
    """Load a trained reward model from a checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    reward_model.load_state_dict(checkpoint['model_state_dict'])
    reward_model.eval()
    logger.info(f"Model loaded from {checkpoint_path}")
    return reward_model

def comprehensive_evaluation(model, test_pairs, decisions_map, tokenizer):
    """Comprehensive evaluation of the reward model."""
    
    model.eval()
    results = {
        'predictions': [],
        'chosen_scores': [],
        'rejected_scores': [],
        'margins': [],
        'prompt_ids': []
    }
    logger.info("Starting comprehensive evaluation...")
    
    with torch.no_grad():
        for pair in tqdm(test_pairs, desc="Testing"):
            prompt_id = pair["prompt"]
            chosen = pair["chosen"]
            rejected = pair["rejected"]
               
            # Build inputs
            chosen_enc, _ = build_reward_input(prompt_id, chosen, decisions_map)
            rejected_enc, _ = build_reward_input(prompt_id, rejected, decisions_map)
            
            # Move to GPU
            chosen_enc = {k: v.to(DEVICE) for k, v in chosen_enc.items()}
            rejected_enc = {k: v.to(DEVICE) for k, v in rejected_enc.items()}
            
            # Predict scores
            chosen_score = model(chosen_enc["input_ids"], chosen_enc["attention_mask"])
            rejected_score = model(rejected_enc["input_ids"], rejected_enc["attention_mask"])
            
            # Store results
            chosen_score_val = chosen_score.cpu().item()
            rejected_score_val = rejected_score.cpu().item()
            
            results['chosen_scores'].append(chosen_score_val)
            results['rejected_scores'].append(rejected_score_val)
            results['margins'].append(chosen_score_val - rejected_score_val)
            results['predictions'].append(1 if chosen_score_val > rejected_score_val else 0)
            results['prompt_ids'].append(prompt_id)
    
    return results

def analyze_results(results):
    """Analyze evaluation results."""
    
    # Compute main metrics
    accuracy = np.mean(results['predictions'])
    margins = np.array(results['margins'])
    
    # Descriptive stats for margins
    margin_stats = {
        'mean': np.mean(margins),
        'std': np.std(margins),
        'min': np.min(margins),
        'max': np.max(margins),
        'median': np.median(margins),
        'q25': np.percentile(margins, 25),
        'q75': np.percentile(margins, 75)
    }
    
    # Score distribution analysis
    chosen_scores = np.array(results['chosen_scores'])
    rejected_scores = np.array(results['rejected_scores'])
    
    score_stats = {
        'chosen_mean': np.mean(chosen_scores),
        'chosen_std': np.std(chosen_scores),
        'rejected_mean': np.mean(rejected_scores),
        'rejected_std': np.std(rejected_scores)
    }
    
    logger.info(f"Evaluation Results:")
    logger.info(f"  Accuracy: {accuracy:.3f}")
    logger.info(f"  Mean Margin: {margin_stats['mean']:.3f} ± {margin_stats['std']:.3f}")
    logger.info(f"  Chosen Score: {score_stats['chosen_mean']:.3f} ± {score_stats['chosen_std']:.3f}")
    logger.info(f"  Rejected Score: {score_stats['rejected_mean']:.3f} ± {score_stats['rejected_std']:.3f}")
    
    return {
        'accuracy': accuracy,
        'margin_stats': margin_stats,
        'score_stats': score_stats
    }

def plot_evaluation_results(results, save_path):
    """Plot evaluation charts."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    chosen_scores = results['chosen_scores']
    rejected_scores = results['rejected_scores']
    margins = results['margins']
    
    # Score distribution
    axes[0,0].hist(chosen_scores, alpha=0.7, label='Chosen', bins=30, color='green')
    axes[0,0].hist(rejected_scores, alpha=0.7, label='Rejected', bins=30, color='red')
    axes[0,0].set_title('Score Distribution')
    axes[0,0].set_xlabel('Score')
    axes[0,0].set_ylabel('Frequency')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Margin distribution
    axes[0,1].hist(margins, bins=30, alpha=0.7, color='blue')
    axes[0,1].axvline(0, color='red', linestyle='--', label='Zero Margin')
    axes[0,1].set_title('Margin Distribution')
    axes[0,1].set_xlabel('Margin (Chosen - Rejected)')
    axes[0,1].set_ylabel('Frequency')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # Scores scatter plot
    axes[1,0].scatter(chosen_scores, rejected_scores, alpha=0.6)
    axes[1,0].plot([min(chosen_scores), max(chosen_scores)], 
                   [min(chosen_scores), max(chosen_scores)], 'r--', label='y=x')
    axes[1,0].set_title('Chosen vs Rejected Scores')
    axes[1,0].set_xlabel('Chosen Score')
    axes[1,0].set_ylabel('Rejected Score')
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    
    # Comparison box plot
    axes[1,1].boxplot([chosen_scores, rejected_scores], 
                      labels=['Chosen', 'Rejected'])
    axes[1,1].set_title('Score Comparison')
    axes[1,1].set_ylabel('Score')
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

# =============================================================================
# Run Evaluation
# =============================================================================

# Load test data
logger.info("Loading test data...")
test_pairs = []
with open(f"{DATA_DIR}/pairwise_test.jsonl", 'r', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            test_pairs.append(json.loads(line))

logger.info(f"Loaded {len(test_pairs):,} test pairs")

# Load the best model (assuming training is completed)
# best_model_path = f"{CHECKPOINTS_DIR}/reward_model_training/best_model_epoch_X.pt"
# reward_model = load_trained_reward_model(best_model_path, reward_model)

# Run evaluation (only if the model is trained)
# evaluation_results = comprehensive_evaluation(reward_model, test_pairs, decisions_map, tokenizer)
# analysis = analyze_results(evaluation_results)
# plot_evaluation_results(evaluation_results, f"{OUTPUTS_DIR}/evaluation_plots.png")

# Save results
# with open(f"{OUTPUTS_DIR}/evaluation_results.json", 'w') as f:
#     json.dump({
#         'test_accuracy': analysis['accuracy'],
#         'margin_stats': analysis['margin_stats'],
#         'score_stats': analysis['score_stats'],
#         'total_test_pairs': len(test_pairs)
#     }, f, indent=2)

print("Evaluation code is ready!")

# =============================================================================
# Quick test with a few manual samples
# =============================================================================

def quick_test_reward_model(model, decisions_map, tokenizer):
    """Quick test with a few samples."""
    
    model.eval()
    
    # Pick a few random samples
    sample_pairs = random.sample(test_pairs, 5)
    logger.info("Quick test with random samples:")
    
    with torch.no_grad():
        for i, pair in enumerate(sample_pairs, 1):
            prompt_id = pair["prompt"]
            chosen = pair["chosen"]
            rejected = pair["rejected"]
               
            # Get context
            decision_data = decisions_map[prompt_id]
            
            # Compute scores
            chosen_enc, _ = build_reward_input(prompt_id, chosen, decisions_map)
            rejected_enc, _ = build_reward_input(prompt_id, rejected, decisions_map)
            
            chosen_enc = {k: v.to(DEVICE) for k, v in chosen_enc.items()}
            rejected_enc = {k: v.to(DEVICE) for k, v in rejected_enc.items()}
            
            chosen_score = model(chosen_enc["input_ids"], chosen_enc["attention_mask"]).item()
            rejected_score = model(rejected_enc["input_ids"], rejected_enc["attention_mask"]).item()
            
            margin = chosen_score - rejected_score
            prediction = "Correct" if margin > 0 else "Incorrect"
            
            logger.info(f"\n--- Sample {i} ---")
            logger.info(f"Situation: {decision_data['situation'][:100]}...")
            logger.info(f"Chosen Score: {chosen_score:.3f}")
            logger.info(f"Rejected Score: {rejected_score:.3f}")
            logger.info(f"Margin: {margin:.3f}")
            logger.info(f"Prediction: {prediction}")

# Run quick test (if the model is trained)
# quick_test_reward_model(reward_model, decisions_map, tokenizer)

print("Evaluation section completed!")
