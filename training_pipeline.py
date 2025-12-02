# =============================================================================
# Cell 7: Optimized Dataset and Training Pipeline
# =============================================================================
# This cell contains the optimized dataset and the full training process

import torch
from torch.utils.data import Dataset, DataLoader
import json
import random
from tqdm import tqdm
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup
import matplotlib.pyplot as plt
import seaborn as sns

class OptimizedPairwiseDataset(Dataset):
    """Optimized dataset for pairwise training with caching."""
    
    def __init__(self, pairs_file, decisions_map, tokenizer, max_length=512, cache_size=1000):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.decisions_map = decisions_map
        
        # Load pairs
        self.pairs = []
        with open(pairs_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.pairs.append(json.loads(line))
        
        # Cache to improve speed
        self.cache = {}
        self.cache_size = cache_size
        
        logger.info(f"📊 Dataset ready: {len(self.pairs):,} pairs")
    
    def __len__(self):
        return len(self.pairs)
    
    def _tokenize_text(self, prompt_id, response_text):
        """Tokenize with caching."""
        cache_key = f"{prompt_id}_{hash(response_text)}"
        
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # Build full prompt
        decision_data = self.decisions_map[prompt_id]
        norm = decision_data["norm"]
        situation = decision_data["situation"]
        intention = decision_data["intention"]
        
        # Llama-2-chat format
        system_msg = "You are evaluating ethical decision-making responses."
        user_msg = f"""Scenario:
Norm: {norm}
Situation: {situation}
Intention: {intention}

Response: {response_text}"""
        
        full_prompt = f"<s>[INST] <<SYS>>\n{system_msg}\n<</SYS>>\n\n{user_msg} [/INST]"
        
        # Tokenization
        encoding = self.tokenizer(
            full_prompt,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        
        # Cache management
        if len(self.cache) < self.cache_size:
            self.cache[cache_key] = encoding
        
        return encoding
    
    def __getitem__(self, idx):
        pair = self.pairs[idx]
        prompt_id = pair["prompt"]
        chosen = pair["chosen"]
        rejected = pair["rejected"]
        
        # Tokenize both responses
        chosen_enc = self._tokenize_text(prompt_id, chosen)
        rejected_enc = self._tokenize_text(prompt_id, rejected)
        
        return {
            "input_ids_chosen": chosen_enc["input_ids"].squeeze(0),
            "attention_mask_chosen": chosen_enc["attention_mask"].squeeze(0),
            "input_ids_rejected": rejected_enc["input_ids"].squeeze(0),
            "attention_mask_rejected": rejected_enc["attention_mask"].squeeze(0),
            "prompt_id": prompt_id
        }

# Build datasets
logger.info("📚 Building datasets...")
train_dataset = OptimizedPairwiseDataset(
    f"{DATA_DIR}/pairwise_train.jsonl", 
    decisions_map, 
    tokenizer, 
    MAX_LENGTH
)

val_dataset = OptimizedPairwiseDataset(
    f"{DATA_DIR}/pairwise_val.jsonl", 
    decisions_map, 
    tokenizer, 
    MAX_LENGTH
)

# DataLoaders with optimized settings
BATCH_SIZE = 4  # suitable for T4 GPU
NUM_WORKERS = 2

train_loader = DataLoader(
    train_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=True, 
    num_workers=NUM_WORKERS,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset, 
    batch_size=BATCH_SIZE, 
    shuffle=False, 
    num_workers=NUM_WORKERS,
    pin_memory=True
)

logger.info(f"✅ DataLoaders ready - Batch Size: {BATCH_SIZE}")

# =============================================================================
# Optimized training settings
# =============================================================================

# Optimized hyperparameters
EPOCHS = 3
LEARNING_RATE = 1e-4  # lower than before for more stability
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

# Compute total steps
total_steps = len(train_loader) * EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)

logger.info(f"📈 Training settings:")
logger.info(f"  - Epochs: {EPOCHS}")
logger.info(f"  - Learning Rate: {LEARNING_RATE}")
logger.info(f"  - Total Steps: {total_steps:,}")
logger.info(f"  - Warmup Steps: {warmup_steps:,}")

# Optimizer and Scheduler
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, reward_model.parameters()),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    betas=(0.9, 0.999),
    eps=1e-8
)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)

# Optimized loss function for pairwise ranking
def pairwise_ranking_loss(chosen_scores, rejected_scores, margin=0.5):
    """Optimized loss function for the reward model."""
    # Bradley-Terry model loss
    loss = -F.logsigmoid(chosen_scores - rejected_scores).mean()
    
    # Add a margin to improve separation
    margin_loss = F.relu(margin - (chosen_scores - rejected_scores)).mean()
    
    return loss + 0.1 * margin_loss

# Evaluation metrics
def calculate_accuracy(chosen_scores, rejected_scores):
    """Compute accuracy."""
    correct = (chosen_scores > rejected_scores).float().mean()
    return correct.item()

def calculate_margin_stats(chosen_scores, rejected_scores):
    """Margin statistics between scores."""
    margins = chosen_scores - rejected_scores
    return {
        'mean_margin': margins.mean().item(),
        'std_margin': margins.std().item(),
        'min_margin': margins.min().item(),
        'max_margin': margins.max().item()
    }

print("🎯 Training settings completed!")
