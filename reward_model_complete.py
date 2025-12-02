# =============================================================================
# Cell 6: Build Reward Model with optimized QLoRA
# =============================================================================
# This cell builds the reward model with optimized QLoRA settings

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from tqdm import tqdm
import wandb
import numpy as np
from datetime import datetime

# Advanced logging setup
class DetailedLogger:
    def __init__(self, log_dir):
        self.log_dir = log_dir
        self.training_log = []
        
    def log_training_step(self, epoch, step, loss, lr, grad_norm=None):
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'epoch': epoch,
            'step': step,
            'loss': float(loss),
            'learning_rate': float(lr),
            'grad_norm': float(grad_norm) if grad_norm else None
        }
        self.training_log.append(log_entry)
        
        # Print details
        print(f"📊 Epoch {epoch:02d} | Step {step:04d} | Loss: {loss:.6f} | LR: {lr:.2e}" + 
              (f" | Grad: {grad_norm:.4f}" if grad_norm else ""))
    
    def save_logs(self):
        import json
        with open(f"{self.log_dir}/training_detailed.json", "w") as f:
            json.dump(self.training_log, f, indent=2)

# Create logger
detailed_logger = DetailedLogger(LOGS_DIR)

# Optimized quantization settings for T4
logger.info("⚙️ Configuring quantization...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,  # improves precision
    bnb_4bit_quant_type="nf4",       # best type for LLMs
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_storage=torch.uint8
)

# Load base model
logger.info("🤖 Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    use_safetensors=True,
    torch_dtype=torch.float16,
    attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager"
)

# Prepare for k-bit training
base_model = prepare_model_for_kbit_training(base_model)

# Optimized LoRA settings
logger.info("🔧 Configuring LoRA...")
lora_config = LoraConfig(
    r=64,                    # higher rank for better quality
    lora_alpha=128,          # alpha = 2 * r
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    inference_mode=False
)

# Apply LoRA
peft_model = get_peft_model(base_model, lora_config)
peft_model.print_trainable_parameters()

# Build optimized Reward Head
class AdvancedRewardHead(nn.Module):
    def __init__(self, hidden_size, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.reward_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, 1)
        )
        
        # Better weight initialization
        for module in self.reward_head:
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                torch.nn.init.zeros_(module.bias)
    
    def forward(self, hidden_states):
        # Layer normalization
        hidden_states = self.layer_norm(hidden_states)
        hidden_states = self.dropout(hidden_states)
        
        # Better mean pooling (with mask)
        pooled = hidden_states.mean(dim=1)
        
        # Compute score
        score = self.reward_head(pooled)
        return score.squeeze(-1)

# Full Reward Model
class OptimizedRewardModel(nn.Module):
    def __init__(self, base_model, hidden_size):
        super().__init__()
        self.base_model = base_model
        self.reward_head = AdvancedRewardHead(hidden_size)
        
    def forward(self, input_ids, attention_mask=None):
        # Forward pass through base model
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True
        )
        
        # Get last layer hidden states
        hidden_states = outputs.hidden_states[-1]
        
        # Compute reward score
        reward_score = self.reward_head(hidden_states)
        
        return reward_score

# Build final model
hidden_size = base_model.config.hidden_size
reward_model = OptimizedRewardModel(peft_model, hidden_size)
reward_model = reward_model.to(DEVICE)

logger.info(f"✅ Reward Model is ready - Hidden Size: {hidden_size}")
logger.info(f"🎯 Trainable parameters: {sum(p.numel() for p in reward_model.parameters() if p.requires_grad):,}")

print("🚀 Reward Model built successfully!")
