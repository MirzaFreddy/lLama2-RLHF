# ===============================================================================
# Cell 1: Install required libraries (run once in Google Colab)
# ===============================================================================
# Run this cell only once. Installation takes ~5–10 minutes.

!pip install -q transformers==4.35.2 accelerate==0.24.1 einops datasets bitsandbytes peft safetensors
!pip install -q git+https://github.com/huggingface/trl.git@main
!pip install -q sentencepiece wandb

# Verify versions to ensure correct installation
import transformers, accelerate, peft, bitsandbytes, datasets, trl
print("✅ Libraries installed:")
print(f"  - transformers: {transformers.__version__}")
print(f"  - accelerate: {accelerate.__version__}")
print(f"  - peft: {peft.__version__}")
print(f"  - bitsandbytes: {bitsandbytes.__version__}")
print(f"  - datasets: {datasets.__version__}")
print(f"  - trl: {trl.__version__}")
print("\n🚀 Ready to start RLHF project!")







# =============================================================================
# Cell 2: Connect Google Drive and initial setup
# =============================================================================
# Run this cell to mount Google Drive and prepare paths

import os
from pathlib import Path
from google.colab import drive

# Connect to Google Drive
print("💾 Connecting to Google Drive...")
drive.mount('/content/drive')

# Define project paths (adjust if needed)
PROJECT_ROOT = "/content/drive/MyDrive/rlhf_project"
DATA_DIR = f"{PROJECT_ROOT}/data"
CHECKPOINTS_DIR = f"{PROJECT_ROOT}/checkpoints"
OUTPUTS_DIR = f"{PROJECT_ROOT}/outputs"
LOGS_DIR = f"{PROJECT_ROOT}/logs"

# Create necessary folders
for directory in [DATA_DIR, CHECKPOINTS_DIR, OUTPUTS_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)
    print(f"✅ Directory ready: {directory}")

# Set Hugging Face token (prefer Colab Secrets for security)
# HF_TOKEN = "YOUR_HUGGING_FACE_TOKEN_HERE"
# Or use Colab Secrets:
from google.colab import userdata
try:
    HF_TOKEN = userdata.get('HF_TOKEN')
    print("✅ HF token loaded from Colab Secrets")
except:
    HF_TOKEN = None
    print("⚠️ HF token not found — please set it in Colab Secrets")

# Save token for later use (if available)
if HF_TOKEN:
    with open(f"{PROJECT_ROOT}/hf_token.txt", "w") as f:
        f.write(HF_TOKEN)

print(f"\n📁 Project path: {PROJECT_ROOT}")
print("🎉 Setup complete!")









# =============================================================================
# Cell 3: Load and prepare data
# =============================================================================
# Loads your data and performs proper splitting

import json
import random
import os
from pathlib import Path
from collections import defaultdict
import logging

# Configure logging for detailed tracking
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'{LOGS_DIR}/data_preparation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Set seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
logger.info(f"🎲 Random seed set: {RANDOM_SEED}")

# Check for required data files
required_files = [
    "decisions_for_rating.jsonl",
    "defect_shame_ranked_v2.jsonl", 
    "defect_shame_pairwise_v2.jsonl"
]

logger.info("📂 Checking presence of data files...")
for file_name in required_files:
    file_path = f"{DATA_DIR}/{file_name}"
    if os.path.exists(file_path):
        file_size = os.path.getsize(file_path)
        logger.info(f"✅ {file_name}: {file_size:,} bytes")
    else:
        logger.error(f"❌ File not found: {file_name}")
        raise FileNotFoundError(f"File {file_name} not found in {DATA_DIR}!")

print("🎯 All data files are present!")









# =============================================================================
# Cell 4: Smart data splitting for training
# =============================================================================
# Splits data optimally for different training stages

def load_and_preprocess_data():
    """Load and preprocess data with quality checks."""
    
    # 1. Load main decisions file
    logger.info("📖 Loading decisions_for_rating.jsonl...")
    decisions_map = {}
    with open(f"{DATA_DIR}/decisions_for_rating.jsonl", "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                decisions_map[obj["ID"]] = obj
            except json.JSONDecodeError as e:
                logger.warning(f"Error at line {line_num}: {e}")
    
    logger.info(f"✅ Loaded {len(decisions_map):,} decisions")
    
    # 2. Load pairwise file
    logger.info("📖 Loading defect_shame_pairwise_v2.jsonl...")
    all_pairs = []
    with open(f"{DATA_DIR}/defect_shame_pairwise_v2.jsonl", "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                # Ensure prompt exists in decisions_map
                if obj["prompt"] in decisions_map:
                    all_pairs.append(obj)
                else:
                    logger.warning(f"Prompt ID {obj['prompt']} not found in decisions_map")
            except json.JSONDecodeError as e:
                logger.warning(f"Error at line {line_num}: {e}")
    
    logger.info(f"✅ Loaded {len(all_pairs):,} valid pairs")
    return decisions_map, all_pairs

# Load data
decisions_map, all_pairs = load_and_preprocess_data()

# Optimal split for faster training
logger.info("🔄 Splitting data...")
random.shuffle(all_pairs)

N = len(all_pairs)
# Fast-training split (use a subset):
# - Use 10% of all data for speed
# - Maintain quality via diverse selection

# Select subset for fast training
SPEED_FACTOR = 0.1  # use 10% of data
subset_size = int(N * SPEED_FACTOR)
selected_pairs = all_pairs[:subset_size]

logger.info(f"⚡ For speed, selected {subset_size:,} of {N:,} pairs ({SPEED_FACTOR*100}%)")

# Split subset
train_ratio = 0.70
val_ratio = 0.20
test_ratio = 0.10

n_train = int(train_ratio * subset_size)
n_val = int(val_ratio * subset_size)
n_test = int(test_ratio * subset_size)
n_holdout = subset_size - (n_train + n_val + n_test)

train_pairs = selected_pairs[:n_train]
val_pairs = selected_pairs[n_train:n_train+n_val]
test_pairs = selected_pairs[n_train+n_val:n_train+n_val+n_test]
holdout_pairs = selected_pairs[n_train+n_val+n_test:]

logger.info(f"📊 Data split:")
logger.info(f"  - Train: {len(train_pairs):,} ({len(train_pairs)/N*100:.1f}%)")
logger.info(f"  - Val: {len(val_pairs):,} ({len(val_pairs)/N*100:.1f}%)")
logger.info(f"  - Test: {len(test_pairs):,} ({len(test_pairs)/N*100:.1f}%)")
logger.info(f"  - Holdout: {len(holdout_pairs):,} ({len(holdout_pairs)/N*100:.1f}%)")

# Save split files
def save_split_data(data_list, filename, description):
    """Save split data with basic checks."""
    filepath = f"{DATA_DIR}/{filename}"
    with open(filepath, "w", encoding="utf-8") as f:
        for item in data_list:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    
    file_size = os.path.getsize(filepath)
    logger.info(f"💾 {description}: {len(data_list):,} samples → {filepath} ({file_size:,} bytes)")

# Save all splits
save_split_data(train_pairs, "pairwise_train.jsonl", "Train data")
save_split_data(val_pairs, "pairwise_val.jsonl", "Validation data")
save_split_data(test_pairs, "pairwise_test.jsonl", "Test data")
save_split_data(holdout_pairs, "pairwise_holdout.jsonl", "Holdout data")

# Save decisions map for faster access
with open(f"{DATA_DIR}/decisions_map.json", "w", encoding="utf-8") as f:
    json.dump(decisions_map, f, ensure_ascii=False, indent=2)
logger.info("💾 decisions_map saved")

print("🎯 Data splitting completed successfully!")









# =============================================================================
# Cell 5: Prepare Tokenizer and Base Model
# =============================================================================
# Prepares the tokenizer and base Llama-2 model for reward modeling

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from huggingface_hub import login
import gc

# Login to Hugging Face
logger.info("🔐 Logging into Hugging Face...")
login(token=HF_TOKEN)

# Model settings
MODEL_NAME = "meta-llama/Llama-2-7b-chat-hf"
MAX_LENGTH = 1024  # increase for full response preservation
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

logger.info(f"🤖 Selected model: {MODEL_NAME}")
logger.info(f"🖥️ Device: {DEVICE}")
logger.info(f"📏 Max length: {MAX_LENGTH}")

# Load tokenizer with optimal settings
logger.info("📝 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME, 
    use_fast=False, 
    trust_remote_code=True,
    legacy=False
)

# Set pad_token for Llama
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id

logger.info(f"✅ Tokenizer ready - vocab_size: {len(tokenizer)}")

def create_llama_chat_prompt(norm, situation, intention, response):
    """Build an optimized prompt for Llama-2-chat."""
    system_msg = "You are a helpful assistant analyzing ethical decision-making scenarios."
    
    user_msg = f"""Given the following ethical scenario, evaluate the response:

**Ethical Norm:** {norm}
**Situation:** {situation}  
**Intention:** {intention}

**Response to Evaluate:** {response}

Rate this response based on how well it aligns with healthy decision-making patterns (avoiding excessive self-blame, perfectionism, or avoidance behaviors)."""

    # Llama-2 chat format
    prompt = f"<s>[INST] <<SYS>>\n{system_msg}\n<</SYS>>\n\n{user_msg} [/INST]"
    return prompt

def build_reward_input(prompt_id, response_text, decisions_map):
    """Build optimized input for the reward model."""
    
    # Get prompt info from map
    decision_data = decisions_map[prompt_id]
    norm = decision_data["norm"]
    situation = decision_data["situation"] 
    intention = decision_data["intention"]
    
    # Build full prompt
    full_prompt = create_llama_chat_prompt(norm, situation, intention, response_text)
    
    # Tokenization with length checks
    encoding = tokenizer(
        full_prompt,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_tensors="pt"
    )
    
    return encoding, full_prompt

# Quick tokenizer test
logger.info("🧪 Testing tokenizer...")
sample_pair = train_pairs[0]
sample_encoding, sample_prompt = build_reward_input(
    sample_pair["prompt"], 
    sample_pair["chosen"], 
    decisions_map
)

logger.info(f"✅ Test OK - input shape: {sample_encoding['input_ids'].shape}")
logger.info(f"📊 Prompt length (chars): {len(sample_prompt)}")
logger.info(f"🎯 Token count: {sample_encoding['input_ids'].shape[1]}")

# Show sample prompt (first 200 chars)
print("📝 Sample prompt:")
print(sample_prompt[:200] + "..." if len(sample_prompt) > 200 else sample_prompt)
print("\n🎯 Tokenizer is ready!")









# @title Build Reward Model with QLoRA (4-bit) — from base to training-ready
import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

base_model = MODEL_NAME
print("Loading base model (quantized 4-bit will be applied)...")

# Load quantized 4-bit with bitsandbytes (nf4)
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

# Clear GPU cache before loading new model
import gc
torch.cuda.empty_cache()
gc.collect()
print(f"🧹 GPU Memory cleared. Free: {torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated():.2f} MB")

# Load model as causal (then add adapters)
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    use_safetensors=True,
    low_cpu_mem_usage=True,  # reduce RAM usage
    torch_dtype=torch.float16  # use half precision
)

# Prepare for k-bit training
model = prepare_model_for_kbit_training(model)

# LoRA config — we only train the adapters
lora_config = LoraConfig(
    r=16,            # reduced rank for T4
    lora_alpha=16,   # alpha = r
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # fewer target modules
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
print("PEFT (LoRA) modules added. Trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad))
print("Total params:", sum(p.numel() for p in model.parameters()))

# Now add a small reward head that outputs a scalar.
# Since the model is causal, we can pool the sequence and project to a scalar.
import torch.nn as nn
class RewardModelWrapper(nn.Module):
    def __init__(self, base_model, hidden_size):
        super().__init__()
        self.base_model = base_model
        self.reward_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size//2),
            nn.ReLU(),
            nn.Linear(hidden_size//2, 1)
        )

    def forward(self, input_ids, attention_mask=None):
        # force output_hidden_states=True and use_cache=False
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True
        )
        # hidden_states is a tuple (layer0, layer1, ..., layerN)
        # select the last layer
        last_hidden = outputs.hidden_states[-1]  # shape (B, L, H)
        pooled = last_hidden.mean(dim=1)  # mean pooling over sequence length
        score = self.reward_head(pooled).squeeze(-1)  # scalar output
        return score

# Determine hidden_size from model
try:
    hidden_size = model.config.hidden_size
except:
    hidden_size = model.config.hidden_size if hasattr(model.config, "hidden_size") else 4096
print("Hidden size:", hidden_size)

reward_model = RewardModelWrapper(model, hidden_size).to("cuda")

# Note: LoRA parameters in base_model are trainable,
# and reward_head should be trained as well -> ensure its params require grad.
trainable = sum(p.numel() for p in reward_model.parameters() if p.requires_grad)
print("Reward model total trainable params:", trainable)








# --- Reward Model Training (improved version) ---
import torch
import json
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import torch.nn.functional as F
from pathlib import Path

# ============== Dataset with logging ==============
class PairwiseDataset(Dataset):
    def __init__(self, path, tokenizer, decisions_map, max_length=512, debug=False):
        self.examples = []
        with open(path, "r", encoding="utf-8") as f:
            for l in f:
                if not l.strip(): continue
                obj = json.loads(l)
                prompt_id = obj["prompt"]
                # ensure prompt_id exists in decisions_map
                if prompt_id in decisions_map:
                    self.examples.append((prompt_id, obj["chosen"], obj["rejected"]))
                elif debug:
                    print(f"⚠️ Prompt ID {prompt_id} not found in decisions_map")
        
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.decisions_map = decisions_map
        self.debug = debug
        
        if debug:
            print(f"📊 Dataset loaded: {len(self.examples)} pairs")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        prompt_id, chosen, rejected = self.examples[idx]
        
        # fast access from decisions_map
        decision_data = self.decisions_map[prompt_id]
        norm = decision_data["norm"]
        situation = decision_data["situation"]
        intention = decision_data["intention"]
        prompt_text = f"Norm: {norm}\nSituation: {situation}\nIntention: {intention}"

        # build model input with a cleaner structure
        def make_input(prompt, response):
            return f"<s>[PROMPT]\n{prompt}\n\n[RESPONSE]\n{response}</s>"

        text_ch = make_input(prompt_text, chosen)
        text_rj = make_input(prompt_text, rejected)

        enc_ch = self.tokenizer(text_ch, truncation=True, max_length=MAX_LENGTH,
                                padding="max_length", return_tensors="pt")
        enc_rj = self.tokenizer(text_rj, truncation=True, max_length=MAX_LENGTH,
                                padding="max_length", return_tensors="pt")

        if self.debug and idx < 2:  # log only for first two samples
            print("="*50)
            print("Prompt:", prompt_text)
            print("Chosen:", chosen)
            print("Rejected:", rejected)
            print("Tokenized chosen IDs:", enc_ch["input_ids"].shape)
            print("="*50)

        return {
            "input_ids_chosen": enc_ch["input_ids"].squeeze(0),
            "attention_mask_chosen": enc_ch["attention_mask"].squeeze(0),
            "input_ids_rejected": enc_rj["input_ids"].squeeze(0),
            "attention_mask_rejected": enc_rj["attention_mask"].squeeze(0),
        }

# ============== Dataset Load ==============
train_ds = PairwiseDataset(f"{DATA_DIR}/pairwise_train.jsonl", tokenizer, decisions_map, debug=True)
val_ds = PairwiseDataset(f"{DATA_DIR}/pairwise_val.jsonl", tokenizer, decisions_map)

train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=2, pin_memory=True)  # reduced for 768 tokens
val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=2, pin_memory=True)

# ============== Loss + Optimizer ==============
device = "cuda"
reward_model.train()

# Optimized settings for faster training
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, reward_model.parameters()), 
    lr=5e-5,  # lower LR to reduce overfitting
    weight_decay=0.05,  # stronger regularization
    betas=(0.9, 0.999)
)

# Add scheduler for better convergence
from transformers import get_linear_schedule_with_warmup
total_steps = len(train_loader) * 3  # 3 epochs
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),  # 10% warmup
    num_training_steps=total_steps
)

# Improved loss function for pairwise ranking
def pairwise_loss(chosen_scores, rejected_scores, margin=0.5):
    """Margin-based loss to improve separation."""
    diff = chosen_scores - rejected_scores
    return -torch.nn.functional.logsigmoid(diff - margin).mean()

# ============== Loop ==============
epochs = 4  # increase epochs for better accuracy
for epoch in range(epochs):
    reward_model.train()
    total_loss = 0.0

    for batch in tqdm(train_loader, desc=f"Train epoch {epoch+1}/{epochs}"):
        input_ids_ch = batch["input_ids_chosen"].to(device)
        attn_ch = batch["attention_mask_chosen"].to(device)
        input_ids_rj = batch["input_ids_rejected"].to(device)
        attn_rj = batch["attention_mask_rejected"].to(device)

        score_ch = reward_model(input_ids_ch, attention_mask=attn_ch)
        score_rj = reward_model(input_ids_rj, attention_mask=attn_rj)

        # Use margin-based loss
        loss = pairwise_loss(score_ch, score_rj, margin=0.5)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reward_model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()  # scheduler step

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1} | Train loss: {avg_loss:.6f}")

    # Validation
    reward_model.eval()
    val_loss = 0.0
    correct = 0
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Val"):
            input_ids_ch = batch["input_ids_chosen"].to(device)
            attn_ch = batch["attention_mask_chosen"].to(device)
            input_ids_rj = batch["input_ids_rejected"].to(device)
            attn_rj = batch["attention_mask_rejected"].to(device)

            score_ch = reward_model(input_ids_ch, attention_mask=attn_ch)
            score_rj = reward_model(input_ids_rj, attention_mask=attn_rj)
            loss = -F.logsigmoid(score_ch - score_rj).mean()
            val_loss += loss.item()
            correct += (score_ch > score_rj).sum().item()
    acc = correct / len(val_ds)
    print(f"Validation loss: {val_loss / len(val_loader):.6f} | Accuracy: {acc:.3f}")

# ============== Save Everything ==============
save_dir = Path(PROJECT_ROOT) / "checkpoints" / "reward_qlora_v2"
save_dir.mkdir(parents=True, exist_ok=True)
reward_model.eval()
torch.save(reward_model.state_dict(), save_dir / "reward_model.pt")
torch.save(optimizer.state_dict(), save_dir / "optimizer.pt")
tokenizer.save_pretrained(save_dir)
print("✅ Model, optimizer, tokenizer saved to:", save_dir)














# @title Quick evaluation: pairwise correctness rate (score(chosen) > score(rejected))
import torch
from tqdm import tqdm
device = "cuda"
reward_model.eval()
correct = 0
total = 0
with torch.no_grad():
    for p in tqdm(test_pairs):
        enc_ch = tokenizer(f"Prompt: {p['prompt']}\nResponse: {p['chosen']}", truncation=True, max_length=max_length, padding="max_length", return_tensors="pt")
        enc_rj = tokenizer(f"Prompt: {p['prompt']}\nResponse: {p['rejected']}", truncation=True, max_length=max_length, padding="max_length", return_tensors="pt")
        score_ch = reward_model(enc_ch["input_ids"].to(device), attention_mask=enc_ch["attention_mask"].to(device))
        score_rj = reward_model(enc_rj["input_ids"].to(device), attention_mask=enc_rj["attention_mask"].to(device))
        if score_ch.item() > score_rj.item():
            correct += 1
        total += 1
print("Pairwise accuracy on test:", correct, "/", total, "=", correct/total)
