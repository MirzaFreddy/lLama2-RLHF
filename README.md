# 🚀 RLHF Project Full Usage Guide

This guide walks you through running the RLHF project for the Defect/Shame schema step by step.

## 📋 Prerequisites

### Hardware:

- **GPU**: NVIDIA T4 or better (minimum 16GB VRAM)
- **RAM**: 50GB+ (Google Colab Pro)
- **Disk**: 20GB+

### Software:

- Google Colab Pro
- Hugging Face account with access to Llama-2
- Data files stored in Google Drive

## 📁 Project Structure

```
rlhf_project/
├── data/
│   ├── decisions_for_rating.jsonl          # main data (12K samples)
│   ├── defect_shame_ranked_v2.jsonl        # ranked data
│   └── defect_shame_pairwise_v2.jsonl      # pairwise data (46K pairs)
├── checkpoints/                            # saved models
├── outputs/                                # results and plots
├── logs/                                   # logs
└── scripts/                                # project code
```

## 🔧 How to Run

### Step 1: Environment setup (Cell 1)

```python
# Run cell 1 in train.py
# Install dependencies (5–10 minutes)
```

**Notes:**

- Run this cell only once
- Wait until installation finishes
- If errors occur, restart the runtime

### Step 2: Connect Drive and configure paths (Cell 2)

```python
# Run cell 2 in train.py
# Mount Google Drive and set paths
```

**Required settings:**

1. Verify project path: `/content/drive/MyDrive/rlhf_project`
2. Put your Hugging Face token in Colab Secrets (key: `HF_TOKEN`)
3. Place data files inside the `data/` folder

### Step 3: Prepare data (Cells 3–4)

```python
# Run cells 3 and 4 in train.py
# Validate and split data
```

**Expected output:**

- ✅ All required data files are present
- 📊 Splits: 70% train, 15% val, 10% test, 5% holdout
- 💾 Split files are saved

### Step 4: Prepare tokenizer (Cell 5)

```python
# Run cell 5 in train.py
# Load the tokenizer and run a quick test
```

**Checks:**

- ✅ Tokenizer is ready — vocab_size: 32,000
- 🎯 Token count: 512
- 📝 A sample prompt is shown

### Step 5: Build the Reward Model (file: reward_model_complete.py)

```python
# Copy code from reward_model_complete.py into a new cell
# Run (about 5–10 minutes)
```

**Key points:**

- Base model loaded with QLoRA (4-bit)
- LoRA rank = 64 for better quality
- Multi-layer reward head for higher accuracy

### Step 6: Dataset and training pipeline (file: training_pipeline.py)

```python
# Copy code from training_pipeline.py into a new cell
# Run (about 2–3 minutes)
```

**Key settings:**

- Batch size: 4 (T4-friendly)
- Learning rate: 1e-4
- Epochs: 3

### Step 7: Main training (file: main_training.py)

```python
# Copy code from main_training.py into a new cell
# Run (about 2–4 hours)
```

**Monitoring:**

- 📊 Progress bar with real-time metrics
- 💾 Checkpoint per epoch
- 📈 Training plots at the end
- 🏆 Best model chosen by validation accuracy

### Step 8: Evaluation (file: evaluation_and_testing.py)

```python
# Copy code from evaluation_and_testing.py into a new cell
# Run after training completes
```

## 📊 Expected Results

### Successful training:

- **Training Accuracy**: > 75%
- **Validation Accuracy**: > 70%
- **Mean Margin**: > 0.5
- **Loss**: steadily decreasing

### Red flags:

- Accuracy around 50% (random performance)
- Loss flat or increasing
- Margin near zero

## 🔧 Troubleshooting

### Common issues:

1. **CUDA Out of Memory**

   ```python
   # reduce batch size
   BATCH_SIZE = 2  # instead of 4

   # or reduce max_length
   MAX_LENGTH = 256  # instead of 512
   ```

2. **Low accuracy (~50%)**

   - Check prompt formatting
   - Verify data splits
   - Increase epochs or adjust learning rate

3. **Loss is NaN or Infinity**

   ```python
   # lower the learning rate
   LEARNING_RATE = 5e-5  # instead of 1e-4

   # increase gradient clipping
   MAX_GRAD_NORM = 0.5  # instead of 1.0
   ```

4. **Slow data loading**
   - Reduce dataset cache_size
   - Lower DataLoader num_workers

## 📈 Performance Tuning

### For stronger GPUs (V100, A100):

```python
BATCH_SIZE = 8
MAX_LENGTH = 1024
lora_config.r = 128
```

### For weaker GPUs (K80, P100):

```python
BATCH_SIZE = 1
MAX_LENGTH = 256
lora_config.r = 32
```

## 💾 Saving and Loading

### Save trained model:

```python
# Models are saved to:
# /content/drive/MyDrive/rlhf_project/checkpoints/reward_model_training/
```

### Load a model:

```python
checkpoint = torch.load("path/to/checkpoint.pt")
reward_model.load_state_dict(checkpoint['model_state_dict'])
```

## 📞 Support

If you run into issues:

1. Check detailed logs
2. Inspect metrics JSON files
3. Review training plots

## 🎯 Next Step: PPO Training

After training the Reward Model:

1. Use it to fine-tune the base Llama-2
2. Implement the PPO algorithm
3. Run final evaluation on the holdout set

---

**Important**: This project is designed for scientific research and may require patience and careful tuning. If it doesn’t work on the first try, review settings and try again.
