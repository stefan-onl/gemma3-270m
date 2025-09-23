# Gemma3-270M Retrieval Training Guide

This guide explains how to train Gemma3-270M for retrieval/embedding and reranking tasks using MLX on Apple Silicon, based on the [Jina AI mlx-retrieval](https://github.com/jina-ai/mlx-retrieval/) approach.

## Overview

The retrieval training setup includes:
- **Retrieval-specific model architecture** with special tokens for query/document distinction
- **Multiple loss functions**: InfoNCE, NT-Xent, Triplet Loss, Contrastive Loss
- **Hard negative mining** for improved training
- **Data augmentation** techniques
- **Comprehensive evaluation** with standard retrieval metrics

## Key Differences from Language Modeling

| Aspect | Language Modeling | Retrieval Training |
|--------|------------------|-------------------|
| **Objective** | Predict next token | Generate embeddings for similarity |
| **Loss Function** | Cross-entropy | InfoNCE, NT-Xent, Triplet |
| **Special Tokens** | `<bos>`, `<eos>`, `<pad>` | `<unused0>` (query), `<unused1>` (document) |
| **Output** | Logits over vocabulary | Normalized embeddings |
| **Pooling** | Last token | Mean pooling over sequence |

## File Structure

```
gemma3-270m/
├── scripts/
│   ├── train_retrieval.py          # Main retrieval training script
│   ├── retrieval_losses.py         # Loss functions (InfoNCE, NT-Xent, etc.)
│   ├── retrieval_data_loader.py    # Data loading with hard negative mining
│   └── evaluate_retrieval.py       # Evaluation with retrieval metrics
├── configs/
│   └── retrieval_config.json       # Retrieval training configuration
├── data/
│   ├── retrieval_train.jsonl       # Training data (query-document pairs)
│   ├── retrieval_validation.jsonl  # Validation data
│   └── retrieval_test.jsonl        # Test data
└── outputs/retrieval/              # Model checkpoints and outputs
```

## Quick Start

### 1. Setup Environment

```bash
# Activate your virtual environment
source venv/bin/activate

# Install additional dependencies for retrieval
pip install scikit-learn
```

### 2. Generate Sample Data

```bash
# Generate sample retrieval training data
python3 scripts/retrieval_data_loader.py
```

This creates:
- `data/retrieval_train.jsonl` (1000 examples)
- `data/retrieval_validation.jsonl` (200 examples)  
- `data/retrieval_test.jsonl` (100 examples)

### 3. Start Training

```bash
# Train with default configuration
python3 scripts/train_retrieval.py --config configs/retrieval_config.json

# Train with custom data
python3 scripts/train_retrieval.py --config configs/retrieval_config.json --data-path ./data/my_retrieval_data.jsonl
```

### 4. Evaluate Model

```bash
# Evaluate on test data
python3 scripts/evaluate_retrieval.py --model_path ./outputs/retrieval/retrieval-checkpoint-1000 --test_data ./data/retrieval_test.jsonl
```

## Data Format

The retrieval training data should be in JSONL format with the following structure:

```json
{"query": "What is machine learning?", "document": "Machine learning is a subset of AI...", "label": 1}
{"query": "How does neural network work?", "document": "Neural networks are computing systems...", "label": 1}
{"query": "What is the weather today?", "document": "Machine learning algorithms can be...", "label": 0}
```

**Fields:**
- `query`: The search query text
- `document`: The document text to be retrieved
- `label`: 1 for positive pairs, 0 for negative pairs

## Configuration

### Key Parameters in `retrieval_config.json`:

```json
{
  "training": {
    "batch_size": 32,
    "gradient_accumulation_steps": 8,
    "learning_rate": 1e-4,
    "temperature": 0.05,
    "max_steps": 10000
  },
  "retrieval": {
    "loss_type": "infonce",
    "hard_negative_mining": true,
    "negative_samples": 4
  },
  "lora": {
    "rank": 16,
    "alpha": 32,
    "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"]
  }
}
```

## Loss Functions

### 1. InfoNCE (Information Noise Contrastive Estimation)
- **Use case**: General retrieval tasks
- **Advantage**: Works well with large batch sizes
- **Formula**: `L = -log(exp(sim(q,d+)/τ) / Σ exp(sim(q,d)/τ))`

### 2. NT-Xent (Normalized Temperature-scaled Cross Entropy)
- **Use case**: Symmetric retrieval (queries and documents are similar)
- **Advantage**: Symmetric loss function
- **Formula**: Similar to InfoNCE but symmetric

### 3. Triplet Loss
- **Use case**: When you have explicit positive/negative pairs
- **Advantage**: Direct optimization of relative distances
- **Formula**: `L = max(0, d(a,p) - d(a,n) + margin)`

### 4. Contrastive Loss
- **Use case**: Binary classification of query-document pairs
- **Advantage**: Simple and interpretable
- **Formula**: `L = y*d² + (1-y)*max(0, margin-d)²`

## Model Architecture Changes

### Special Tokens
- `<unused0>`: Marks query text
- `<unused1>`: Marks document text
- These tokens are preserved during embedding generation

### Embedding Generation
1. **Input Processing**: Add special tokens to distinguish queries from documents
2. **Forward Pass**: Process through LoRA-adapted transformer layers
3. **Pooling**: Mean pooling over sequence length (excluding special tokens)
4. **Normalization**: L2 normalization for cosine similarity

### LoRA Configuration
- **Target Modules**: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **Rank**: 16 (higher than language modeling for better adaptation)
- **Alpha**: 32 (scaling factor for LoRA weights)

## Training Tips

### 1. Batch Size and Gradient Accumulation
```json
{
  "batch_size": 32,
  "gradient_accumulation_steps": 8,
  "effective_batch_size": 256
}
```

### 2. Learning Rate Schedule
- Start with `1e-4` for LoRA training
- Use warmup for first 1000 steps
- Consider cosine annealing

### 3. Temperature Parameter
- Lower temperature (0.01-0.05): Sharper similarity distributions
- Higher temperature (0.1-0.2): Smoother similarity distributions

### 4. Hard Negative Mining
- Enable for better training efficiency
- Use 4-8 negative samples per positive pair
- Mine from same batch or larger document collection

## Evaluation Metrics

### Retrieval Metrics
- **Recall@K**: Fraction of relevant documents in top-K results
- **Precision@K**: Fraction of top-K results that are relevant
- **MRR**: Mean Reciprocal Rank of first relevant document
- **NDCG@K**: Normalized Discounted Cumulative Gain at K

### Example Results
```
recall@1: 0.4523
recall@5: 0.6789
recall@10: 0.7891
mrr: 0.5234
ndcg@5: 0.6123
ndcg@10: 0.6789
```

## Advanced Features

### 1. Hard Negative Mining
```python
# Enable in config
"retrieval": {
    "hard_negative_mining": true,
    "negative_samples": 4
}
```

### 2. Data Augmentation
```python
# Enable in data loader
data_loader = RetrievalDataLoader(
    train_file="data/retrieval_train.jsonl",
    data_augmentation=True
)
```

### 3. Multi-Task Learning
```python
# Use multiple loss functions
loss_fn = MultiTaskRetrievalLoss({
    "infonce": 1.0,
    "triplet": 0.5,
    "contrastive": 0.3
})
```

## Troubleshooting

### Common Issues

1. **Low Recall@1**
   - Increase batch size
   - Lower temperature parameter
   - Add more hard negatives

2. **Training Instability**
   - Reduce learning rate
   - Add gradient clipping
   - Check data quality

3. **Memory Issues**
   - Reduce batch size
   - Use gradient accumulation
   - Enable gradient checkpointing

### Performance Optimization

1. **Speed**: Use larger batch sizes with gradient accumulation
2. **Memory**: Enable mixed precision training
3. **Quality**: Use hard negative mining and data augmentation

## Comparison with Original Setup

| Feature | Original (LM) | Retrieval |
|---------|---------------|-----------|
| **Loss** | Cross-entropy | InfoNCE/NT-Xent |
| **Tokens** | `<bos>`, `<eos>` | `<unused0>`, `<unused1>` |
| **Output** | Vocabulary logits | Normalized embeddings |
| **Pooling** | Last token | Mean pooling |
| **Evaluation** | Perplexity, accuracy | Recall@K, MRR, NDCG |
| **Data** | Text sequences | Query-document pairs |

## Next Steps

1. **Fine-tune hyperparameters** based on your specific dataset
2. **Experiment with different loss functions** for your use case
3. **Add domain-specific data augmentation** techniques
4. **Implement advanced evaluation** with your specific metrics
5. **Deploy the model** for production retrieval tasks

## References

- [Jina AI mlx-retrieval](https://github.com/jina-ai/mlx-retrieval/)
- [MLX Documentation](https://ml-explore.github.io/mlx/)
- [Retrieval Evaluation Metrics](https://en.wikipedia.org/wiki/Information_retrieval#Evaluation_metrics)
