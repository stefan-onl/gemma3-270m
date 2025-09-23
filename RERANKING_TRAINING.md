# Gemma3-270M Reranking Training Guide

This guide explains how to train Gemma3-270M for reranking tasks using MLX on Apple Silicon. Reranking takes a query and a set of candidate documents and ranks them by relevance.

## Overview

The reranking training setup includes:
- **Reranking-specific model architecture** with query-document interaction
- **Multiple loss functions**: Pairwise, Listwise (ListNet, ListMLE), Pointwise
- **Flexible ranking strategies** for different use cases
- **Comprehensive evaluation** with standard reranking metrics
- **Negative sampling** and hard negative mining

## Key Differences from Retrieval

| Aspect | Retrieval | Reranking |
|--------|-----------|-----------|
| **Input** | Query + single document | Query + list of documents |
| **Output** | Similarity score | Relevance score for each document |
| **Objective** | Find relevant documents | Rank documents by relevance |
| **Loss Function** | InfoNCE, NT-Xent | Pairwise, Listwise, Pointwise |
| **Special Tokens** | `<unused0>`, `<unused1>` | `<unused0>`, `<unused1>`, `<unused2>` |
| **Evaluation** | Recall@K, MRR | NDCG, MAP, Ranking accuracy |

## File Structure

```
gemma3-270m/
├── scripts/
│   ├── train_reranking.py          # Main reranking training script
│   ├── reranking_data_loader.py    # Data loading for reranking
│   └── evaluate_reranking.py       # Evaluation with reranking metrics
├── configs/
│   └── reranking_config.json       # Reranking training configuration
├── data/
│   ├── reranking_train.jsonl       # Training data (query + document lists)
│   ├── reranking_validation.jsonl  # Validation data
│   └── reranking_test.jsonl        # Test data
└── outputs/reranking/              # Model checkpoints and outputs
```

## Quick Start

### 1. Setup Environment

```bash
# Activate your virtual environment
source venv/bin/activate

# Install additional dependencies for reranking
pip install scikit-learn
```

### 2. Generate Sample Data

```bash
# Generate sample reranking training data
python3 scripts/reranking_data_loader.py
```

This creates:
- `data/reranking_train.jsonl` (500 examples)
- `data/reranking_validation.jsonl` (100 examples)  
- `data/reranking_test.jsonl` (50 examples)

### 3. Start Training

```bash
# Train with default configuration
python3 scripts/train_reranking.py --config configs/reranking_config.json

# Train with custom data
python3 scripts/train_reranking.py --config configs/reranking_config.json --data-path ./data/my_reranking_data.jsonl
```

### 4. Evaluate Model

```bash
# Evaluate on test data
python3 scripts/evaluate_reranking.py --model_path ./outputs/reranking/reranking-checkpoint-500 --test_data ./data/reranking_test.jsonl
```

## Data Format

The reranking training data should be in JSONL format with the following structure:

```json
{
  "query": "What is machine learning?",
  "documents": [
    "Machine learning is a subset of AI that focuses on algorithms...",
    "Machine learning algorithms can be supervised, unsupervised...",
    "The weather today is sunny with a chance of rain...",
    "Deep learning is a subset of machine learning..."
  ],
  "relevance_scores": [4, 3, 0, 4]
}
```

**Fields:**
- `query`: The search query text
- `documents`: List of candidate documents to rank
- `relevance_scores`: List of relevance scores (0-4, higher = more relevant)

## Configuration

### Key Parameters in `reranking_config.json`:

```json
{
  "training": {
    "batch_size": 16,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-5,
    "max_steps": 5000
  },
  "reranking": {
    "loss_type": "listwise",
    "listwise_type": "listnet",
    "margin": 1.0,
    "temperature": 1.0
  },
  "data": {
    "max_query_length": 128,
    "max_doc_length": 256,
    "max_documents_per_query": 10
  }
}
```

## Loss Functions

### 1. Pairwise Ranking Loss
- **Use case**: When you have explicit positive/negative pairs
- **Formula**: `L = max(0, margin - (pos_score - neg_score))`
- **Advantage**: Direct optimization of relative rankings

### 2. Listwise Ranking Loss

#### ListNet
- **Use case**: General reranking with multiple relevance levels
- **Formula**: Cross-entropy between score and label distributions
- **Advantage**: Considers entire ranking list

#### ListMLE
- **Use case**: When you have ground truth rankings
- **Formula**: Maximum likelihood estimation of ranking
- **Advantage**: Direct optimization of ranking likelihood

### 3. Pointwise Ranking Loss
- **Use case**: Regression or classification of relevance scores
- **Types**: MSE, MAE, BCE
- **Advantage**: Simple and interpretable

## Model Architecture

### Special Tokens
- `<unused0>`: Marks query text
- `<unused1>`: Marks document text  
- `<unused2>`: Separates query and document

### Input Format
```
[query_special] [query_tokens] [sep_special] [doc_special] [doc_tokens]
```

### Forward Pass
1. **Concatenation**: Query and document with special tokens
2. **Processing**: Through LoRA-adapted transformer layers
3. **Pooling**: Mean pooling over sequence length
4. **Scoring**: Linear head to get relevance score

### Reranking Head
- **Input**: Pooled representation (hidden_size)
- **Output**: Single relevance score
- **Activation**: None (raw score)

## Training Strategies

### 1. Batch Size and Memory
```json
{
  "batch_size": 16,
  "gradient_accumulation_steps": 4,
  "effective_batch_size": 64
}
```

### 2. Learning Rate
- Start with `2e-5` for LoRA training
- Use warmup for first 500 steps
- Consider cosine annealing

### 3. Document Sampling
- **Max documents per query**: 10 (adjust based on memory)
- **Negative sampling**: Add irrelevant documents
- **Hard negative mining**: Focus on challenging examples

## Evaluation Metrics

### Reranking Metrics
- **NDCG@K**: Normalized Discounted Cumulative Gain at K
- **MAP@K**: Mean Average Precision at K
- **MRR**: Mean Reciprocal Rank
- **Precision@K**: Fraction of top-K results that are relevant
- **Recall@K**: Fraction of relevant results in top-K

### Ranking Quality Metrics
- **Ranking Accuracy**: Fraction of correctly ranked pairs
- **Ranking Correlation**: Spearman correlation between predicted and true rankings

### Example Results
```
ndcg@5: 0.7234
ndcg@10: 0.7891
map@5: 0.6789
map@10: 0.7123
mrr: 0.7456
ranking_accuracy: 0.8234
ranking_correlation: 0.7891
```

## Advanced Features

### 1. Ranking Strategies
```python
# In config
"reranking": {
    "ranking_strategy": "relevance_based"  # or "random", "score_based"
}
```

### 2. Negative Sampling
```python
# In data loader
data_loader = RerankingDataLoader(
    train_file="data/reranking_train.jsonl",
    negative_sampling=True,
    hard_negative_ratio=0.5
)
```

### 3. Multi-Task Learning
```python
# Combine different loss functions
loss_weights = {
    "pairwise": 0.6,
    "listwise": 0.4
}
```

## Comparison with Retrieval

| Feature | Retrieval | Reranking |
|---------|-----------|-----------|
| **Input** | Query + single doc | Query + document list |
| **Output** | Similarity score | Relevance score per doc |
| **Loss** | InfoNCE, NT-Xent | Pairwise, Listwise, Pointwise |
| **Special Tokens** | 2 (`<unused0>`, `<unused1>`) | 3 (`<unused0>`, `<unused1>`, `<unused2>`) |
| **Pooling** | Mean over sequence | Mean over sequence |
| **Head** | None (embeddings) | Linear (relevance score) |
| **Evaluation** | Recall@K, MRR | NDCG, MAP, Ranking accuracy |

## Use Cases

### 1. Search Result Reranking
- **Input**: Query + top-100 search results
- **Output**: Reranked results by relevance
- **Loss**: Listwise (ListNet)

### 2. Recommendation Reranking
- **Input**: User query + candidate items
- **Output**: Items ranked by relevance
- **Loss**: Pairwise

### 3. Question Answering
- **Input**: Question + candidate answers
- **Output**: Answers ranked by correctness
- **Loss**: Pointwise (MSE)

### 4. Document Ranking
- **Input**: Query + document collection
- **Output**: Documents ranked by relevance
- **Loss**: Listwise (ListMLE)

## Troubleshooting

### Common Issues

1. **Low NDCG@5**
   - Increase batch size
   - Use ListNet loss
   - Add more hard negatives

2. **Memory Issues**
   - Reduce max_documents_per_query
   - Use gradient accumulation
   - Enable gradient checkpointing

3. **Training Instability**
   - Reduce learning rate
   - Add gradient clipping
   - Check data quality

### Performance Optimization

1. **Speed**: Use larger batch sizes with gradient accumulation
2. **Memory**: Reduce max_documents_per_query
3. **Quality**: Use hard negative mining and proper ranking strategies

## Expected Performance

Based on similar setups, you should see:
- **Training Speed**: 2000-3000 examples/sec on M3 Ultra
- **Memory Usage**: ~12GB with 10 docs per query
- **Metrics**: NDCG@5: 0.72+, MAP@5: 0.68+, MRR: 0.74+

## Next Steps

1. **Choose Loss Function**: Start with ListNet for general reranking
2. **Tune Hyperparameters**: Adjust batch size, learning rate, temperature
3. **Add Your Data**: Replace sample data with your domain-specific examples
4. **Experiment with Strategies**: Try different ranking and sampling strategies
5. **Deploy**: Use the trained model for production reranking tasks

## References

- [Learning to Rank for Information Retrieval](https://link.springer.com/book/10.1007/978-3-642-14267-3)
- [ListNet: A Learning to Rank Method](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/)
- [MLX Documentation](https://ml-explore.github.io/mlx/)
