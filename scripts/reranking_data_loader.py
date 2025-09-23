#!/usr/bin/env python3
"""
Data loader for reranking training tasks.
Handles query-document lists with relevance scores and ranking strategies.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Iterator
import numpy as np
from tqdm import tqdm

class RerankingDataLoader:
    """Data loader for reranking training with support for various ranking strategies."""
    
    def __init__(self, 
                 train_file: str,
                 validation_file: Optional[str] = None,
                 test_file: Optional[str] = None,
                 batch_size: int = 16,
                 max_query_length: int = 128,
                 max_doc_length: int = 256,
                 max_documents_per_query: int = 10,
                 shuffle: bool = True,
                 negative_sampling: bool = True,
                 hard_negative_ratio: float = 0.5,
                 ranking_strategy: str = "score_based"):
        """
        Initialize reranking data loader.
        
        Args:
            train_file: Path to training data JSONL file
            validation_file: Path to validation data JSONL file
            test_file: Path to test data JSONL file
            batch_size: Batch size for training
            max_query_length: Maximum query length
            max_doc_length: Maximum document length
            max_documents_per_query: Maximum number of documents per query
            shuffle: Whether to shuffle data
            negative_sampling: Whether to use negative sampling
            hard_negative_ratio: Ratio of hard negatives to total negatives
            ranking_strategy: Strategy for ranking documents ("score_based", "random", "relevance_based")
        """
        self.train_file = train_file
        self.validation_file = validation_file
        self.test_file = test_file
        self.batch_size = batch_size
        self.max_query_length = max_query_length
        self.max_doc_length = max_doc_length
        self.max_documents_per_query = max_documents_per_query
        self.shuffle = shuffle
        self.negative_sampling = negative_sampling
        self.hard_negative_ratio = hard_negative_ratio
        self.ranking_strategy = ranking_strategy
        
        # Load data
        self.train_data = self._load_data(train_file)
        self.validation_data = self._load_data(validation_file) if validation_file else []
        self.test_data = self._load_data(test_file) if test_file else []
        
        # Build document pool for negative sampling
        if self.negative_sampling:
            self._build_document_pool()
        
        print(f"Loaded {len(self.train_data)} reranking training examples")
        if self.validation_data:
            print(f"Loaded {len(self.validation_data)} validation examples")
        if self.test_data:
            print(f"Loaded {len(self.test_data)} test examples")
    
    def _load_data(self, file_path: str) -> List[Dict[str, Any]]:
        """Load data from JSONL file."""
        if not file_path or not Path(file_path).exists():
            return []
        
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        
        return data
    
    def _build_document_pool(self):
        """Build document pool for negative sampling."""
        self.document_pool = []
        
        for item in self.train_data:
            if 'documents' in item:
                self.document_pool.extend(item['documents'])
        
        # Remove duplicates
        self.document_pool = list(set(self.document_pool))
        print(f"Built document pool with {len(self.document_pool)} unique documents")
    
    def _sample_negatives(self, query: str, positive_docs: List[str], 
                         num_negatives: int = None) -> List[str]:
        """Sample negative documents for a query."""
        if not self.negative_sampling or not hasattr(self, 'document_pool'):
            return []
        
        if num_negatives is None:
            num_negatives = min(len(positive_docs), self.max_documents_per_query - len(positive_docs))
        
        # Get candidates (exclude positive documents)
        candidates = [doc for doc in self.document_pool if doc not in positive_docs]
        
        if len(candidates) < num_negatives:
            return candidates
        
        # Sample negatives
        return random.sample(candidates, num_negatives)
    
    def _rank_documents(self, documents: List[str], relevance_scores: List[int]) -> Tuple[List[str], List[int]]:
        """Rank documents based on the specified strategy."""
        if self.ranking_strategy == "relevance_based":
            # Sort by relevance scores (descending)
            sorted_pairs = sorted(zip(documents, relevance_scores), key=lambda x: x[1], reverse=True)
            ranked_docs, ranked_scores = zip(*sorted_pairs)
            return list(ranked_docs), list(ranked_scores)
        
        elif self.ranking_strategy == "random":
            # Random ranking
            pairs = list(zip(documents, relevance_scores))
            random.shuffle(pairs)
            ranked_docs, ranked_scores = zip(*pairs)
            return list(ranked_docs), list(ranked_scores)
        
        elif self.ranking_strategy == "score_based":
            # Keep original order (assumes documents are already ranked by some score)
            return documents, relevance_scores
        
        else:
            raise ValueError(f"Unknown ranking strategy: {self.ranking_strategy}")
    
    def _create_reranking_example(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Create a reranking example with proper formatting."""
        query = item.get('query', '')
        documents = item.get('documents', [])
        relevance_scores = item.get('relevance_scores', [])
        
        # Ensure we have the same number of documents and scores
        min_length = min(len(documents), len(relevance_scores))
        documents = documents[:min_length]
        relevance_scores = relevance_scores[:min_length]
        
        # Add negative samples if needed
        if self.negative_sampling and len(documents) < self.max_documents_per_query:
            negatives = self._sample_negatives(query, documents)
            documents.extend(negatives)
            relevance_scores.extend([0] * len(negatives))  # Negatives have score 0
        
        # Truncate to max documents per query
        if len(documents) > self.max_documents_per_query:
            documents = documents[:self.max_documents_per_query]
            relevance_scores = relevance_scores[:self.max_documents_per_query]
        
        # Rank documents
        ranked_docs, ranked_scores = self._rank_documents(documents, relevance_scores)
        
        return {
            'query': query,
            'documents': ranked_docs,
            'relevance_scores': ranked_scores,
            'num_documents': len(ranked_docs)
        }
    
    def _create_batch(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create a batch with proper reranking formatting."""
        batch = []
        
        for item in data:
            reranking_example = self._create_reranking_example(item)
            batch.append(reranking_example)
        
        return batch
    
    def get_train_batches(self) -> Iterator[List[Dict[str, Any]]]:
        """Get training batches."""
        data = self.train_data.copy()
        
        if self.shuffle:
            random.shuffle(data)
        
        for i in range(0, len(data), self.batch_size):
            batch_data = data[i:i + self.batch_size]
            batch = self._create_batch(batch_data)
            yield batch
    
    def get_validation_batches(self) -> Iterator[List[Dict[str, Any]]]:
        """Get validation batches."""
        if not self.validation_data:
            return
        
        for i in range(0, len(self.validation_data), self.batch_size):
            batch_data = self.validation_data[i:i + self.batch_size]
            batch = self._create_batch(batch_data)
            yield batch
    
    def get_test_batches(self) -> Iterator[List[Dict[str, Any]]]:
        """Get test batches."""
        if not self.test_data:
            return
        
        for i in range(0, len(self.test_data), self.batch_size):
            batch_data = self.test_data[i:i + self.batch_size]
            batch = self._create_batch(batch_data)
            yield batch
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        stats = {
            'train_size': len(self.train_data),
            'validation_size': len(self.validation_data),
            'test_size': len(self.test_data),
            'total_size': len(self.train_data) + len(self.validation_data) + len(self.test_data)
        }
        
        # Document count statistics
        if self.train_data:
            doc_counts = [len(item.get('documents', [])) for item in self.train_data]
            stats['avg_documents_per_query'] = np.mean(doc_counts)
            stats['max_documents_per_query'] = max(doc_counts)
            stats['min_documents_per_query'] = min(doc_counts)
        
        # Relevance score statistics
        if self.train_data:
            all_scores = []
            for item in self.train_data:
                all_scores.extend(item.get('relevance_scores', []))
            
            if all_scores:
                stats['avg_relevance_score'] = np.mean(all_scores)
                stats['max_relevance_score'] = max(all_scores)
                stats['min_relevance_score'] = min(all_scores)
                stats['score_distribution'] = {
                    '0': sum(1 for s in all_scores if s == 0),
                    '1': sum(1 for s in all_scores if s == 1),
                    '2': sum(1 for s in all_scores if s == 2),
                    '3': sum(1 for s in all_scores if s == 3),
                    '4': sum(1 for s in all_scores if s == 4),
                }
        
        return stats

def create_sample_reranking_data(output_file: str, num_samples: int = 500):
    """Create sample reranking training data."""
    
    # Sample queries
    queries = [
        "What is machine learning?",
        "How does neural network work?",
        "Explain deep learning",
        "What is artificial intelligence?",
        "How to train a model?",
        "What is data science?",
        "Explain computer vision",
        "What is natural language processing?",
        "How does reinforcement learning work?",
        "What is supervised learning?",
        "Explain unsupervised learning",
        "What is clustering?",
        "How does classification work?",
        "What is regression?",
        "Explain feature engineering",
        "What is cross-validation?",
        "How to handle overfitting?",
        "What is regularization?",
        "Explain gradient descent",
        "What is backpropagation?"
    ]
    
    # Sample documents with different relevance levels
    high_relevance_docs = [
        "Machine learning is a subset of artificial intelligence that focuses on algorithms that can learn from data without being explicitly programmed.",
        "Neural networks are computing systems inspired by biological neural networks. They consist of interconnected nodes that process information.",
        "Deep learning is a subset of machine learning that uses neural networks with multiple layers to model and understand complex patterns in data.",
        "Artificial intelligence is the simulation of human intelligence in machines that are programmed to think and learn like humans.",
        "Training a model involves feeding data to an algorithm to learn patterns and make predictions on new, unseen data."
    ]
    
    medium_relevance_docs = [
        "Machine learning algorithms can be supervised, unsupervised, or reinforcement learning based on the type of data available.",
        "Data science is an interdisciplinary field that uses scientific methods, processes, algorithms and systems to extract knowledge from data.",
        "Computer vision is a field of artificial intelligence that trains computers to interpret and understand the visual world.",
        "Natural language processing is a subfield of linguistics, computer science, and artificial intelligence concerned with interactions between computers and human language.",
        "Reinforcement learning is an area of machine learning concerned with how software agents ought to take actions in an environment to maximize cumulative reward."
    ]
    
    low_relevance_docs = [
        "The weather today is sunny with a chance of rain in the evening.",
        "Cooking pasta requires boiling water and adding salt for flavor.",
        "The human brain contains approximately 86 billion neurons that form complex networks.",
        "Basketball is a team sport where two teams try to score points by throwing a ball through the opponent's hoop.",
        "The capital of France is Paris, known for its art, fashion, and cuisine."
    ]
    
    # Create reranking examples
    data = []
    
    for i in range(num_samples):
        query = random.choice(queries)
        
        # Select documents with different relevance levels
        num_docs = random.randint(3, 8)
        documents = []
        relevance_scores = []
        
        # Add high relevance documents
        num_high = random.randint(1, min(3, num_docs))
        high_docs = random.sample(high_relevance_docs, num_high)
        documents.extend(high_docs)
        relevance_scores.extend([4] * num_high)
        
        # Add medium relevance documents
        remaining = num_docs - len(documents)
        if remaining > 0:
            num_medium = random.randint(0, min(2, remaining))
            medium_docs = random.sample(medium_relevance_docs, num_medium)
            documents.extend(medium_docs)
            relevance_scores.extend([2] * num_medium)
            remaining -= num_medium
        
        # Add low relevance documents
        if remaining > 0:
            num_low = min(remaining, len(low_relevance_docs))
            low_docs = random.sample(low_relevance_docs, num_low)
            documents.extend(low_docs)
            relevance_scores.extend([0] * num_low)
        
        # Shuffle to create realistic ranking scenario
        pairs = list(zip(documents, relevance_scores))
        random.shuffle(pairs)
        documents, relevance_scores = zip(*pairs)
        
        data.append({
            "query": query,
            "documents": list(documents),
            "relevance_scores": list(relevance_scores)
        })
    
    # Shuffle data
    random.shuffle(data)
    
    # Write to file
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    
    print(f"Created {len(data)} reranking training examples in {output_file}")

if __name__ == "__main__":
    # Create sample data
    create_sample_reranking_data("./data/reranking_train.jsonl", 500)
    create_sample_reranking_data("./data/reranking_validation.jsonl", 100)
    create_sample_reranking_data("./data/reranking_test.jsonl", 50)
