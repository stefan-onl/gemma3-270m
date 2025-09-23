#!/usr/bin/env python3
"""
Data loader for retrieval training tasks.
Handles query-document pairs, hard negative mining, and data augmentation.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Iterator
import numpy as np
from tqdm import tqdm

class RetrievalDataLoader:
    """Data loader for retrieval training with support for hard negative mining."""
    
    def __init__(self, 
                 train_file: str,
                 validation_file: Optional[str] = None,
                 test_file: Optional[str] = None,
                 batch_size: int = 32,
                 max_seq_length: int = 512,
                 shuffle: bool = True,
                 hard_negative_mining: bool = True,
                 negative_samples: int = 4,
                 data_augmentation: bool = False):
        """
        Initialize retrieval data loader.
        
        Args:
            train_file: Path to training data JSONL file
            validation_file: Path to validation data JSONL file
            test_file: Path to test data JSONL file
            batch_size: Batch size for training
            max_seq_length: Maximum sequence length
            shuffle: Whether to shuffle data
            hard_negative_mining: Whether to use hard negative mining
            negative_samples: Number of negative samples per positive pair
            data_augmentation: Whether to apply data augmentation
        """
        self.train_file = train_file
        self.validation_file = validation_file
        self.test_file = test_file
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.shuffle = shuffle
        self.hard_negative_mining = hard_negative_mining
        self.negative_samples = negative_samples
        self.data_augmentation = data_augmentation
        
        # Load data
        self.train_data = self._load_data(train_file)
        self.validation_data = self._load_data(validation_file) if validation_file else []
        self.test_data = self._load_data(test_file) if test_file else []
        
        # Build document index for hard negative mining
        if self.hard_negative_mining:
            self._build_document_index()
        
        print(f"Loaded {len(self.train_data)} training examples")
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
    
    def _build_document_index(self):
        """Build document index for hard negative mining."""
        self.documents = []
        self.doc_to_idx = {}
        
        for i, item in enumerate(self.train_data):
            if 'document' in item:
                doc_text = item['document']
                self.documents.append(doc_text)
                self.doc_to_idx[doc_text] = i
    
    def _get_hard_negatives(self, query: str, positive_doc: str, 
                           num_negatives: int = None) -> List[str]:
        """Get hard negative documents for a query."""
        if not self.hard_negative_mining or not hasattr(self, 'documents'):
            return []
        
        if num_negatives is None:
            num_negatives = self.negative_samples
        
        # Simple hard negative mining: get random documents that aren't the positive
        candidates = [doc for doc in self.documents if doc != positive_doc]
        
        if len(candidates) < num_negatives:
            return candidates
        
        return random.sample(candidates, num_negatives)
    
    def _augment_data(self, text: str) -> str:
        """Apply data augmentation to text."""
        if not self.data_augmentation:
            return text
        
        # Simple augmentation techniques
        augmentations = [
            self._add_noise,
            self._paraphrase_simple,
            self._shuffle_words
        ]
        
        # Randomly apply one augmentation
        augmentation = random.choice(augmentations)
        return augmentation(text)
    
    def _add_noise(self, text: str) -> str:
        """Add random noise to text."""
        words = text.split()
        if len(words) < 3:
            return text
        
        # Randomly replace a word with a similar one (simplified)
        noise_words = ['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for']
        if random.random() < 0.1:  # 10% chance
            idx = random.randint(0, len(words) - 1)
            words[idx] = random.choice(noise_words)
        
        return ' '.join(words)
    
    def _paraphrase_simple(self, text: str) -> str:
        """Simple paraphrasing by synonym replacement."""
        # Simple synonym dictionary
        synonyms = {
            'good': ['great', 'excellent', 'wonderful', 'amazing'],
            'bad': ['terrible', 'awful', 'horrible', 'poor'],
            'big': ['large', 'huge', 'enormous', 'massive'],
            'small': ['tiny', 'little', 'miniature', 'compact'],
            'fast': ['quick', 'rapid', 'swift', 'speedy'],
            'slow': ['sluggish', 'leisurely', 'gradual', 'delayed']
        }
        
        words = text.split()
        for i, word in enumerate(words):
            word_lower = word.lower()
            if word_lower in synonyms and random.random() < 0.3:  # 30% chance
                words[i] = random.choice(synonyms[word_lower])
        
        return ' '.join(words)
    
    def _shuffle_words(self, text: str) -> str:
        """Shuffle words in text (for testing purposes)."""
        words = text.split()
        if len(words) < 4:
            return text
        
        # Shuffle middle words, keep first and last
        middle_words = words[1:-1]
        random.shuffle(middle_words)
        words[1:-1] = middle_words
        
        return ' '.join(words)
    
    def _create_batch(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create a batch with hard negatives and augmentation."""
        batch = []
        
        for item in data:
            query = item.get('query', '')
            document = item.get('document', '')
            label = item.get('label', 1)
            
            # Apply augmentation
            if self.data_augmentation:
                query = self._augment_data(query)
                document = self._augment_data(document)
            
            batch_item = {
                'query': query,
                'document': document,
                'label': label,
                'negatives': []
            }
            
            # Add hard negatives
            if self.hard_negative_mining and label == 1:  # Only for positive pairs
                hard_negatives = self._get_hard_negatives(query, document)
                batch_item['negatives'] = hard_negatives
            
            batch.append(batch_item)
        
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
            'total_size': len(self.train_data) + len(self.validation_data) + len(self.test_size)
        }
        
        # Label distribution
        if self.train_data:
            labels = [item.get('label', 0) for item in self.train_data]
            stats['label_distribution'] = {
                'positive': sum(1 for l in labels if l == 1),
                'negative': sum(1 for l in labels if l == 0)
            }
        
        return stats

def create_sample_retrieval_data(output_file: str, num_samples: int = 1000):
    """Create sample retrieval training data."""
    
    # Sample queries and documents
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
    
    documents = [
        "Machine learning is a subset of artificial intelligence that focuses on algorithms that can learn from data without being explicitly programmed.",
        "Neural networks are computing systems inspired by biological neural networks. They consist of interconnected nodes that process information.",
        "Deep learning is a subset of machine learning that uses neural networks with multiple layers to model and understand complex patterns in data.",
        "Artificial intelligence is the simulation of human intelligence in machines that are programmed to think and learn like humans.",
        "Training a model involves feeding data to an algorithm to learn patterns and make predictions on new, unseen data.",
        "Data science is an interdisciplinary field that uses scientific methods, processes, algorithms and systems to extract knowledge from data.",
        "Computer vision is a field of artificial intelligence that trains computers to interpret and understand the visual world.",
        "Natural language processing is a subfield of linguistics, computer science, and artificial intelligence concerned with interactions between computers and human language.",
        "Reinforcement learning is an area of machine learning concerned with how software agents ought to take actions in an environment to maximize cumulative reward.",
        "Supervised learning is a type of machine learning where algorithms learn from labeled training data to make predictions on new data.",
        "Unsupervised learning is a type of machine learning that finds hidden patterns in data without labeled examples.",
        "Clustering is an unsupervised learning technique that groups similar data points together based on their characteristics.",
        "Classification is a supervised learning technique that predicts categorical labels for new data based on training examples.",
        "Regression is a supervised learning technique that predicts continuous numerical values for new data based on training examples.",
        "Feature engineering is the process of selecting, modifying, or creating new features from raw data to improve model performance.",
        "Cross-validation is a technique for assessing how well a model generalizes to new data by splitting the dataset into training and validation sets.",
        "Overfitting occurs when a model learns the training data too well and performs poorly on new data. It can be prevented through regularization and validation.",
        "Regularization is a technique used to prevent overfitting by adding a penalty term to the loss function to discourage complex models.",
        "Gradient descent is an optimization algorithm used to minimize the loss function by iteratively adjusting model parameters in the direction of steepest descent.",
        "Backpropagation is an algorithm for training neural networks that calculates gradients by propagating errors backward through the network layers."
    ]
    
    # Create positive and negative pairs
    data = []
    
    # Positive pairs (query-document matches)
    for i, query in enumerate(queries):
        if i < len(documents):
            data.append({
                "query": query,
                "document": documents[i],
                "label": 1,
                "category": "positive"
            })
    
    # Add more positive pairs by reusing queries with different documents
    for i in range(len(queries), num_samples // 2):
        query = random.choice(queries)
        document = random.choice(documents)
        data.append({
            "query": query,
            "document": document,
            "label": 1,
            "category": "positive"
        })
    
    # Negative pairs (query-document mismatches)
    for i in range(num_samples // 2, num_samples):
        query = random.choice(queries)
        # Ensure document is different from query
        document = random.choice(documents)
        while document == query:  # Simple check to avoid exact matches
            document = random.choice(documents)
        
        data.append({
            "query": query,
            "document": document,
            "label": 0,
            "category": "negative"
        })
    
    # Shuffle data
    random.shuffle(data)
    
    # Write to file
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    
    print(f"Created {len(data)} retrieval training examples in {output_file}")

if __name__ == "__main__":
    # Create sample data
    create_sample_retrieval_data("./data/retrieval_train.jsonl", 1000)
    create_sample_retrieval_data("./data/retrieval_validation.jsonl", 200)
    create_sample_retrieval_data("./data/retrieval_test.jsonl", 100)
