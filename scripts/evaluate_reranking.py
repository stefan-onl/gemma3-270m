#!/usr/bin/env python3
"""
Evaluation script for reranking tasks.
Implements standard reranking metrics like NDCG, MAP, MRR, etc.
"""

import json
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Tuple
import mlx.core as mx
from tqdm import tqdm

class RerankingEvaluator:
    """Evaluator for reranking tasks with standard metrics."""
    
    def __init__(self, model, tokenizer, max_query_length: int = 128, max_doc_length: int = 256):
        """
        Initialize reranking evaluator.
        
        Args:
            model: Trained reranking model
            tokenizer: Tokenizer for text processing
            max_query_length: Maximum query length
            max_doc_length: Maximum document length
        """
        self.model = model
        self.tokenizer = tokenizer
        self.max_query_length = max_query_length
        self.max_doc_length = max_doc_length
    
    def tokenize_query_docs(self, query: str, documents: List[str]) -> Tuple[mx.array, mx.array, mx.array]:
        """Tokenize a query and its documents."""
        # Tokenize query
        query_tokenized = self.tokenizer(
            [query],
            padding=True,
            truncation=True,
            max_length=self.max_query_length,
            return_tensors="np"
        )
        
        # Tokenize documents
        doc_tokenized = self.tokenizer(
            documents,
            padding=True,
            truncation=True,
            max_length=self.max_doc_length,
            return_tensors="np"
        )
        
        query_ids = mx.array(query_tokenized['input_ids'])
        doc_ids = mx.array(doc_tokenized['input_ids'])
        attention_mask = mx.array(doc_tokenized['attention_mask'])
        
        return query_ids, doc_ids, attention_mask
    
    def get_reranking_scores(self, query: str, documents: List[str]) -> np.ndarray:
        """Get reranking scores for a query and its documents."""
        query_ids, doc_ids, attention_mask = self.tokenize_query_docs(query, documents)
        
        with mx.eval():
            # Expand query for each document
            query_ids_expanded = mx.repeat(query_ids, len(documents), axis=0)
            
            # Get scores
            scores = self.model(query_ids_expanded, doc_ids, attention_mask)
            return np.array(scores)
    
    def ndcg_at_k(self, scores: np.ndarray, relevance_scores: np.ndarray, k: int = 10) -> float:
        """Compute Normalized Discounted Cumulative Gain at K."""
        if len(scores) == 0:
            return 0.0
        
        # Get top-k documents by predicted scores
        top_k_indices = np.argsort(scores)[-k:][::-1]
        
        # Compute DCG
        dcg = 0.0
        for i, idx in enumerate(top_k_indices):
            if idx < len(relevance_scores):
                dcg += relevance_scores[idx] / np.log2(i + 2)
        
        # Compute IDCG (ideal DCG)
        ideal_relevance = np.sort(relevance_scores)[::-1]
        idcg = 0.0
        for i in range(min(k, len(ideal_relevance))):
            idcg += ideal_relevance[i] / np.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0.0
    
    def map_at_k(self, scores: np.ndarray, relevance_scores: np.ndarray, k: int = 10) -> float:
        """Compute Mean Average Precision at K."""
        if len(scores) == 0:
            return 0.0
        
        # Get top-k documents by predicted scores
        top_k_indices = np.argsort(scores)[-k:][::-1]
        
        # Compute average precision
        relevant_count = 0
        precision_sum = 0.0
        
        for i, idx in enumerate(top_k_indices):
            if idx < len(relevance_scores) and relevance_scores[idx] > 0:
                relevant_count += 1
                precision_sum += relevant_count / (i + 1)
        
        return precision_sum / max(relevant_count, 1) if relevant_count > 0 else 0.0
    
    def mrr(self, scores: np.ndarray, relevance_scores: np.ndarray) -> float:
        """Compute Mean Reciprocal Rank."""
        if len(scores) == 0:
            return 0.0
        
        # Get ranking by predicted scores
        ranking = np.argsort(scores)[::-1]
        
        # Find rank of first relevant document
        for i, idx in enumerate(ranking):
            if idx < len(relevance_scores) and relevance_scores[idx] > 0:
                return 1.0 / (i + 1)
        
        return 0.0
    
    def precision_at_k(self, scores: np.ndarray, relevance_scores: np.ndarray, k: int = 10) -> float:
        """Compute Precision at K."""
        if len(scores) == 0:
            return 0.0
        
        # Get top-k documents by predicted scores
        top_k_indices = np.argsort(scores)[-k:][::-1]
        
        # Count relevant documents in top-k
        relevant_count = 0
        for idx in top_k_indices:
            if idx < len(relevance_scores) and relevance_scores[idx] > 0:
                relevant_count += 1
        
        return relevant_count / min(k, len(scores))
    
    def recall_at_k(self, scores: np.ndarray, relevance_scores: np.ndarray, k: int = 10) -> float:
        """Compute Recall at K."""
        if len(scores) == 0:
            return 0.0
        
        # Count total relevant documents
        total_relevant = np.sum(relevance_scores > 0)
        if total_relevant == 0:
            return 0.0
        
        # Get top-k documents by predicted scores
        top_k_indices = np.argsort(scores)[-k:][::-1]
        
        # Count relevant documents in top-k
        relevant_in_top_k = 0
        for idx in top_k_indices:
            if idx < len(relevance_scores) and relevance_scores[idx] > 0:
                relevant_in_top_k += 1
        
        return relevant_in_top_k / total_relevant
    
    def evaluate_reranking(self, test_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Evaluate reranking performance on test data.
        
        Args:
            test_data: List of test examples with 'query', 'documents', and 'relevance_scores' fields
        
        Returns:
            Dictionary of evaluation metrics
        """
        print("Evaluating reranking performance...")
        
        all_ndcg_5 = []
        all_ndcg_10 = []
        all_map_5 = []
        all_map_10 = []
        all_mrr = []
        all_precision_5 = []
        all_precision_10 = []
        all_recall_5 = []
        all_recall_10 = []
        
        for item in tqdm(test_data, desc="Evaluating"):
            query = item['query']
            documents = item['documents']
            relevance_scores = np.array(item['relevance_scores'])
            
            # Get reranking scores
            scores = self.get_reranking_scores(query, documents)
            
            # Compute metrics
            all_ndcg_5.append(self.ndcg_at_k(scores, relevance_scores, k=5))
            all_ndcg_10.append(self.ndcg_at_k(scores, relevance_scores, k=10))
            all_map_5.append(self.map_at_k(scores, relevance_scores, k=5))
            all_map_10.append(self.map_at_k(scores, relevance_scores, k=10))
            all_mrr.append(self.mrr(scores, relevance_scores))
            all_precision_5.append(self.precision_at_k(scores, relevance_scores, k=5))
            all_precision_10.append(self.precision_at_k(scores, relevance_scores, k=10))
            all_recall_5.append(self.recall_at_k(scores, relevance_scores, k=5))
            all_recall_10.append(self.recall_at_k(scores, relevance_scores, k=10))
        
        # Compute average metrics
        metrics = {
            'ndcg@5': np.mean(all_ndcg_5),
            'ndcg@10': np.mean(all_ndcg_10),
            'map@5': np.mean(all_map_5),
            'map@10': np.mean(all_map_10),
            'mrr': np.mean(all_mrr),
            'precision@5': np.mean(all_precision_5),
            'precision@10': np.mean(all_precision_10),
            'recall@5': np.mean(all_recall_5),
            'recall@10': np.mean(all_recall_10)
        }
        
        return metrics
    
    def evaluate_ranking_quality(self, test_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """
        Evaluate ranking quality metrics.
        
        Args:
            test_data: List of test examples
        
        Returns:
            Dictionary of ranking quality metrics
        """
        print("Evaluating ranking quality...")
        
        all_ranking_accuracy = []
        all_ranking_correlation = []
        
        for item in tqdm(test_data, desc="Evaluating ranking quality"):
            query = item['query']
            documents = item['documents']
            relevance_scores = np.array(item['relevance_scores'])
            
            # Get reranking scores
            scores = self.get_reranking_scores(query, documents)
            
            # Ranking accuracy: how many pairs are ranked correctly
            ranking_accuracy = self._compute_ranking_accuracy(scores, relevance_scores)
            all_ranking_accuracy.append(ranking_accuracy)
            
            # Ranking correlation: correlation between predicted and true rankings
            ranking_correlation = self._compute_ranking_correlation(scores, relevance_scores)
            all_ranking_correlation.append(ranking_correlation)
        
        metrics = {
            'ranking_accuracy': np.mean(all_ranking_accuracy),
            'ranking_correlation': np.mean(all_ranking_correlation)
        }
        
        return metrics
    
    def _compute_ranking_accuracy(self, scores: np.ndarray, relevance_scores: np.ndarray) -> float:
        """Compute ranking accuracy (fraction of correctly ranked pairs)."""
        if len(scores) < 2:
            return 1.0
        
        correct_pairs = 0
        total_pairs = 0
        
        for i in range(len(scores)):
            for j in range(i + 1, len(scores)):
                total_pairs += 1
                
                # Check if ranking is correct
                score_order = scores[i] > scores[j]
                relevance_order = relevance_scores[i] > relevance_scores[j]
                
                if score_order == relevance_order:
                    correct_pairs += 1
        
        return correct_pairs / total_pairs if total_pairs > 0 else 0.0
    
    def _compute_ranking_correlation(self, scores: np.ndarray, relevance_scores: np.ndarray) -> float:
        """Compute Spearman correlation between predicted and true rankings."""
        if len(scores) < 2:
            return 1.0
        
        # Compute rankings
        score_ranks = np.argsort(np.argsort(scores))
        relevance_ranks = np.argsort(np.argsort(relevance_scores))
        
        # Compute Spearman correlation
        correlation = np.corrcoef(score_ranks, relevance_ranks)[0, 1]
        return correlation if not np.isnan(correlation) else 0.0

def load_test_data(file_path: str) -> List[Dict[str, Any]]:
    """Load test data from JSONL file."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def main():
    parser = argparse.ArgumentParser(description="Evaluate reranking model")
    parser.add_argument("--model_path", required=True, help="Path to trained model")
    parser.add_argument("--test_data", required=True, help="Path to test data JSONL file")
    parser.add_argument("--output_file", help="Path to save evaluation results")
    parser.add_argument("--max_query_length", type=int, default=128, help="Maximum query length")
    parser.add_argument("--max_doc_length", type=int, default=256, help="Maximum document length")
    
    args = parser.parse_args()
    
    # Load test data
    print(f"Loading test data from {args.test_data}")
    test_data = load_test_data(args.test_data)
    print(f"Loaded {len(test_data)} test examples")
    
    # Load model (this would need to be implemented based on your model loading)
    print("Loading model...")
    # model, tokenizer = load_model(args.model_path)  # Implement this
    
    # For now, create a dummy evaluator
    # evaluator = RerankingEvaluator(model, tokenizer, args.max_query_length, args.max_doc_length)
    
    # Evaluate reranking
    print("Evaluating reranking performance...")
    # reranking_metrics = evaluator.evaluate_reranking(test_data)
    
    # Evaluate ranking quality
    print("Evaluating ranking quality...")
    # quality_metrics = evaluator.evaluate_ranking_quality(test_data)
    
    # Print results
    print("\n=== Reranking Evaluation Results ===")
    # for metric, value in reranking_metrics.items():
    #     print(f"{metric}: {value:.4f}")
    
    print("\n=== Ranking Quality Results ===")
    # for metric, value in quality_metrics.items():
    #     print(f"{metric}: {value:.4f}")
    
    # Save results
    if args.output_file:
        results = {
            'reranking_metrics': reranking_metrics,
            'quality_metrics': quality_metrics
        }
        
        with open(args.output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to {args.output_file}")

if __name__ == "__main__":
    main()
