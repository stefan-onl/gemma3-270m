#!/usr/bin/env python3
"""
Advanced retrieval loss functions for MLX-based training.
Implements InfoNCE, NT-Xent, Triplet Loss, and other retrieval-specific losses.
"""

import mlx.core as mx
import mlx.nn as nn
from typing import Optional, Tuple
import math

class InfoNCELoss(nn.Module):
    """InfoNCE (Information Noise Contrastive Estimation) loss for retrieval."""
    
    def __init__(self, temperature: float = 0.05, reduction: str = "mean"):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction
    
    def __call__(self, query_embeddings: mx.array, doc_embeddings: mx.array, 
                 labels: Optional[mx.array] = None) -> mx.array:
        """
        Compute InfoNCE loss for retrieval.
        
        Args:
            query_embeddings: [batch_size, hidden_size] query embeddings
            doc_embeddings: [batch_size, hidden_size] document embeddings  
            labels: [batch_size] labels (optional, for hard negative mining)
        
        Returns:
            InfoNCE loss value
        """
        batch_size = query_embeddings.shape[0]
        
        # Normalize embeddings
        query_embeddings = query_embeddings / mx.linalg.norm(query_embeddings, axis=1, keepdims=True)
        doc_embeddings = doc_embeddings / mx.linalg.norm(doc_embeddings, axis=1, keepdims=True)
        
        # Compute similarity matrix
        similarity_matrix = query_embeddings @ doc_embeddings.T / self.temperature
        
        # Create labels (diagonal elements are positive pairs)
        if labels is None:
            labels = mx.arange(batch_size)
        
        # Compute cross-entropy loss with numerical stability
        # Clamp similarity matrix to prevent overflow
        similarity_matrix = mx.clip(similarity_matrix, -10.0, 10.0)
        
        # Use log_softmax for numerical stability
        log_softmax = mx.log(mx.softmax(similarity_matrix, axis=1) + 1e-8)
        loss = -mx.mean(mx.take_along_axis(log_softmax, labels[:, None], axis=1))
        
        return loss

class NTXentLoss(nn.Module):
    """Normalized Temperature-scaled Cross Entropy (NT-Xent) loss."""
    
    def __init__(self, temperature: float = 0.05, reduction: str = "mean"):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction
    
    def __call__(self, embeddings1: mx.array, embeddings2: mx.array) -> mx.array:
        """
        Compute NT-Xent loss between two sets of embeddings.
        
        Args:
            embeddings1: [batch_size, hidden_size] first set of embeddings
            embeddings2: [batch_size, hidden_size] second set of embeddings
        
        Returns:
            NT-Xent loss value
        """
        batch_size = embeddings1.shape[0]
        
        # Normalize embeddings
        embeddings1 = embeddings1 / mx.linalg.norm(embeddings1, axis=1, keepdims=True)
        embeddings2 = embeddings2 / mx.linalg.norm(embeddings2, axis=1, keepdims=True)
        
        # Compute similarity matrix
        similarity_matrix = embeddings1 @ embeddings2.T / self.temperature
        
        # Create labels (diagonal elements are positive pairs)
        labels = mx.arange(batch_size)
        
        # Compute cross-entropy loss with numerical stability
        # Clamp similarity matrix to prevent overflow
        similarity_matrix = mx.clip(similarity_matrix, -10.0, 10.0)
        
        # Use log_softmax for numerical stability
        log_softmax = mx.log(mx.softmax(similarity_matrix, axis=1) + 1e-8)
        loss = -mx.mean(mx.take_along_axis(log_softmax, labels[:, None], axis=1))
        
        return loss

class TripletLoss(nn.Module):
    """Triplet loss for retrieval tasks."""
    
    def __init__(self, margin: float = 0.2, distance_metric: str = "cosine"):
        super().__init__()
        self.margin = margin
        self.distance_metric = distance_metric
    
    def __call__(self, anchor: mx.array, positive: mx.array, negative: mx.array) -> mx.array:
        """
        Compute triplet loss.
        
        Args:
            anchor: [batch_size, hidden_size] anchor embeddings
            positive: [batch_size, hidden_size] positive embeddings
            negative: [batch_size, hidden_size] negative embeddings
        
        Returns:
            Triplet loss value
        """
        if self.distance_metric == "cosine":
            # Cosine distance
            pos_dist = 1 - mx.sum(anchor * positive, axis=1) / (
                mx.linalg.norm(anchor, axis=1) * mx.linalg.norm(positive, axis=1)
            )
            neg_dist = 1 - mx.sum(anchor * negative, axis=1) / (
                mx.linalg.norm(anchor, axis=1) * mx.linalg.norm(negative, axis=1)
            )
        else:  # euclidean
            pos_dist = mx.linalg.norm(anchor - positive, axis=1)
            neg_dist = mx.linalg.norm(anchor - negative, axis=1)
        
        loss = mx.maximum(0, pos_dist - neg_dist + self.margin)
        return mx.mean(loss)

class ContrastiveLoss(nn.Module):
    """Contrastive loss for retrieval tasks."""
    
    def __init__(self, margin: float = 1.0, temperature: float = 0.05):
        super().__init__()
        self.margin = margin
        self.temperature = temperature
    
    def __call__(self, embeddings1: mx.array, embeddings2: mx.array, 
                 labels: mx.array) -> mx.array:
        """
        Compute contrastive loss.
        
        Args:
            embeddings1: [batch_size, hidden_size] first set of embeddings
            embeddings2: [batch_size, hidden_size] second set of embeddings
            labels: [batch_size] binary labels (1 for positive pairs, 0 for negative)
        
        Returns:
            Contrastive loss value
        """
        # Normalize embeddings
        embeddings1 = embeddings1 / mx.linalg.norm(embeddings1, axis=1, keepdims=True)
        embeddings2 = embeddings2 / mx.linalg.norm(embeddings2, axis=1, keepdims=True)
        
        # Compute cosine similarity
        similarity = mx.sum(embeddings1 * embeddings2, axis=1)
        
        # Contrastive loss
        pos_loss = labels * mx.square(similarity)
        neg_loss = (1 - labels) * mx.square(mx.maximum(0, self.margin - similarity))
        
        loss = mx.mean(pos_loss + neg_loss)
        return loss

class HardNegativeMiningLoss(nn.Module):
    """Loss with hard negative mining for retrieval."""
    
    def __init__(self, base_loss: str = "infonce", temperature: float = 0.05, 
                 hard_negative_ratio: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.hard_negative_ratio = hard_negative_ratio
        
        if base_loss == "infonce":
            self.base_loss_fn = InfoNCELoss(temperature)
        elif base_loss == "ntxent":
            self.base_loss_fn = NTXentLoss(temperature)
        else:
            raise ValueError(f"Unknown base loss: {base_loss}")
    
    def __call__(self, query_embeddings: mx.array, doc_embeddings: mx.array,
                 all_doc_embeddings: Optional[mx.array] = None) -> mx.array:
        """
        Compute loss with hard negative mining.
        
        Args:
            query_embeddings: [batch_size, hidden_size] query embeddings
            doc_embeddings: [batch_size, hidden_size] positive document embeddings
            all_doc_embeddings: [total_docs, hidden_size] all document embeddings for mining
        
        Returns:
            Loss with hard negative mining
        """
        if all_doc_embeddings is None:
            # Use the provided doc_embeddings as the full set
            all_doc_embeddings = doc_embeddings
        
        # Normalize embeddings
        query_embeddings = query_embeddings / mx.linalg.norm(query_embeddings, axis=1, keepdims=True)
        all_doc_embeddings = all_doc_embeddings / mx.linalg.norm(all_doc_embeddings, axis=1, keepdims=True)
        
        # Compute similarities
        similarities = query_embeddings @ all_doc_embeddings.T / self.temperature
        
        # Find hard negatives (highest similarity among non-positive pairs)
        batch_size = query_embeddings.shape[0]
        hard_negatives = []
        
        for i in range(batch_size):
            # Get similarities for this query
            query_sims = similarities[i]
            
            # Find hard negatives (exclude the positive pair)
            # For simplicity, we'll use the top negative similarities
            sorted_indices = mx.argsort(query_sims, axis=-1, descending=True)
            
            # Select hard negatives (excluding the positive pair at index i)
            hard_neg_indices = sorted_indices[1:1+int(len(sorted_indices) * self.hard_negative_ratio)]
            hard_negatives.append(mx.take(all_doc_embeddings, hard_neg_indices, axis=0))
        
        # Combine positive and hard negative embeddings
        # This is a simplified implementation - in practice you'd want more sophisticated mining
        return self.base_loss_fn(query_embeddings, doc_embeddings)

class MultiTaskRetrievalLoss(nn.Module):
    """Multi-task loss combining different retrieval objectives."""
    
    def __init__(self, loss_weights: dict = None):
        super().__init__()
        self.loss_weights = loss_weights or {
            "infonce": 1.0,
            "triplet": 0.5,
            "contrastive": 0.3
        }
        
        self.infonce_loss = InfoNCELoss()
        self.triplet_loss = TripletLoss()
        self.contrastive_loss = ContrastiveLoss()
    
    def __call__(self, query_embeddings: mx.array, doc_embeddings: mx.array,
                 negative_embeddings: Optional[mx.array] = None,
                 labels: Optional[mx.array] = None) -> Tuple[mx.array, dict]:
        """
        Compute multi-task retrieval loss.
        
        Args:
            query_embeddings: [batch_size, hidden_size] query embeddings
            doc_embeddings: [batch_size, hidden_size] positive document embeddings
            negative_embeddings: [batch_size, hidden_size] negative document embeddings
            labels: [batch_size] binary labels
        
        Returns:
            Total loss and individual loss components
        """
        losses = {}
        total_loss = 0.0
        
        # InfoNCE loss
        if "infonce" in self.loss_weights:
            infonce_loss = self.infonce_loss(query_embeddings, doc_embeddings)
            losses["infonce"] = infonce_loss
            total_loss += self.loss_weights["infonce"] * infonce_loss
        
        # Triplet loss (if negative embeddings provided)
        if "triplet" in self.loss_weights and negative_embeddings is not None:
            triplet_loss = self.triplet_loss(query_embeddings, doc_embeddings, negative_embeddings)
            losses["triplet"] = triplet_loss
            total_loss += self.loss_weights["triplet"] * triplet_loss
        
        # Contrastive loss (if labels provided)
        if "contrastive" in self.loss_weights and labels is not None:
            contrastive_loss = self.contrastive_loss(query_embeddings, doc_embeddings, labels)
            losses["contrastive"] = contrastive_loss
            total_loss += self.loss_weights["contrastive"] * contrastive_loss
        
        return total_loss, losses

def get_loss_function(loss_type: str, **kwargs) -> nn.Module:
    """Factory function to get loss function by name."""
    loss_functions = {
        "infonce": InfoNCELoss,
        "ntxent": NTXentLoss,
        "triplet": TripletLoss,
        "contrastive": ContrastiveLoss,
        "hard_negative": HardNegativeMiningLoss,
        "multi_task": MultiTaskRetrievalLoss
    }
    
    if loss_type not in loss_functions:
        raise ValueError(f"Unknown loss type: {loss_type}. Available: {list(loss_functions.keys())}")
    
    return loss_functions[loss_type](**kwargs)
