from collections import defaultdict
from typing import DefaultDict, Optional

import numpy as np
from sklearn.metrics import precision_score, accuracy_score, f1_score, log_loss

from src.utils.constants import LUGGAGE_IMPORTANCE

class Metrics():
    """
    In this class we gather all the relevant metrics that we record during training and evaluating 
    our models.
    """
    def __init__(self, logits: np.array, labels: np.array) -> None:
        self.labels = labels
        self.preds = np.argmax(logits, axis=1)
        self.logits = logits
        self.sample_weight = [1 if elt!=4 else LUGGAGE_IMPORTANCE for elt in labels]
        
    def lost_luggage_precision(self) -> None:
        preds = [0 if lab!=4 else 1 for lab in self.preds]
        labels = [0 if lab!=4 else 1 for lab in self.labels]
        return precision_score(labels, preds, zero_division=1)

    def _test_1(self):
        assert self.lost_luggage_precision() == .5
        print('test1 passed')

    def compute_all_metrics(self, metrics: Optional[DefaultDict] = defaultdict(int)) -> DefaultDict:
        
        metrics['loss'] = log_loss(self.labels, self.logits, labels=[i for i in range(9)])
        metrics['accuracy'] = accuracy_score(self.labels, self.preds)
        metrics['luggage_precision'] = self.lost_luggage_precision()
        metrics['w_precision'] = precision_score(self.labels, self.preds, average='weighted', sample_weight=self.sample_weight, zero_division=1)
        metrics['w_f1'] = f1_score(self.labels, self.preds, average='weighted', sample_weight=self.sample_weight, zero_division=1)
        
        return metrics

if __name__=='__main__':
    preds = np.array([4, 4, 4, 0, 4, 0])
    labels = np.array([0, 0, 4, 0, 4, 4])
    metrics = Metrics(preds, labels)
    metrics._test_1()