from typing import Tuple, Optional
from collections import defaultdict
from tqdm import tqdm
import logging
import os

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader

from src.utils.metrics import Metrics
from src.utils.constants import *

class Trainer():
    """
    The class used to fine-tune a LLM with a MLP head. The optimizer used is Adam and loss funtion is 
    the weighted cross entropy where we emphasize on entries with lost_luggage label.
    """
    def __init__(self, model) -> None:

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device) 
        self.optimizer = torch.optim.Adam(params=model.parameters(), lr=LEARNING_RATE)
        self.loss = nn.CrossEntropyLoss(
            weight=torch.tensor([1., 1., 1., 1., LUGGAGE_IMPORTANCE, 1., 1., 1., 1.], 
            device=self.device),
        )

    def fit(self, train_loader: DataLoader, validation_loader: DataLoader) -> None:

        best_loss, _accuracy = float('inf'), 0
        counter = 0

        for epoch in range(EPOCHS):

            self.model.train()

            for data in train_loader:

                ids = data['input_ids'].to(self.device, dtype = torch.long)
                masks = data['attention_mask'].to(self.device, dtype = torch.long)
                labels = data['label'].to(self.device, dtype = torch.long)
                
                logits = self.model(
                    input_ids=ids,
                    attention_mask=masks,
                )
                
                loss = self.loss(logits, labels)
                
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            
            _, val_metrics = self.predict(validation_loader)

            result = f"[{epoch + 1}] (Val) " + ", ".join(f"{key}: {value:.4f}" for key, value in val_metrics.items())
            print(result)
            
            if val_metrics['loss'] < best_loss :
                best_loss = val_metrics['loss']
                counter = 0
                self.save('_mlp_'+self.model.name+'.pth')
            else:
                counter += 1
                if counter >= PATIENCE :
                    print(' - Early stopping')
                    break
        self.load('_mlp_'+self.model.name+'.pth')
        self._destroy_cache()
        
    @torch.inference_mode()
    def predict(self, loader: DataLoader) -> Tuple :

        self.model.eval()

        all_logits, all_labels = [], []

        for _, data in enumerate(loader):

            ids = data['input_ids'].to(self.device, dtype = torch.long)
            masks = data['attention_mask'].to(self.device, dtype = torch.long)
            labels = data['label'].to(self.device, dtype = torch.long)
            
            logits = self.model(
                input_ids=ids,
                attention_mask=masks,
            )

            logits = logits.detach().cpu().numpy()
            labels = labels.to('cpu').numpy()

            all_logits.append(logits)
            all_labels.append(labels.flatten())
            
        all_logits, all_labels = np.vstack(all_logits), np.hstack(all_labels)
        metrics = Metrics(all_logits, all_labels).compute_all_metrics()
        pred = np.argmax(all_logits, axis=1).flatten()

        return pred, metrics
    
    def _destroy_cache(self) -> None:
        os.remove('weights/_mlp_'+self.model.name+'.pth')

    def save(self, path: Optional[str] = None) -> None:
        if path :
            torch.save(self.model.state_dict(), 'weights/'+path.replace('/', '_'))
        else :
            torch.save(self.model.state_dict(), 'weights/mlp_'+self.model.name+'.pth')

    def load(self, path: Optional[str] = None) -> None:
        if path :
            self.model.load_state_dict(torch.load('weights/'+path.replace('/', '_')))
        else :
            self.model.load_state_dict(torch.load('weights/mlp_'+self.model.name+'.pth'))