from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel
from xgboost import XGBClassifier

from src.utils.metrics import Metrics
from src.utils.constants import SEED, PATIENCE

class LLMXGB():
    """
    LLM backbone with a XGBoost classification head. We mention that the LLM's weight's are fixed, the 
    only model we train here is XGB.
    """
    def __init__(self, model_name: Optional[str] = 'camembert-base') -> None:
        super().__init__()
        self.LLM = AutoModel.from_pretrained(model_name)

        for param in self.LLM.parameters():
            param.requires_grad = False

        self.xgb = XGBClassifier(
            objective='multi:softmax', 
            num_class=9, 
            eval_metric='mlogloss',
            random_state=SEED,
            num_parallel_tree=10,
            eta=1e-1,
            early_stopping_rounds=PATIENCE,
            n_estimators=200,
            verbosity=1,
        )
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.LLM = self.LLM.to(self.device)
        self.name = model_name.replace('/', '_')

    def _embedd_data(self, loader: DataLoader):

        y, cls_vector = [], []

        for data in loader:
            ids = data['input_ids'].to(self.device, dtype = torch.long)
            masks = data['attention_mask'].to(self.device, dtype = torch.long)
            labels = data['label'].to(self.device, dtype = torch.long)
            
            output = self.LLM(
                input_ids=ids,
                attention_mask=masks,
            ).last_hidden_state[:, 0, :]

            cls_vector.append(output.cpu().numpy())
            y.append(labels.cpu().numpy().flatten())

        X = np.concatenate(cls_vector, axis=0)
        y = np.hstack(y)

        return X, y
    
    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> None:
        
        X_train, y_train = self._embedd_data(train_loader)
        X_val, y_val = self._embedd_data(val_loader)

        self.xgb.fit(
            X_train, 
            y_train , 
            eval_set=[(X_val, y_val)],
        )
    
    def predict(self, test_loader: DataLoader) -> Tuple:

        X_test, y_test = self._embedd_data(test_loader)
        y_pred = self.xgb.predict(X_test)
        logits = self.xgb.predict_proba(X_test)
        
        metrics = Metrics(logits, y_test).compute_all_metrics()

        return y_pred, metrics
    
    def save(self):
        self.xgb.save_model('weights/xgb_'+self.name+'.json')

    def load(self):
        self.xgb.load_model('weights/xgb_'+self.name+'.json')
        
if __name__=='__main__':
    pass