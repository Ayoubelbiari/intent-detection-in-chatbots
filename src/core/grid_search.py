import logging

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.utils.cross_validation import CrossValidation
from src.core.dataset import CustomDataset
from src.core.train import Trainer
from src.models import LLMMLP, LLMXGB, TFIDFXGB
from src.utils.constants import SEED, BATCH_SIZE

torch.manual_seed(SEED)
np.random.seed(SEED)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)-8s %(message)s',
    datefmt='%a, %d %b %Y %H:%M:%S',
    filename='logs/train.log',
    filemode='w',
)

df = pd.read_csv("data/intent-detection-train-augmented.csv")
df = df.sample(frac=1, random_state=SEED)

llms = [
    'camembert-base', 
    'flaubert/flaubert_base_cased', 
    'camembert/camembert-base-ccnet',
]
    
classifiers = {
    'mlp' : lambda name : Trainer(LLMMLP(name)),
    'xgb' : lambda name : LLMXGB(name),
    'tfidf' : lambda params : TFIDFXGB(params),
}

tfidf_params = [10, 100, 1000]

h_params = {
    'mlp' : llms,
    'xgb' : llms,
    'tfidf' : tfidf_params,
}

def cv_grid_search() -> None:
    """
    The grid search method, where we test combiantions of models and select the best one using 5-fold
    cross validation.
    """
    print('Grid search has started')
    
    best_loss = float('inf')
    for clf_name in classifiers :
        for params in h_params[clf_name]:
            
            param_name = ' llm' if clf_name!='tfidf' else ' max_features'    

            logging.info('Cross validation of '+ clf_name + ' with ' + str(params) + param_name)
            print(' * Cross validation of '+ clf_name + ' with ' + str(params) + param_name)

            cv = CrossValidation(df, k=5)
            best_cv_loss = float('inf')

            for idx in range(cv.k):
                
                df_train, df_val = cv.splitdata()
                
                if clf_name != 'tfidf' :
                    train_set = CustomDataset(df_train, params)
                    val_set = CustomDataset(df_val, params)
                    
                    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
                    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
                else :
                    train_loader = df_train
                    val_loader = df_val

                clf = classifiers[clf_name](params)
                clf.fit(train_loader, val_loader)

                _, metrics = clf.predict(val_loader)
                cv.update_metrics(metrics)

                result = f"{idx + 1}-fold: " + ", ".join(f"validation {key}: {value: .4f}" for key, value in metrics.items())
                logging.info(result)
                print(' -> '+result)

                if best_cv_loss > metrics['loss']:
                    clf.save()
                    best_cv_loss = metrics['loss']

            avg_metrics = cv.average_metrics()

            result = "The average validation metrics - " + ", ".join(f"{key}: {value: .4f}" for key, value in avg_metrics.items())
            logging.info(result)
            print( ' -> '+result)

            if best_loss > avg_metrics['loss']:
                best_loss = avg_metrics['loss']
                best_model = [clf_name, params]

    df_test = pd.read_csv("data/intent-detection-test.csv")

    if best_model[0] != 'tfidf':
        test_set = CustomDataset(df_test, best_model[1])
        test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    else:
        test_loader = df_test

    clf = classifiers[best_model[0]](best_model[1])
    clf.load()

    _, metrics = clf.predict(test_loader)

    logging.info('The best model is '+str(best_model[1])+' with '+str(best_model[0])+' classifier')
    logging.info(f", ".join(f"test {key}: {value:.4f}" for key, value in metrics.items()))

if __name__ == '__main__':
    cv_grid_search()