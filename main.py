import argparse
import time

import pandas as pd
from torch.utils.data import DataLoader

import src
from src.core.dataset import CustomDataset
from src.core.grid_search import cv_grid_search
from src.utils.constants import BATCH_SIZE, IDX_CLS

def main(df_test_path: str, detail: str, classifier: str, do_grid_search: bool):
    
    if do_grid_search : cv_grid_search()

    df_test = pd.read_csv(df_test_path)
    start_time = time.time()
    test_set = CustomDataset(df_test, detail)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

    clf = src.classifiers[classifier](detail)
    clf.load()

    pred, metrics = clf.predict(test_loader)
    end_time = time.time()
    avg_time = (end_time - start_time) / len(df_test)

    print(f"Test loss : {metrics['loss']:.4f}, Test accuracy : {metrics['accuracy']:.4f}, Avg. time (s) : {avg_time:.4f}")

    df_test['prediction'] = [IDX_CLS[elt] for elt in pred]
    df_test.to_csv('test_pred.csv', index=False)

if __name__=='__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--grid_search', default=False, help='launch a grid search')
    parser.add_argument('--detail', default='camembert-base', help="llm's name or max features argument")
    parser.add_argument('--classifier', default='mlp', help="classifier's name")
    parser.add_argument('--evaluate', default='data/intent-detection-test.csv', help='Evaluate model performance on test data')

    args = parser.parse_args()

    main(args.evaluate, args.detail, args.classifier, args.grid_search)