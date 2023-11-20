import json

import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.utils.metrics import Metrics
from src.utils.constants import SEED, PATIENCE, CLS_IDX

class TFIDFXGB():
    """
    TF-IDF vectorizer with a XGBoost classifier. Unlike the other models, this model takes the sentences
    as input.
    """
    def __init__(self, max_features=1_000) -> None:
        with open('data/stop_words_french.json', 'r') as file:
            sw = json.load(file)
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 3),
        ) # remove stop_words
        self.clf = XGBClassifier(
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
        self.mf = str(max_features)
    
    def fit(self, df_train: pd.DataFrame, df_val: pd.DataFrame) -> None:
        
        X_train = self.tfidf.fit_transform(df_train['text'])
        X_val = self.tfidf.transform(df_val['text'])

        y_train = np.array([CLS_IDX[e] for e in df_train['label']])
        y_val = np.array([CLS_IDX[e] for e in df_val['label']])
        
        self.clf.fit(
            X_train, 
            y_train, 
            eval_set=[(X_val, y_val)],
        )

    def predict(self, df_test: pd.DataFrame):
        
        X_test = self.tfidf.transform(df_test['text'])
        y_test = np.array([CLS_IDX[e] for e in df_test['label']])
        y_pred = self.clf.predict(X_test)
        logits = self.clf.predict_proba(X_test)

        metrics = Metrics(logits, y_test).compute_all_metrics()

        return y_pred, metrics

    def save(self):
        pipeline = Pipeline([
            ('tfidf', self.tfidf),
            ('clf', self.clf)
        ])
        joblib.dump(pipeline, 'weights/xgb_tf_idf_'+self.mf+'_max_features.pkl')

    def load(self):
        pipeline = joblib.load('weights/xgb_tf_idf_'+self.mf+'_max_features.pkl')
        self.tfidf = pipeline.named_steps['tfidf']
        self.clf = pipeline.named_steps['clf']

if __name__=='__main__':
    pass