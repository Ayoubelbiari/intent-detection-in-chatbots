from collections import defaultdict
from typing import Optional, Tuple, DefaultDict

import pandas as pd

class CrossValidation():
    """
    In this class we provide a dataset, that is split into K-folds. At each call, one fold is used
    as a validation set and the remaininf K-1 folds for training. We also added some methods to
    compute the models performance after cross validation.
    """
    def __init__(self, df: pd.DataFrame, k: Optional[int] = 5) -> None:
        
        self.df = df
        self._counter = 0
        self.step = int(1/k * len(df))
        self.k = k
        self.metrics = defaultdict(int)

    def splitdata(self) -> Tuple[pd.DataFrame, ...]:

        start_index = self.step * self._counter
        end_index = self.step * (self._counter+1) if self._counter < self.k - 1 else len(self.df)
        train_dataframe = pd.concat([self.df.iloc[:start_index], self.df.iloc[end_index+1:]], axis=0)
        val_dataframe = self.df.iloc[start_index: end_index]
        self._counter += 1

        return train_dataframe, val_dataframe
    
    def update_metrics(self, metrics: DefaultDict) -> None:
        self.metrics = {key: val + self.metrics[key] for key, val in metrics.items()}

    def average_metrics(self) -> DefaultDict:
        return {key: val / self.k for key, val in self.metrics.items()}
        
if __name__=='__main__':
    pass