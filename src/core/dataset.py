import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from src.utils.constants import MAX_LEN, CLS_IDX

class CustomDataset(Dataset):
    """
    A class where we tokenize the sentences and prepare the data for the training phase
    """
    def __init__(self, df: pd.DataFrame, llm_name: str) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(llm_name)
        self.text = df.text.to_list()
        self.label = df.label.tolist()

    def __len__(self) -> int:
        return len(self.text)

    def __getitem__(self, index: int) -> dict:
        source = self.tokenizer.batch_encode_plus(
            [self.text[index]], 
            max_length= MAX_LEN, 
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )

        source_ids = source['input_ids'].squeeze()
        source_mask = source['attention_mask'].squeeze()
        
        return {
            'input_ids': source_ids.to(dtype=torch.long), 
            'attention_mask': source_mask.to(dtype=torch.long),
            'label': CLS_IDX[self.label[index]],
        }
    
if __name__=='__main__':

    df = pd.DataFrame({
        'text': ['un', 'un deux', 'un deux trois'],
        'label': ['1', '2', '3']
    })
    
    dataset = CustomDataset(df, "camembert-base")
    
    try:
        dataset.__getitem__(1).keys() == {'input_ids', 'label', 'attention_mask'}
        print('test passed')
    except:
        print('test failed')
