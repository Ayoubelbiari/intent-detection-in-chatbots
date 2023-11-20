from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModel

class MLP(nn.Module):
    """
    Multi Layer Percepron model
    """
    def __init__(self, d_input: int):
        super().__init__()
        self.fc1 = nn.Linear(d_input, d_input, bias=True)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(d_input, 9)
        self.softmax = nn.Softmax(dim=1) 
        
    def forward(self, x: torch.tensor):

        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        output = self.softmax(x)

        return output
    
class LLMMLP(nn.Module):
    """
    Large Language Model with a MLP head
    """
    def __init__(self, llm_name: Optional[str] = 'camembert-base') -> None:
        super().__init__()
        self.LLM = AutoModel.from_pretrained(llm_name)
        self.classifier = MLP(self.LLM.config.hidden_size)
        self.name = llm_name.replace('/', '_')
    
    def forward(self, input_ids: torch.tensor, attention_mask: torch.tensor):
        
        output = self.LLM(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        cls_vector = output.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_vector)

        return logits
    
if __name__=='__main__':
    model = LLMMLP()
    if model(torch.tensor([[5, 2, 6]]), torch.tensor([[1, 1, 1]])).shape == (1, 9):
        print("test passed")
    print('test failed')