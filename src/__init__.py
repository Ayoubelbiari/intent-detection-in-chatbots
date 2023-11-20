from src.core.train import Trainer
from src.models import LLMMLP, LLMXGB

classifiers = {
    'mlp' : lambda name : Trainer(LLMMLP(name)),
    'xgb' : lambda name : LLMXGB(name),
}