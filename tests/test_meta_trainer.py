# Unit tests for meta_trainer
import torch
from core.meta_trainer import MetaTrainer


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l = torch.nn.Linear(8, 4)

    def forward(self, x):
        return self.l(x)


def test_aggregate_no_error():
    mt = MetaTrainer(Tiny())
    mt.register_node("n1", Tiny(), trust_weight=1.0)
    mt.register_node("n2", Tiny(), trust_weight=2.0)
    mt.aggregate()
    assert mt.get_global_model() is not None