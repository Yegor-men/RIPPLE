import torch
from torch import nn


class ClassLabelConditioner(nn.Module):
    """Shared class/PAD vocabulary with active, left-padded working slots.

    PAD is trainable and never attention-masked. A null label produces only
    PAD tokens; there is no separate null token or learned per-slot array.
    """

    def __init__(self, num_classes: int, token_count: int, d_channels: int):
        super().__init__()
        self.num_classes = int(num_classes)
        self.pad_token_id = self.num_classes
        self.null_label = self.pad_token_id
        self.token_count = int(token_count)
        self.d_channels = int(d_channels)
        if min(self.num_classes, self.token_count, self.d_channels) < 1:
            raise ValueError("Class count, token count and width must be positive")
        self.embedding = nn.Embedding(self.num_classes + 1, self.d_channels)

    def token_ids(self, labels: torch.Tensor) -> torch.Tensor:
        labels = labels.to(dtype=torch.long)
        if labels.ndim != 1 or bool(((labels < 0) | (labels > self.null_label)).any()):
            raise ValueError("Labels must be [B] class IDs or the PAD/null ID")
        tokens = labels.new_full((labels.shape[0], self.token_count), self.pad_token_id)
        tokens[:, -1] = labels
        return tokens

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        return self.embedding(self.token_ids(labels))
