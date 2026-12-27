"""Phase 2 - Role 2: loss functions for the imbalanced sarcasm labels."""
import torch
import torch.nn as nn
import torch.nn.functional as F


# el loss beta3 phase 1: ghaltet el sarcasm takallef aktar 3ala ad ma howa a'aliya
def weighted_ce(class_weights, smoothing=0.0):
    return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=smoothing)


# focal loss: bet'allel wazn el tweets el sahla aashan el model yerakkez fi el sa3ba
class FocalLoss(nn.Module):
    def __init__(self, class_weights, gamma=2.0, smoothing=0.0):
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, logits, labels):
        ce = F.cross_entropy(logits, labels, reduction="none", label_smoothing=self.smoothing)
        # p_true = el model wathe' ad eh fi el egaba el sah
        p_true = torch.softmax(logits, dim=1).gather(1, labels.unsqueeze(1)).squeeze(1)
        weights = self.class_weights[labels]
        return (weights * (1 - p_true) ** self.gamma * ce).sum() / weights.sum()
