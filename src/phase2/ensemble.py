"""Phase 2 - Role 1: combine several trained models."""
import numpy as np


# benakhod motawaset ehtemalat kaza model, zay lagna betsawwet sawa
def average_probs(prob_list):
    return np.mean(np.stack(prob_list), axis=0)
