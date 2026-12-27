"""Phase 2 - Role 3: MARBERTv2 with different pooling and an optional sentiment task."""
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class MarbertClassifier(nn.Module):
    def __init__(self, model_name, pooling="cls", dropout=0.1, use_sentiment=False, pretrained=True):
        super().__init__()
        self.pooling = pooling
        # dropout beyetghayar gowa MARBERT kaman, mesh fi akher layer bas
        drop = {"hidden_dropout_prob": dropout, "attention_probs_dropout_prob": dropout}
        if pretrained:
            self.bert = AutoModel.from_pretrained(model_name, **drop)
        else:
            # lel app: shakl el model bas, l'en el weights el metdarraba hateegy men el file beta3na
            self.bert = AutoModel.from_config(AutoConfig.from_pretrained(model_name, **drop))
        hidden = self.bert.config.hidden_size
        size = hidden * 4 if pooling == "last4" else hidden
        self.dropout = nn.Dropout(dropout)
        self.sarcasm_head = nn.Linear(size, 2)
        # task tanya: NEG / NEU / POS
        self.sentiment_head = nn.Linear(size, 3) if use_sentiment else None
        for head in (self.sarcasm_head, self.sentiment_head):
            if head is not None:
                nn.init.normal_(head.weight, std=0.02)
                nn.init.zeros_(head.bias)

    def forward(self, input_ids, attention_mask):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=self.pooling == "last4",
        )
        if self.pooling == "cls":
            # nafs taree'et phase 1: token wahed beylakhas el tweet
            pooled = out.pooler_output
        elif self.pooling == "mean":
            # motawaset kol el tokens men gheir el padding
            mask = attention_mask.unsqueeze(-1).type_as(out.last_hidden_state)
            pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
        elif self.pooling == "last4":
            # el CLS men akher 4 layers ganb ba3d
            pooled = torch.cat([layer[:, 0] for layer in out.hidden_states[-4:]], dim=1)
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")

        pooled = self.dropout(pooled)
        sentiment = self.sentiment_head(pooled) if self.sentiment_head is not None else None
        return self.sarcasm_head(pooled), sentiment
