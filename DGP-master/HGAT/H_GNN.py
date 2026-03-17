import torch
from torch import nn
from .layers import HGNN_conv, HGATConv, HGNN_classifier, Attn_Net, MLP, Global_Pooling, aggregation, Attn_Net_Gated
import torch.nn.functional as F
from torch.autograd import Variable
from itertools import chain
import numpy as np
from collections import defaultdict


class HGAT(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hid_channels: int,
        out_channels: int,
        atten_channels: int,
        n_classes: int,
        bias: bool = True,
        drop_rate: float = 0.5,
        atten_neg_slope: float = 0.2,
    ):
        super().__init__()

        self.layer1 = HGATConv(in_channels, hid_channels, atten_channels)
        self.layer2 = HGATConv(hid_channels, out_channels, atten_channels)

        self.e_classifier = HGNN_classifier(out_channels, n_classes)   # for nll_surv


    def forward(self, X: torch.Tensor, hg: "dhg.Hypergraph", diag_attn_scores, attention_only=False) -> torch.Tensor:


        Y = hg.v2e(X, aggr="mean", v2e_weight=diag_attn_scores[hg.v2e_src])

        X, Y, x_attn_1, y_attn_1 = self.layer1(X, Y, hg)
        X_, Y_, x_attn_2, y_attn_2 = self.layer2(X, Y, hg)


        if attention_only:
            return x_attn_2, y_attn_2

        e_logits = self.e_classifier(Y_)

        return e_logits, x_attn_2
        # return X_, Y_
