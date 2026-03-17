import torch
import torch.nn as nn


class Attn_Net(nn.Module):

    def __init__(self, L=1024, D=256, dropout=False, n_classes=1):
        super(Attn_Net, self).__init__()
        self.module = [
            nn.Linear(L, D),
            nn.Tanh()]

        if dropout:
            self.module.append(nn.Dropout(0.25))

        self.module.append(nn.Linear(D, n_classes))

        self.module = nn.Sequential(*self.module)

    def forward(self, x):
        attn = self.module(x)
        atten = torch.transpose(attn, 1, 0)
        return torch.mm(atten, x)  # N x n_classes

class HGNN_conv(nn.Module):
    def __init__(self, in_channels, out_channels, bias=True, use_bn: bool = False, drop_rate: float = 0.5, mask_ratio = 0.25,
        is_last: bool = False,):
        super(HGNN_conv, self).__init__()

        self.is_last = is_last
        self.mask_ratio = mask_ratio
        self.bn = nn.BatchNorm1d(out_channels) if use_bn else None
        self.act = nn.LeakyReLU(inplace=True)
        self.drop = nn.Dropout(drop_rate)
        self.theta = nn.Linear(in_channels, out_channels, bias=bias)


    # def reset_parameters(self):
    #     stdv = 1. / math.sqrt(self.weight.size(1))
    #     self.weight.data.uniform_(-stdv, stdv)
    #     if self.bias is not None:
    #         self.bias.data.uniform_(-stdv, stdv)
    def max_mask(self, x):
        dim = x.shape[-1]
        mask_dim = int(dim * self.mask_ratio)
        _, sorted_indices = torch.sort(x.abs(), dim=1, descending=True)
        mask = torch.zeros_like(x, dtype=torch.bool)
        for i in range(x.shape[0]):
            mask[i, sorted_indices[i, :mask_dim]] = True  # 每行前256个最大绝对值的掩码

        result = torch.where(mask, -x, torch.zeros_like(x))
        return  result

    def forward(self, x: torch.Tensor, Hg: "dhg.Hypergraph"):
        # mask_x = self.max_mask(x)
        # x = x + mask_x
        # print(x.shape, Hg.L_HGNN.shape)
        x = self.theta(x)
        if self.bn is not None:
            x = self.bn(x)
        x = Hg.smoothing_with_HGNN(x)
        # mask_x = Hg.smoothing_with_HGNN(mask_x)

        # print(x.shape, Hg.H_neg_1.shape, mask_x.shape)



        if not self.is_last:
            x = self.drop(self.act(x))
        return x


class HGSurvNet(nn.Module):
    def __init__(self, in_dim: int, HGCN_in_dim: int, n_hid: int, out_dim: int, num_classes: int, use_bn: bool = True, drop_rate: float = 0.5):
        super(HGSurvNet, self).__init__()
        self.layers = nn.ModuleList()
        # self.layers.append(nn.Linear(in_dim, HGCN_in_dim))
        self.layers.append(
            HGNN_conv(HGCN_in_dim, n_hid, use_bn=use_bn, drop_rate=drop_rate)
        )
        self.layers.append(
            HGNN_conv(n_hid, out_dim, use_bn=use_bn, is_last=True)
        )
        self.pooling = Attn_Net(out_dim, 128)

        self.classifier = MLP(out_dim, 512, num_classes)


    def forward(self, X: torch.Tensor, hg: "dhg.Hypergraph"):
        for idx, layer in enumerate(self.layers):
            # if idx == 0:
            #     X = layer(X)
            # else:
            X = layer(X, hg)
        graph_x = self.pooling(X)
        # print(graph_x.shape)
        logits = self.classifier(graph_x)
        # print(logits.shape)
        hazards = torch.sigmoid(logits)
        S = torch.cumprod(1 - hazards, dim=-1)
        return hazards, S

class Global_Pooling(nn.Module):
    """
    Simple average pooing layer for node feature
    """

    def __init__(self):
        super(Global_Pooling, self).__init__()

    def forward(self, feat):
        # print(f"In Global_Pooling, feat'shape is {feat.shape}")
        # selected_feat = torch.gather(feat, 0, indices.unsqueeze(1).expand(-1, feat.shape[-1]))
        mean_out = torch.mean(feat, dim=0)
        max_out, _ = torch.max(feat, dim=0)
        return mean_out + max_out

class HGNN_classifier(nn.Module):
    def __init__(self, n_hid, n_class):
        super(HGNN_classifier, self).__init__()
        self.fc1 = nn.Linear(n_hid, n_class)

    def forward(self, x):
        x = self.fc1(x)
        return x

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out