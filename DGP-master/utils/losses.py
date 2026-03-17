import torch
from torch import nn
import torch.nn.functional as F
from torch.autograd import Variable
from .general import check_tensor_shape
class NT_Xent(nn.Module):
    def __init__(self, batch_size, temperature):
        super(NT_Xent, self).__init__()
        self.batch_size = batch_size
        self.temperature = temperature

        self.mask = self.mask_correlated_samples(batch_size)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.similarity_f = nn.CosineSimilarity(dim=2)

    def mask_correlated_samples(self, batch_size):
        N = 2 * batch_size
        mask = torch.ones((N, N), dtype=torch.bool)
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        return mask

    def forward(self, z_i, z_j):
        N = 2 * self.batch_size

        z = torch.cat((z_i, z_j), dim=0)

        sim = self.similarity_f(z.unsqueeze(1), z.unsqueeze(0)) / self.temperature
        sim_i_j = torch.diag(sim, self.batch_size)
        sim_j_i = torch.diag(sim, -self.batch_size)

        # We have 2N samples, but with Distributed training every GPU gets N examples too, resulting in: 2xNxN
        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_samples = sim[self.mask].reshape(N, -1)

        labels = torch.zeros(N).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N
        return loss

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence


def define_loss(args):
    if args.loss == "ce_surv":
        loss = CrossEntropySurvLoss(alpha=0.0)
    elif args.loss == "nll_surv":
        loss = NLLSurvLoss(alpha=0.0)
    elif args.loss == "nll_surv_ce":
        loss = [NLLSurvLoss(alpha=0.0), nn.CrossEntropyLoss()]
    elif args.loss == "nll_surv_l1":
        loss = [NLLSurvLoss(alpha=0.0), nn.L1Loss()]
    elif args.loss == "nll_surv_mse":
        loss = [NLLSurvLoss(alpha=0.0), nn.MSELoss()]
    elif args.loss == "nll_surv_kl":
        loss = [NLLSurvLoss(alpha=0.0), KLLoss()]
    elif args.loss == "nll_surv_cos":
        loss = [NLLSurvLoss(alpha=0.0), CosineLoss()]
    else:
        raise NotImplementedError
    return loss


def nll_loss(hazards, S, Y, c, alpha=0.4, eps=1e-7):
    batch_size = len(Y)
    # print(batch_size)
    Y = Y.view(batch_size, 1)  # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float()  # censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(1 - hazards, dim=1)  # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    # print(c.shape, S.shape)
    S_padded = torch.cat([torch.ones_like(c), S], 1)  # S(-1) = 0, all patients are alive from (-inf, 0) by definition
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    # h[y] = h(1)
    # S[1] = S(1)
    uncensored_loss = -(1 - c) * (
        torch.log(torch.gather(S_padded, 1, Y).clamp(min=eps)) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps))
    )
    censored_loss = -c * torch.log(torch.gather(S_padded, 1, Y + 1).clamp(min=eps))
    neg_l = censored_loss + uncensored_loss
    loss = (1 - alpha) * neg_l + alpha * uncensored_loss
    # print(loss)
    loss = loss.mean()
    return loss


def ce_loss(hazards, S, Y, c, alpha=0.4, eps=1e-7):
    batch_size = len(Y)
    Y = Y.view(batch_size, 1)  # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float()  # censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(1 - hazards, dim=1)  # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    # h[y] = h(1)
    # S[1] = S(1)
    S_padded = torch.cat([torch.ones_like(c), S], 1)
    reg = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y) + eps) + torch.log(torch.gather(hazards, 1, Y).clamp(min=eps)))
    ce_l = -c * torch.log(torch.gather(S, 1, Y).clamp(min=eps)) - (1 - c) * torch.log(1 - torch.gather(S, 1, Y).clamp(min=eps))
    loss = (1 - alpha) * ce_l + alpha * reg
    loss = loss.mean()
    return loss



def list_mle(y_pred, y_true, k=None, eps=1e-10):
    """
    y_pred : batch x n_items (各样本的 n_items 可不同)
    y_true : batch x n_items
    k: 采样文档数量（若为 None 则使用全部文档）
    """
    batch_losses = []

    for i in range(y_pred.shape[0]):
        # 提取当前样本的预测和标签
        pred = y_pred[i]  # (n_items,)
        true = y_true[i]  # (n_items,)

        # 移除无效的填充值（假设用 -inf 标记无效位置）
        valid_mask = (true != -float('inf')) & (~torch.isnan(true))
        pred = pred[valid_mask]
        true = true[valid_mask]
        n_items = pred.shape[0]
        # print(true)
        # 若 k 存在且有效，则随机采样 k 个文档
        if k is not None and k < n_items:
            indices = torch.randperm(n_items)[:k]
            pred = pred[indices]
            true = true[indices]
            n_items = k

        # 按真实标签升序排列（从低到高）
        _, sorted_indices = torch.sort(true, descending=False)
        # print(sorted_indices)
        pred_sorted = pred[sorted_indices]
        # print(pred_sorted)
        # 计算 ListMLE 损失
        cumsum = pred_sorted.exp().flip(dims=[0]).cumsum(dim=0).flip(dims=[0])
        loss = (torch.log(cumsum + eps) - pred_sorted).mean()

        batch_losses.append(loss)

    # 返回各样本的损失均值
    return torch.stack(batch_losses).mean()

def cox_loss(hazards, S):
    current_S_len = S.shape[-1]
    R_mat = np.zeros([current_S_len, current_S_len], dtype=int)
    for i in range(current_S_len):
        for j in range(current_S_len):
            R_mat[i, j] = S[j] >= S[i]

    R_mat = torch.FloatTensor(R_mat).to(hazards.device)
    theta = hazards.reshape(-1)
    exp_theta = torch.exp(theta)
    loss_cox = -torch.mean(theta - torch.log(torch.sum(exp_theta * R_mat, dim=1)))
    return loss_cox

class CrossEntropySurvLoss(object):
    def __init__(self, alpha=0.15):
        self.alpha = alpha

    def __call__(self, hazards, S, Y, c, alpha=None):
        if alpha is None:
            return ce_loss(hazards, S, Y, c, alpha=self.alpha)
        else:
            return ce_loss(hazards, S, Y, c, alpha=alpha)



class CoxSurvLoss(object):
    def __call__(self, hazards, S, **kwargs):
        # This calculation credit to Travers Ching https://github.com/traversc/cox-nnet
        # Cox-nnet: An artificial neural network method for prognosis prediction of high-throughput omics data
        if isinstance(hazards, list):
            losses = []
            for idx, edge_hazards in enumerate(hazards):
                edge_S = S[idx]
                loss = cox_loss(edge_hazards, edge_S)
                losses.append(loss.unsqueeze(0))
            losses = torch.cat(losses, dim=0)
            # print(losses)
            return torch.mean(losses, dim=-1)
        else:
            return cox_loss(hazards, S)

# loss_fn(hazards=hazards, S=S, Y=Y_hat, c=c, alpha=0)
class NLLSurvLoss(object):
    def __init__(self, alpha=0.15):
        self.alpha = alpha

    def __call__(self, hazards, S, Y, c, alpha=None):
        if alpha is None:
            return nll_loss(hazards, S, Y, c, alpha=self.alpha)
        else:
            return nll_loss(hazards, S, Y, c, alpha=alpha)


class KLLoss(object):
    def __call__(self, y, y_hat):
        return F.kl_div(y_hat.softmax(dim=-1).log(), y.softmax(dim=-1), reduction="sum")


class CosineLoss(object):
    def __call__(self, y, y_hat):
        return 1 - F.cosine_similarity(y, y_hat, dim=1)


class ListMLE(object):
    def __call__(self, score, true_order):
        return list_mle(score, true_order)
