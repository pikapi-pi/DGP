from pyexpat import features

import torch
from .utils import *


class GNN(torch.nn.Module):
    def __init__(self, dim_features, dim_target, layers=[6, 6], pooling='max', dropout=0.0, conv='GINConv',
                 gembed=True, **kwargs):
        """
        Parameters
        ----------
        dim_features : TYPE Int
            DESCRIPTION. Number of features of each node
        dim_target : TYPE Int
            DESCRIPTION. Number of outputs
        layers : TYPE, optional List of number of nodes in each layer
            DESCRIPTION. The default is [6,6].
        pooling : TYPE, optional
            DESCRIPTION. The default is 'max'.
        dropout : TYPE, optional
            DESCRIPTION. The default is 0.0.
        conv : TYPE, optional Layer type string {'GINConv','EdgeConv'} supported
            DESCRIPTION. The default is 'GINConv'.
        gembed : TYPE, optional Graph Embedding
            DESCRIPTION. The default is False. Pool node scores or pool node features
        **kwargs : TYPE
            DESCRIPTION.

        Raises
        ------
        NotImplementedError
            DESCRIPTION.

        Returns
        -------
        None.

        """
        super(GNN, self).__init__()
        self.dropout = dropout
        self.embeddings_dim = layers
        self.no_layers = len(self.embeddings_dim)
        self.first_h = []
        self.nns = []
        self.convs = []
        self.linears = []
        self.pooling = {'max': global_max_pool, 'mean': global_mean_pool, 'add': global_add_pool}[pooling]
        self.gembed = gembed  # if True then learn graph embedding for final classification (classify pooled node features) otherwise pool node decision scores

        for layer, out_emb_dim in enumerate(self.embeddings_dim):
            if layer == 0:
                self.first_h = Sequential(Linear(dim_features, out_emb_dim), BatchNorm1d(out_emb_dim), ReLU())
                self.linears.append(Linear(out_emb_dim, dim_target))

            else:
                input_emb_dim = self.embeddings_dim[layer - 1]
                self.linears.append(Linear(out_emb_dim, dim_target))
                if conv == 'GINConv':
                    subnet = Sequential(Linear(input_emb_dim, out_emb_dim), BatchNorm1d(out_emb_dim), ReLU())
                    self.nns.append(subnet)
                    self.convs.append(GINConv(self.nns[-1], **kwargs))  # Eq. 4.2 eps=100, train_eps=False
                elif conv == 'EdgeConv':
                    subnet = Sequential(Linear(2 * input_emb_dim, out_emb_dim), BatchNorm1d(out_emb_dim), ReLU())
                    self.nns.append(subnet)
                    self.convs.append(
                        EdgeConv(self.nns[-1], **kwargs))  # DynamicEdgeConv#EdgeConv                aggr='mean'

                else:
                    raise NotImplementedError

        self.nns = torch.nn.ModuleList(self.nns)
        self.convs = torch.nn.ModuleList(self.convs)
        self.linears = torch.nn.ModuleList(self.linears)  # has got one more for initial input

    def forward(self, data):

        x, edge_index, batch = data.x, data.edge_index, data.batch
        # x, edge_index, batch = features, edge_index, None
        g_logits = 0
        pooling = self.pooling
        Z = 0
        for layer in range(self.no_layers):
            if layer == 0:
                x = self.first_h(x)
                # print(X.shape)
                node_logits = self.linears[layer](x)
                Z += node_logits
                layer_logits = F.dropout(pooling(node_logits, batch), p=self.dropout, training=self.training)
                g_logits += layer_logits
            else:
                x = self.convs[layer - 1](x, edge_index)
                if not self.gembed:
                    node_logits = self.linears[layer](x)
                    Z += node_logits
                    layer_logits = F.dropout(pooling(node_logits, batch), p=self.dropout, training=self.training)
                else:
                    layer_logits = F.dropout(self.linears[layer](pooling(x, batch)), p=self.dropout, training=self.training)
                g_logits += layer_logits

        hazards = torch.sigmoid(g_logits)
        S = torch.cumprod(1 - hazards, dim=1)
        return hazards, S