import math

import torch
from torch_geometric.utils import add_remaining_self_loops
from torch_scatter import scatter_add
from torch_geometric.nn.conv import MessagePassing
from torch.nn import Linear
import torch.nn.functional as F
from torch.nn import Parameter, init
from torch_geometric.nn.inits import glorot

def gcn_norm(edge_index, edge_weight=None, num_nodes=None, improved=False,
             add_self_loops = True, dtype=None):
    fill_value = 2. if improved else 1.
    num_nodes = int(edge_index.max()) + 1 if num_nodes is None else num_nodes
    if edge_weight is None:
        edge_weight = torch.ones((edge_index.size(1),), dtype=dtype,
                                 device=edge_index.device)

    if add_self_loops:
        edge_index, tmp_edge_weight = add_remaining_self_loops(
            edge_index, edge_weight, fill_value, num_nodes)
        assert tmp_edge_weight is not None
        edge_weight = tmp_edge_weight

    row, col = edge_index[0], edge_index[1]
    deg = scatter_add(edge_weight, col, dim=0, dim_size=num_nodes)
    deg_inv_sqrt = deg.pow_(-0.5)
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
    return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]


class Prop(MessagePassing):
    def __init__(self, num_classes,num_node, K, **kwargs):
        super(Prop, self).__init__(aggr='add', **kwargs)
        self.K = K
        self.d_k = math.sqrt(num_classes)
        self.alpha_src_v = None
        self.weight = Parameter(torch.Tensor(1, self.K + 1))
        self.pps = None


    def forward(self, x, edge_index, edge_weight=None):
        edge_index, norm = gcn_norm(edge_index, edge_weight, x.size(0), dtype=x.dtype)
        preds = []
        preds.append(x)
        x_0 = x * 0.1
        out_pps = x.unsqueeze(1)
        for k in range(self.K):
            x = (self.propagate(edge_index, x=x, norm=norm)) * 0.9 + x_0
            preds.append(x)
            # if k == 0:
            #     edge_index, norm = gcn_norm(edge_index, edge_weight, x.size(0), dtype=x.dtype,add_self_loops = True)

        self.pps = torch.stack(preds, dim=1)
        X_K  = torch.transpose(self.pps, dim0=1, dim1=2)
        alpha_src = torch.matmul(out_pps, X_K)
        alpha_src = alpha_src.squeeze()
        self.alpha_src_v = F.sigmoid(alpha_src)
        alpha_src = self.alpha_src_v.unsqueeze(1)
        out = torch.matmul(alpha_src,self.pps)
        out = out.squeeze()

        return out

    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j

    def __repr__(self):
        return '{}(K={})'.format(self.__class__.__name__, self.K)



class Net(torch.nn.Module):
    def __init__(self, dataset,args):
        super(Net, self).__init__()
        self.lin1 = Linear(dataset.num_features, args.hidden,bias = True)
        self.lin2 = Linear(args.hidden, dataset.num_classes,bias = True)
        self.prop = Prop(dataset.num_classes, args.node, args.K)
        self.args = args

    def reset_parameters(self):

        self.lin1.reset_parameters()
        self.lin2.reset_parameters()


    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = F.dropout(x, p = self.args.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p = self.args.dropout, training=self.training)
        x = (self.lin2(x))

        x = (self.prop(x, edge_index))
        return F.log_softmax(x, dim=1)
