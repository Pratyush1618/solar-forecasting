import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class GatedResidualNetwork(nn.Module):
    """
    GRN as described in the TFT paper.
    """
    def __init__(self, input_size, hidden_size, output_size, dropout=0.1):
        super(GatedResidualNetwork, self).__init__()
        self.lin1 = nn.Linear(input_size, hidden_size)
        self.lin2 = nn.Linear(hidden_size, hidden_size)
        self.glu = nn.Sequential(
            nn.Linear(hidden_size, output_size * 2),
            nn.GLU()
        )
        self.res = nn.Linear(input_size, output_size) if input_size != output_size else nn.Identity()
        self.norm = nn.LayerNorm(output_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        h = F.elu(self.lin1(x))
        h = self.lin2(h)
        h = self.dropout(h)
        h = self.glu(h)
        return self.norm(h + self.res(x))

class STGNNLayer(nn.Module):
    """
    Spatio-Temporal Graph Neural Network layer.
    Applies Graph Convolution to spatial nodes.
    """
    def __init__(self, in_channels, out_channels, adj_matrix, dropout=0.1):
        super(STGNNLayer, self).__init__()
        self.adj = nn.Parameter(torch.FloatTensor(adj_matrix), requires_grad=False)
        self.lin = nn.Linear(in_channels, out_channels)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x shape: [batch, seq_len, num_nodes, in_channels]
        # Spatial aggregation: A * X
        out = torch.einsum('ij,btjk->btik', self.adj, x)
        out = self.lin(out)
        return self.dropout(F.relu(out))

class QuantileTFT(nn.Module):
    """
    A simplified Temporal Fusion Transformer for multi-quantile forecasting.
    Optimized for multi-variate weather inputs.
    """
    def __init__(self, num_nodes, num_features, hidden_size, adj_matrix, dropout=0.1, quantiles=[0.1, 0.5, 0.9]):
        super(QuantileTFT, self).__init__()
        self.num_nodes = num_nodes
        self.quantiles = quantiles
        
        # 1. Spatial Processing (ST-GNN)
        self.st_gnn = STGNNLayer(num_features, hidden_size, adj_matrix, dropout=dropout)
        
        # 2. Temporal Processing (LSTM)
        # We process nodes in the batch dimension, so input size is just hidden_size
        self.lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True, dropout=dropout, num_layers=2)
        
        # 3. MLP Heads for each quantile
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Linear(hidden_size // 2, 1)
            ) for _ in quantiles
        ])
        
    def forward(self, x):
        # x shape: [batch, seq_len, num_nodes, num_features]
        batch_size, seq_len, num_nodes, _ = x.shape
        
        # 1. Spatial Layer (Graph Convolution)
        s_feat = self.st_gnn(x) # [batch, seq_len, num_nodes, hidden_size]
        
        # 2. Reshape nodes into batch dimension for parallel temporal processing
        # [batch, seq_len, num_nodes, hidden_size] -> [batch * num_nodes, seq_len, hidden_size]
        t_feat = s_feat.permute(0, 2, 1, 3).reshape(batch_size * num_nodes, seq_len, s_feat.size(-1))
        
        # 3. Temporal Layer (LSTM)
        output, _ = self.lstm(t_feat) # [batch * num_nodes, seq_len, hidden_size]
        
        # 4. Last time step hidden state
        last_h = output[:, -1, :] # [batch * num_nodes, hidden_size]
        
        # 5. Multi-quantile output heads
        preds = []
        for head in self.heads:
            preds.append(head(last_h)) # [batch * num_nodes, 1]
            
        # Stack quantiles and reshape back to [batch, num_nodes, num_quantiles]
        out = torch.stack(preds, dim=-1).squeeze(1) # [batch * num_nodes, num_quantiles]
        return out.view(batch_size, num_nodes, len(self.quantiles))

def pinball_loss(preds, targets, quantiles=[0.1, 0.5, 0.9]):
    """
    Quantile Loss (Pinball Loss)
    """
    losses = []
    for i, q in enumerate(quantiles):
        errors = targets - preds[:, i]
        loss = torch.max(q * errors, (q - 1) * errors)
        losses.append(loss.mean())
    return torch.stack(losses).mean()

if __name__ == "__main__":
    # Test initialization
    adj = np.array([[1.0]])
    model = QuantileTFT(num_nodes=1, num_imfs=5, hidden_size=64, adj_matrix=adj)
    print("VMD-STGNN-QuantileTFT Model Initialized.")
    
    # Test forward pass
    x = torch.randn(32, 24, 1, 5) # [batch, seq, node, imfs]
    y = model(x)
    print(f"Output shape: {y.shape}") # Expect [32, 3]
