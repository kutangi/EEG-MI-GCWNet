import torch.nn.functional as F
import torch
from torch.nn import init
from torch import nn


class PowerGCN(nn.Module):
    def __init__(self, units, activation='elu', negative_slope=0.01):
        super(PowerGCN, self).__init__()
        self.units = units
        self.activation = activation
        self.feature = FeatureTransformer(operation_type='square', activation=self.activation)
        self.negative_slope = negative_slope
        self.batch_norm0 = nn.BatchNorm1d(22)
        self.gnn = SkipConnectionLayer(0.8)
        self.seattntion2 = SpatialAttention(3)

    def forward(self, input_x):
        input_x1 = input_x.permute([0, 2, 3, 1])  # Permute the input tensor for correct shape
        batch_size, input_channels, length, dim = input_x1.shape
        input_x_2 = self.feature(input_x1)  # Apply feature transformation
        power_feature = input_x_2.view(batch_size, input_channels, dim)
        power_feature = self.seattntion2(power_feature)  # Apply spatial attention
        manhattan_scores = self.compute_manhattan_scores(power_feature)  # Calculate Manhattan distances for adjacency
        x_graph = self.preprocess_adj(manhattan_scores)  # Preprocess the adjacency matrix
        input_x = input_x.reshape(batch_size, input_channels, -1)
        output_x = self.gnn(x_graph, input_x)  # Apply the graph neural network layer with skip connection
        output_x = output_x.view(batch_size, dim, input_channels, length)
        return output_x

    def compute_manhattan_scores(self, features):
        # Calculate Manhattan distance between feature vectors
        features_expanded_i = features.unsqueeze(2)
        features_expanded_j = features.unsqueeze(1)
        manhattan_distances = torch.sum(
            torch.abs(features_expanded_i - features_expanded_j), dim=-1)
        adjacency = (manhattan_distances <= 1.0).float()  # Create adjacency matrix based on distance threshold
        return adjacency

    @staticmethod
    def preprocess_adj(adj):
        # Preprocess the adjacency matrix (including self-connections)
        batch_size, channels, _ = adj.shape
        identity = torch.eye(channels, device=adj.device).unsqueeze(0).repeat(batch_size, 1, 1)  # Add self-loops
        adj = adj + identity
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # Degree normalization
        diag = deg.pow(-1)
        diag = diag.expand(-1, -1, channels)
        adj_normalized = diag * adj  # Normalize adjacency matrix
        return adj_normalized


class SkipConnectionLayer(nn.Module):
    def __init__(self, alpha=0.5):
        super(SkipConnectionLayer, self).__init__()
        self.alpha = alpha  # Skip connection weight

    def forward(self, adjacency, nodes):
        # Apply skip connection where nodes are aggregated using adjacency matrix
        agg_nodes = self.alpha * torch.matmul(adjacency, nodes) + (1 - self.alpha) * nodes
        return agg_nodes


class FeatureTransformer(nn.Module):
    def __init__(self, operation_type='square', activation=None, kernel_size=3):
        super(FeatureTransformer, self).__init__()
        self.operation_type = operation_type
        self.activation = activation
        self.kernel_size = kernel_size
        if operation_type == 'conv':
            self.conv = nn.Conv2d(22, 22, kernel_size=kernel_size,
                                  padding=kernel_size // 2)  # Convolution layer for feature transformation

    def forward(self, input_x_2):
        # Apply feature transformation based on the chosen operation type
        if self.operation_type == 'square':
            input_x_2 = input_x_2 ** 2  # Square the input features
            power_feature = input_x_2.mean(dim=2, keepdim=True)  # Compute mean over a dimension
        elif self.operation_type == 'max':
            power_feature = torch.max(input_x_2, dim=2, keepdim=True).values  # Max pooling
        elif self.operation_type == 'normalize':
            mean = input_x_2.mean(dim=2, keepdim=True)
            std = input_x_2.std(dim=2, keepdim=True)
            power_feature = (input_x_2 - mean) / (std + 1e-6)  # Normalize the features
            power_feature = torch.max(power_feature, dim=2, keepdim=True).values
        elif self.operation_type == 'conv':
            input_x_2 = self.conv(input_x_2)  # Apply convolution
            power_feature = torch.max(input_x_2, dim=2, keepdim=True).values
        elif self.operation_type == 'relu':
            power_feature = F.relu(input_x_2)  # Apply ReLU activation
        else:
            raise ValueError("Unsupported operation_type")

        # Apply activation function if specified
        if self.activation == 'relu':
            power_feature = F.relu(power_feature)
        elif self.activation == 'elu':
            power_feature = F.elu(power_feature)

        return power_feature


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=3):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv1d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2,
                              bias=False)  # Convolution for spatial attention
        self.sigmoid = nn.Sigmoid()  # Sigmoid function for attention weights

    def forward(self, x):
        # Compute attention using average and max pooling
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)  # Concatenate average and max pooled features
        out = self.sigmoid(self.conv(concat))  # Apply convolution and sigmoid for attention
        return x * out + x  # Apply attention to the input

