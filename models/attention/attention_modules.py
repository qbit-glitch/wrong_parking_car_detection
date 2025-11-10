"""Attention mechanism modules for enhancing feature extraction."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation (SE) Block.
    Paper: https://arxiv.org/abs/1709.01507
    """
    
    def __init__(self, channels: int, reduction: int = 16):
        """
        Initialize SE Block.
        
        Args:
            channels: Number of input channels
            reduction: Reduction ratio for squeeze operation
        """
        super(SEBlock, self).__init__()
        self.channels = channels
        self.reduction = reduction
        
        # Global average pooling
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # Squeeze and excitation
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Output tensor (B, C, H, W)
        """
        b, c, _, _ = x.size()
        
        # Squeeze: Global average pooling
        y = self.avg_pool(x).view(b, c)
        
        # Excitation: FC layers with sigmoid
        y = self.fc(y).view(b, c, 1, 1)
        
        # Scale: Multiply with input
        return x * y.expand_as(x)


class ChannelAttention(nn.Module):
    """Channel Attention Module (part of CBAM)."""
    
    def __init__(self, channels: int, reduction: int = 16):
        """
        Initialize Channel Attention.
        
        Args:
            channels: Number of input channels
            reduction: Reduction ratio
        """
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Channel attention weights (B, C, 1, 1)
        """
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """Spatial Attention Module (part of CBAM)."""
    
    def __init__(self, kernel_size: int = 7):
        """
        Initialize Spatial Attention.
        
        Args:
            kernel_size: Kernel size for convolution
        """
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Spatial attention weights (B, 1, H, W)
        """
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM).
    Paper: https://arxiv.org/abs/1807.06521
    """
    
    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        """
        Initialize CBAM.
        
        Args:
            channels: Number of input channels
            reduction: Reduction ratio for channel attention
            kernel_size: Kernel size for spatial attention
        """
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Output tensor (B, C, H, W)
        """
        # Channel attention first
        x = x * self.channel_attention(x)
        
        # Spatial attention second
        x = x * self.spatial_attention(x)
        
        return x


class SelfAttention(nn.Module):
    """
    Self-Attention Module.
    Implements scaled dot-product attention.
    """
    
    def __init__(self, in_channels: int, out_channels: Optional[int] = None):
        """
        Initialize Self-Attention.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels (default: in_channels)
        """
        super(SelfAttention, self).__init__()
        if out_channels is None:
            out_channels = in_channels
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Query, Key, Value projections
        self.query_conv = nn.Conv2d(in_channels, out_channels // 8, 1)
        self.key_conv = nn.Conv2d(in_channels, out_channels // 8, 1)
        self.value_conv = nn.Conv2d(in_channels, out_channels, 1)
        
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Output tensor (B, C, H, W)
        """
        batch_size, channels, height, width = x.size()
        
        # Generate query, key, value
        proj_query = self.query_conv(x).view(batch_size, -1, width * height).permute(0, 2, 1)  # (B, HW, C//8)
        proj_key = self.key_conv(x).view(batch_size, -1, width * height)  # (B, C//8, HW)
        proj_value = self.value_conv(x).view(batch_size, -1, width * height)  # (B, C, HW)
        
        # Attention scores
        attention = self.softmax(torch.bmm(proj_query, proj_key))  # (B, HW, HW)
        
        # Apply attention to values
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))  # (B, C, HW)
        out = out.view(batch_size, self.out_channels, height, width)  # (B, C, H, W)
        
        # Residual connection
        out = self.gamma * out + x
        
        return out


def apply_attention_to_backbone(backbone: nn.Module, attention_type: str = 'cbam', 
                                channels: Optional[int] = None) -> nn.Module:
    """
    Apply attention mechanism to a backbone network.
    
    Args:
        backbone: Backbone network (e.g., ResNet, EfficientNet)
        attention_type: Type of attention ('cbam', 'se', 'self')
        channels: Number of channels (if None, will be inferred)
        
    Returns:
        Modified backbone with attention
    """
    # This is a placeholder - actual implementation would depend on backbone structure
    # For now, we'll return the backbone as-is and let models integrate attention manually
    return backbone

