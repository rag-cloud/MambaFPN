"""MambaFPN: 基于 YOLO 骨架思想的语言模型（ultralytics 风格可配置实现）。"""

from .modules import (
    AttentionDownsample,
    AttentionUpsample,
    DecoupledHead,
    FPNNeck,
    MambaBlock,
    RMSNorm,
    selective_scan,
)
from .tasks import MambaFPNModel, TokenEmbedding, parse_model, yaml_model_load

__version__ = '0.1.0'

__all__ = [
    'MambaFPNModel', 'TokenEmbedding', 'parse_model', 'yaml_model_load',
    'MambaBlock', 'AttentionDownsample', 'AttentionUpsample',
    'FPNNeck', 'DecoupledHead', 'RMSNorm', 'selective_scan',
]
