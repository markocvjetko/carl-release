"""
Neural network modules for Lenia RL.

This package contains:
- ConvNext architecture for feature extraction
- Pretraining utilities for next-frame prediction
- RL-compatible backbones for policy learning
"""




__all__ = [
    # ConvNext architecture
    'ConvNextConfig',
    'ConvNextEncoder',
    'ConvNextDecoder',
    'ConvNextForPretraining',
    'ConvNextRLBackbone',
    'convnext_tiny',
    'convnext_small',
    'convnext_base',
    # RL backbone utilities
    'load_pretrained_encoder',
    'create_rl_backbone',
    'LeniaActorCriticBackbone',
    'FrameStacker',
]
