"""Public DLVP-CLIP model and trainer interfaces."""
__all__ = ["DLVPCLIP", "DLVPCLIPTrainer"]

def __getattr__(name):
    if name == 'DLVPCLIP':
        from .model import DLVPCLIP
        return DLVPCLIP
    if name == 'DLVPCLIPTrainer':
        from .trainer import DLVPCLIPTrainer
        return DLVPCLIPTrainer
    raise AttributeError(name)
