import os
from .base_dataset import BaseDataset
from config import DATA_ROOT

'''dataset source: http://mv.cvc.uab.es/projects/colon-qa/cvccolondb'''
RESC_CLS_NAMES = [
    'resc',
]
RESC_ROOT = os.path.join(DATA_ROOT, 'RESC')

class RESCDataset(BaseDataset):
    def __init__(self, transform, target_transform, clsnames=RESC_CLS_NAMES, aug_rate=0.0, root=RESC_ROOT, training=True):
        super(RESCDataset, self).__init__(
            clsnames=clsnames, transform=transform, target_transform=target_transform,
            root=root, aug_rate=aug_rate, training=training
        )

