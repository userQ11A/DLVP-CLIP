import os
from .base_dataset import BaseDataset
from config import DATA_ROOT

'''dataset source: https://ieeexplore.ieee.org/document/9434087/references#references'''
KVASIR_CLS_NAMES = [
    'kvasir',
]
KVASIR_ROOT = os.path.join(DATA_ROOT, 'Kvasir')

class KVASIRDataset(BaseDataset):
    def __init__(self, transform, target_transform, clsnames=KVASIR_CLS_NAMES, aug_rate=0.0, root=KVASIR_ROOT, training=True):
        super(KVASIRDataset, self).__init__(
            clsnames=clsnames, transform=transform, target_transform=target_transform,
            root=root, aug_rate=aug_rate, training=training
        )

