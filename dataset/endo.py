import os
from .base_dataset import BaseDataset
from config import DATA_ROOT

'''dataset source: https://ieeexplore.ieee.org/document/9434087/references#references'''
ENDO_CLS_NAMES = [
    'endo',
]
ENDO_ROOT = os.path.join(DATA_ROOT, 'Endo')

class ENDODataset(BaseDataset):
    def __init__(self, transform, target_transform, clsnames=ENDO_CLS_NAMES, aug_rate=0.0, root=ENDO_ROOT, training=True):
        super(ENDODataset, self).__init__(
            clsnames=clsnames, transform=transform, target_transform=target_transform,
            root=root, aug_rate=aug_rate, training=training
        )

