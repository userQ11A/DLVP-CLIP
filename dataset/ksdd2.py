import os
from .base_dataset import BaseDataset
from config import DATA_ROOT

'''dataset source: https://ieeexplore.ieee.org/document/9434087/references#references'''
KSDD2_CLS_NAMES = [
    'ksdd2',
]
KSDD2_ROOT = os.path.join(DATA_ROOT, 'KolektorSDD2')

class KSDD2Dataset(BaseDataset):
    def __init__(self, transform, target_transform, clsnames=KSDD2_CLS_NAMES, aug_rate=0.0, root=KSDD2_ROOT, training=True):
        super(KSDD2Dataset, self).__init__(
            clsnames=clsnames, transform=transform, target_transform=target_transform,
            root=root, aug_rate=aug_rate, training=training
        )

