from .btad import BTAD_CLS_NAMES, BTADDataset, BTAD_ROOT
from .mvtec import MVTEC_CLS_NAMES, MVTecDataset, MVTEC_ROOT
from .visa import VISA_CLS_NAMES, VisaDataset, VISA_ROOT
from .dagm import DAGM_CLS_NAMES, DAGMDataset, DAGM_ROOT
from .dtd import DTD_CLS_NAMES,DTDDataset,DTD_ROOT
from .isic import ISIC_CLS_NAMES,ISICDataset,ISIC_ROOT
from .headct import HEADCT_CLS_NAMES,HEADCTDataset,HEADCT_ROOT
from .brain_mri import BrainMRI_CLS_NAMES,BrainMRIDataset,BrainMRI_ROOT
from .br35h import Br35h_CLS_NAMES,Br35hDataset,Br35h_ROOT
from .endo import ENDO_CLS_NAMES,ENDODataset,ENDO_ROOT
from .kvasir import KVASIR_CLS_NAMES,KVASIRDataset,KVASIR_ROOT
from .ksdd2 import KSDD2_CLS_NAMES,KSDD2Dataset,KSDD2_ROOT
from .resc import RESC_CLS_NAMES,RESCDataset,RESC_ROOT
from torch.utils.data import ConcatDataset

dataset_dict = {
    'btad': (BTAD_CLS_NAMES, BTADDataset, BTAD_ROOT),
    'br35h': (Br35h_CLS_NAMES, Br35hDataset, Br35h_ROOT),
    'brain_mri': (BrainMRI_CLS_NAMES, BrainMRIDataset, BrainMRI_ROOT),
    'dagm': (DAGM_CLS_NAMES, DAGMDataset, DAGM_ROOT),
    'dtd': (DTD_CLS_NAMES, DTDDataset, DTD_ROOT),
    'headct': (HEADCT_CLS_NAMES, HEADCTDataset, HEADCT_ROOT),
    'isic': (ISIC_CLS_NAMES, ISICDataset, ISIC_ROOT),
    'mvtec': (MVTEC_CLS_NAMES, MVTecDataset, MVTEC_ROOT),
    'visa': (VISA_CLS_NAMES, VisaDataset, VISA_ROOT),
    'endo': (ENDO_CLS_NAMES, ENDODataset, ENDO_ROOT),
    'kvasir': (KVASIR_CLS_NAMES, KVASIRDataset, KVASIR_ROOT),
    'ksdd2': (KSDD2_CLS_NAMES,KSDD2Dataset,KSDD2_ROOT),
    'resc': (RESC_CLS_NAMES,RESCDataset,RESC_ROOT),
}

def get_data(dataset_type_list, transform, target_transform, training):
    if not isinstance(dataset_type_list, list):
        dataset_type_list = [dataset_type_list]

    dataset_cls_names_list = []
    dataset_instance_list = []
    dataset_root_list = []
    for dataset_type in dataset_type_list:
        if dataset_dict.get(dataset_type, ''):
            dataset_cls_names, dataset_instance, dataset_root = dataset_dict[dataset_type]
            dataset_instance = dataset_instance(
                clsnames=dataset_cls_names,
                transform=transform,
                target_transform=target_transform,
                training=training
            )

            dataset_cls_names_list.append(dataset_cls_names)
            dataset_instance_list.append(dataset_instance)
            dataset_root_list.append(dataset_root)

        else:
            print(f'Only support {list(dataset_dict.keys())}, but entered {dataset_type}...')
            raise NotImplementedError

    if len(dataset_type_list) > 1:
        dataset_instance = ConcatDataset(dataset_instance_list)
        dataset_cls_names = dataset_cls_names_list
        dataset_root = dataset_root_list
    else:
        dataset_instance = dataset_instance_list[0]
        dataset_cls_names = dataset_cls_names_list[0]
        dataset_root = dataset_root_list[0]

    return dataset_cls_names, dataset_instance, dataset_root
