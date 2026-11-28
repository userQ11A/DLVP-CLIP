# DLVP-CLIP

## Datasets

Please download and prepare the datasets following [AdaCLIP's dataset preparation instructions](https://github.com/caoyunkang/AdaCLIP#dataset-preparation).

Place the prepared datasets under `data/`.

## Pretrained Weights

Download the pretrained weights from [Google Drive](https://drive.google.com/drive/folders/1oihJRcmMEAMnBpeJEyIsDB-YRsuzFcgL?usp=sharing) and place them in the `weights/` directory.

## Testing

First, download our pretrained weights and specify the checkpoint path using `--ckt_path`. The following command loads `weights/xx.pth` and evaluates on **MVTec-AD**:

```bash
  python test.py \
  --ckt_path weights/train_on_visa.pth \
  --testing_data mvtec
```

## Training

Run the following command from the repository root to train on **VisA** and validate on **MVTec-AD**:

```bash
  python train.py \
  --training_data visa \
  --testing_data mvtec \
  --save_path ./workspaces/visa_train
```

Run the following command from the repository root to train on **MVTec**

```bash
  python train.py \
  --training_data mvtec \
  --save_path ./workspaces/mvtec_train
```
## Acknowledgements

Our code is mainly based on [AdaCLIP](https://github.com/caoyunkang/AdaCLIP). We thank the authors for their valuable work.
