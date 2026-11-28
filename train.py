import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import os
from pathlib import Path
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
from tqdm import tqdm
import argparse
import json
import torch

from tools import write2csv, setup_paths, setup_seed, log_metrics, Logger
from dataset import get_data
from method import DLVPCLIPTrainer

def train(args):
    setup_seed(args.seed)
    epochs = args.epoch
    learning_rate = args.learning_rate
    batch_size = args.batch_size
    image_size = args.image_size
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    save_fig = args.save_fig

    model_name, image_dir, csv_path, log_path, ckp_path, tensorboard_logger = setup_paths(args)
    logger = Logger(log_path)

    for key, value in sorted(vars(args).items()):
        if key in {'use_hsf', 'k_clusters'}:
            continue
        logger.info(f'{key} = {value}')

    logger.info('Model name: {:}'.format(model_name))

    config_path = Path(__file__).resolve().parent / 'model_configs' / f'{args.model}.json'

    with open(config_path, 'r') as f:
        model_configs = json.load(f)

    n_layers = model_configs['vision_cfg']['layers']
    substage = n_layers // 4
    features_list = [substage, substage * 2, substage * 3, substage * 4]

    # VisA takes precedence if several auxiliary datasets are combined.
    training_datasets = args.training_data if isinstance(args.training_data, list) else [args.training_data]
    amp_enabled = 'visa' not in {name.lower() for name in training_datasets}
    logger.info(f'Training CUDA autocast: {amp_enabled and device == "cuda"}')

    model = DLVPCLIPTrainer(
        backbone=args.model,
        feat_list=features_list,
        input_dim=model_configs['vision_cfg']['width'],
        output_dim=model_configs['embed_dim'],
        learning_rate=learning_rate,
        device=device,
        image_size=image_size,
        prompting_depth=args.prompting_depth,
        prompting_length=args.prompting_length,
        prompting_branch=args.prompting_branch,
        prompting_type=args.prompting_type,
        use_hsf=args.use_hsf,
        k_clusters=args.k_clusters,
        amp_enabled=amp_enabled
    ).to(device)

    if args.ckt_path:
        model.load(args.ckt_path)

    train_data_cls_names, train_data, train_data_root = get_data(
        dataset_type_list=args.training_data,
        transform=model.preprocess,
        target_transform=model.transform,
        training=True)

    test_data_cls_names, test_data, test_data_root = get_data(
        dataset_type_list=args.testing_data,
        transform=model.preprocess,
        target_transform=model.transform,
        training=False)

    logger.info('Data Root: training, {:}; testing, {:}'.format(train_data_root, test_data_root))

    train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=batch_size, shuffle=False)



    for epoch in tqdm(range(epochs)):
        loss = model.train_epoch(train_dataloader)

        epoch_checkpoint = f'{ckp_path}_epoch_{epoch + 1:03d}.pth'
        model.save(epoch_checkpoint)
        logger.info(f'Saved epoch checkpoint: {epoch_checkpoint}')

        if (epoch + 1) % args.print_freq == 0:
            logger.info('epoch [{}/{}], loss:{:.4f}'.format(epoch + 1, epochs, loss))
            tensorboard_logger.add_scalar('loss', loss, epoch)

        if (epoch + 1) % args.valid_freq == 0 or (epoch == epochs - 1):
            if epoch == epochs - 1:
                save_fig_flag = save_fig
            else:
                save_fig_flag = False

            logger.info('=============================Testing ====================================')
            metric_dict = model.evaluation(
                test_dataloader,
                test_data_cls_names,
                save_fig_flag,
                image_dir,
            )

            log_metrics(
                metric_dict,
                logger,
                tensorboard_logger,
                epoch
            )

            image_auroc = metric_dict['Average']['auroc_im']

            # if image_auroc > best_image_auroc:
            #     for k in metric_dict.keys():
            #         write2csv(metric_dict[k], test_data_cls_names, k, csv_path)
            #
            #     ckp_path_best = ckp_path + '_best.pth'
            #     model.save(ckp_path_best)
            #     best_image_auroc = image_auroc

def str2bool(v):
    return v.lower() in ("yes", "true", "t", "1")

if __name__ == '__main__':
    parser = argparse.ArgumentParser("DLVP-CLIP", add_help=True)

    parser.add_argument("--training_data", type=str, default=["mvtec"], nargs='+',
                        help="Datasets for training (default: ['mvtec'])")
    parser.add_argument("--testing_data", type=str, default="brain_mri", help="Dataset used for evaluation")

    parser.add_argument("--save_path", type=str, default='./workspaces',
                        help="Directory to save results (default: './workspaces')")

    parser.add_argument("--model", type=str, default="ViT-L-14-336",
                        choices=["ViT-L-14-336"],
                        help="The CLIP model to be used (default: 'ViT-L-14-336')")

    parser.add_argument("--save_fig", type=str2bool, default=False,
                        help="Save figures for visualizations (default: False)")
    parser.add_argument("--ckt_path", type=str, default='', help="Path to the pre-trained model (default: '')")

    parser.add_argument("--exp_indx", type=int, default=0, help="Index of the experiment (default: 0)")
    parser.add_argument("--epoch", type=int, default=10, help="Number of epochs (default: 10)")
    parser.add_argument("--learning_rate", type=float, default=0.00015, help="Learning rate (default: 0.00015)")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (default: 1)")

    parser.add_argument("--image_size", type=int, default=518, help="Size of the input images (default: 518)")
    parser.add_argument("--print_freq", type=int, default=1, help="Frequency of print statements (default: 1)")
    parser.add_argument("--valid_freq", type=int, default=1, help="Frequency of validation (default: 1)")

    parser.add_argument("--prompting_depth", type=int, default=9, help="Depth of prompting (default: 9)")
    parser.add_argument("--prompting_length", type=int, default=4, help="Length of prompting (default: 4)")
    parser.add_argument("--prompting_type", type=str, default='SD', choices=['SD'],
                        help="Type of prompting. 'S' for Static, 'D' for Dynamic, 'SD' for both (default: 'SD')")
    parser.add_argument("--prompting_branch", type=str, default='VL', choices=['VL'],
                        help="Branch of prompting. 'V' for Visual, 'L' for Language, 'VL' for both (default: 'VL')")

    parser.add_argument("--use_hsf", type=str2bool, default=False,
                        help="Use legacy HSF aggregation (default: False; supplied checkpoint requires False)")
    parser.add_argument("--k_clusters", type=int, default=20, help="Number of clusters (default: 20)")

    parser.add_argument("--seed", type=int, default=111)
    args = parser.parse_args()

    if args.batch_size != 1:
        raise NotImplementedError(
            "Currently, only batch size of 1 is supported due to unresolved bugs. Please set --batch_size to 1.")

    train(args)

