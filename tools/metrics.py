import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

def rescale(x):
    return (x - x.min()) / (x.max() - x.min())

def is_one_class(gt: np.ndarray):
    gt_ravel = gt.ravel()
    return gt_ravel.sum() == 0 or gt_ravel.sum() == gt_ravel.shape[0]

def calculate_px_metrics(gt_px, pr_px):
    if is_one_class(gt_px):
        return 0.0
    return roc_auc_score(gt_px.ravel(), pr_px.ravel()) * 100


def calculate_im_metrics(gt_im, pr_im):
    if is_one_class(gt_im):
        return 0.0, 0.0
    auroc_im = roc_auc_score(gt_im.ravel(), pr_im.ravel())
    ap_im = average_precision_score(gt_im.ravel(), pr_im.ravel())
    return auroc_im * 100, ap_im * 100


def calculate_average_metric(metrics: dict):
    average = {}
    for obj, metric in metrics.items():
        for k, v in metric.items():
            if k not in average:
                average[k] = []
            average[k].append(v)

    for k, v in average.items():
        average[k] = np.mean(v)

    return average

def calculate_metric(results, obj):
    gt_px = []
    pr_px = []

    gt_im = []
    pr_im = []
    pr_sp_list = []

    use_sp = obj in [ 'macaroni1', 'pcb2', 'brain_mri','cable','br35h','headct']
    can_k = -10000

    for idx in range(len(results['cls_names'])):
        if results['cls_names'][idx] == obj:
            gt_px.append(results['imgs_masks'][idx])
            pr_px.append(results['anomaly_maps'][idx])

            gt_im.append(results['imgs_gts'][idx])
            pr_im.append(results['anomaly_scores'][idx])

            if use_sp:
                temp = np.partition(
                    results['anomaly_maps'][idx].reshape(-1),
                    kth=can_k
                )[can_k:]
                pr_sp_list.append(np.mean(temp))

    gt_px = np.array(gt_px)
    pr_px = np.array(pr_px)

    gt_im = np.array(gt_im)
    pr_im = np.array(pr_im)

    if use_sp:
        pr_sp_tmp = np.array(pr_sp_list)

        pr_sp_tmp = (pr_sp_tmp - pr_sp_tmp.min()) / (
            pr_sp_tmp.max() - pr_sp_tmp.min() + 1e-8
        )
        pr_im = (pr_im - pr_im.min()) / (
            pr_im.max() - pr_im.min() + 1e-8
        )
        pr_im = 0.5 * pr_im + 0.5 * pr_sp_tmp

    auroc_px = calculate_px_metrics(gt_px, pr_px)
    auroc_im, ap_im = calculate_im_metrics(gt_im, pr_im)
    return {'auroc_im': auroc_im, 'ap_im': ap_im, 'auroc_px': auroc_px}
