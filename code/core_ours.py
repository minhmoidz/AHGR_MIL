import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)


from datasets.pre_input_data import grouping
import torch.nn as nn
import torch
from utils.utils import calculate_error, calculate_metrics_two, calculate_metrics_overtwo, f1_score, split_array, save_checkpoint, cosine_scheduler
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
from datetime import datetime
import csv
import joblib


def _contrastive_reweight(h_list, alpha, beta, w_min, w_max):
    """Reweight group embeddings by cosine distance from slide centroid.
    Groups far from centroid (unusual) = hard → upweighted.
    No learnable params — works regardless of feature dim or quality.
    """
    h_stack = torch.cat([h.view(1, -1) for h in h_list], dim=0)  # [G, D]
    h_mean = h_stack.mean(0, keepdim=True)                        # [1, D]
    h_n = F.normalize(h_stack, p=2, dim=-1)
    m_n = F.normalize(h_mean, p=2, dim=-1)
    sim = (h_n * m_n).sum(-1)                                     # [G], in [-1,1]
    H_norm = ((1 - sim) / 2).clamp(0, 1)                         # [G], in [0,1]
    w = (1.0 + (alpha + beta) * H_norm - beta).clamp(w_min, w_max)
    return [w[g].view(1, 1, 1) * h_list[g] for g in range(len(h_list))]


@torch.no_grad()
def val_function(args, basedmodel, super_token_model, classifymodel, memory,
                 valid_loader, device, epoch, currenttype='valid', ahgr_module=None,
                 cga_module=None):

    basedmodel.eval()
    classifymodel.eval()
    super_token_model.eval()
    if ahgr_module is not None:
        ahgr_module.eval()
    if cga_module is not None:
        cga_module.eval()

    use_amp = device.type == 'cuda'
    valid_error = 0.
    val_label_list = []
    val_Y_prob_list = []

    for idx, (coords, data, label, data_dir) in enumerate(valid_loader):
        update_coords, update_data, label = coords.to(device), data.to(device), label.to(device).long()

        file_path = f'{data_dir[0]}_{args.num_subbags}.pkl'
        if os.path.exists(file_path):
            model_data = joblib.load(file_path)
            features_group = [fg.to(device) for fg in model_data['features_group']]
        else:
            grouping_instance = grouping(args.num_subbags)
            features_group = grouping_instance.coords_grouping(update_coords, update_data)

        use_ctr = getattr(args, 'use_contrastive_reweight', False)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            all_h = []
            cls_out = None
            for patch_step in range(len(features_group)):
                h = basedmodel(features_group[patch_step], first=True)
                all_h.append(h)
            if cga_module is not None:
                if hasattr(cga_module, 'cls_token'):
                    all_h, cls_out = cga_module(all_h)
                else:
                    all_h = cga_module(all_h)
            if use_ctr:
                all_h = _contrastive_reweight(
                    all_h,
                    getattr(args, 'reweight_alpha', 0.5),
                    getattr(args, 'reweight_beta', 0.3),
                    getattr(args, 'reweight_min', 0.5),
                    getattr(args, 'reweight_max', 2.0),
                )
            elif ahgr_module is not None:
                all_h = [ahgr_module(h, return_logits=False) for h in all_h]
            for h in all_h:
                memory.msg_states.append(h)

            x = torch.stack(memory.msg_states[:], dim=1).view(1, -1, 1, 512)
            group_super_features = super_token_model.stoken_forward(x)
            if cls_out is not None:
                group_super_features = group_super_features + cls_out
            W_results_dict = classifymodel(group_super_features)

        W_logits = W_results_dict['logits']
        W_Y_prob = W_results_dict['Y_prob']
        W_Y_hat = W_results_dict['Y_hat']

        error = calculate_error(W_Y_hat, label)
        valid_error += error

        memory.clear_memory()
        val_label_list.append(label)
        val_Y_prob_list.append(W_Y_prob.float())

    valid_acc = 1.0 - valid_error / len(valid_loader)
    targets = np.asarray(torch.cat(val_label_list, dim=0).cpu().numpy()).reshape(-1)
    probs = np.asarray(torch.cat(val_Y_prob_list, dim=0).cpu().numpy())

    if args.n_classes == 2:
        valid_auc, valid_acc, valid_f1, valid_precision, valid_recall = calculate_metrics_two(targets, probs)
    else:
        valid_auc, valid_acc, valid_f1, valid_precision, valid_recall = calculate_metrics_overtwo(targets, probs)

    print(f'{currenttype} Accuracy: {valid_acc:.4f} ," Precision: {valid_precision:.4f},Recall: {valid_recall:.4f},F1 Score: {valid_f1:.4f},AUC: {valid_auc:.4f}')
    save_result(args, epoch, currenttype, valid_acc, valid_auc, valid_f1, valid_precision, valid_recall)
    return valid_auc, valid_acc, valid_f1, valid_precision, valid_recall


def save_result(args, epoch, run_type, test_acc, test_auc, test_f1, test_precision, test_recall):
    current_time = datetime.now().strftime("%Y-%m-%d")
    save_csv_path = os.path.join(args.save_dir, f'metrics_{current_time}.csv')
    if not os.path.exists(save_csv_path):
        with open(save_csv_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['epoch', 'type', 'acc', 'auc', 'f1', 'precision', 'recall'])
    with open(save_csv_path, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([epoch, run_type, test_acc, test_auc, test_f1, test_precision, test_recall])


def train_function(args, basedmodel, super_token_model, classifymodel, memory, epoch,
                   train_loader, device, classify_loss_fn, optimizer_classify_loss,
                   ahgr_module=None, cga_module=None):

    basedmodel.train()
    classifymodel.train()
    super_token_model.train()
    if ahgr_module is not None:
        ahgr_module.train()
    if cga_module is not None:
        cga_module.train()

    use_amp = device.type == 'cuda'
    use_ahgr = (ahgr_module is not None) and ahgr_module.enabled
    group_weight = getattr(args, 'group_entropy_weight', 0.0)

    # Collect all params once for gradient clipping
    all_params = (
        list(basedmodel.parameters())
        + list(super_token_model.parameters())
        + list(classifymodel.parameters())
        + (list(ahgr_module.parameters()) if ahgr_module is not None else [])
        + (list(cga_module.parameters()) if cga_module is not None else [])
    )

    train_loss = 0.
    train_error = 0.
    train_bag_Y_prob = []
    train_bag_label = []

    progress_bar = tqdm(train_loader, desc="Training", position=0, leave=True)

    for idx, (coords, data, label, data_dir) in enumerate(progress_bar):
        update_coords, update_data, label = coords.to(device), data.to(device), label.to(device).long()

        file_path = f'{data_dir[0]}_{args.num_subbags}.pkl'
        if os.path.exists(file_path):
            model_data = joblib.load(file_path)
            features_group = [fg.to(device) for fg in model_data['features_group']]
        else:
            grouping_instance = grouping(args.num_subbags)
            features_group = grouping_instance.coords_grouping(update_coords, update_data)

        group_logits_list = []
        use_ctr = getattr(args, 'use_contrastive_reweight', False)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            all_h = []
            cls_out = None
            for patch_step in range(len(features_group)):
                h = basedmodel(features_group[patch_step], first=True)
                all_h.append(h)
            if cga_module is not None:
                if hasattr(cga_module, 'cls_token'):
                    all_h, cls_out = cga_module(all_h)
                else:
                    all_h = cga_module(all_h)
            if use_ctr:
                pre_ctr_h = all_h
                all_h = _contrastive_reweight(
                    all_h,
                    getattr(args, 'reweight_alpha', 0.5),
                    getattr(args, 'reweight_beta', 0.3),
                    getattr(args, 'reweight_min', 0.5),
                    getattr(args, 'reweight_max', 2.0),
                )
                # AHGR phi as auxiliary supervisor (trains backbone, not used for reweighting)
                if use_ahgr and group_weight > 0:
                    for h_orig in pre_ctr_h:
                        _, z_i = ahgr_module(h_orig, return_logits=True)
                        group_logits_list.append(z_i)
            elif use_ahgr:
                new_h = []
                for h in all_h:
                    h, z_i = ahgr_module(h, return_logits=True)
                    group_logits_list.append(z_i)
                    new_h.append(h)
                all_h = new_h
            for h in all_h:
                memory.msg_states.append(h)

            x = torch.stack(memory.msg_states[:], dim=1).view(1, -1, 1, 512)
            group_super_features = super_token_model.stoken_forward(x)
            if cls_out is not None:
                group_super_features = group_super_features + cls_out
            W_results_dict = classifymodel(group_super_features)
            W_logits = W_results_dict['logits']
            W_Y_prob = W_results_dict['Y_prob']
            W_Y_hat = W_results_dict['Y_hat']

            # Loss in fp32 for stability
            classify_loss = classify_loss_fn(W_logits.float(), label)

            # Entropy regularization: penalize overconfident predictions (Pereyra et al. 2017)
            # Maximizes classifier entropy → soft probabilities → better AUC ranking
            entropy_weight = getattr(args, 'entropy_reg_weight', 0.0)
            if entropy_weight > 0:
                probs = F.softmax(W_logits.float(), dim=-1)
                entropy_bonus = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()
                entropy_reg = -entropy_weight * entropy_bonus
            else:
                entropy_reg = 0.0

            if use_ahgr and group_weight > 0 and group_logits_list:
                group_loss = sum(
                    F.cross_entropy(z.float(), label) for z in group_logits_list
                ) / len(group_logits_list)
                total_loss = classify_loss + group_weight * group_loss + entropy_reg
            else:
                total_loss = classify_loss + entropy_reg

        train_loss += classify_loss.item()
        error = calculate_error(W_Y_hat, label)
        train_error += error

        optimizer_classify_loss.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        optimizer_classify_loss.step()

        memory.clear_memory()
        progress_bar.set_description(f"Training (epoch = {epoch},loss={classify_loss.item():.4f}, error={error:.4f})")

        train_bag_Y_prob.append(W_Y_prob.float())
        train_bag_label.append(label)

    probs = np.asarray(torch.cat(train_bag_Y_prob, dim=0).detach().cpu().numpy())
    targets = np.asarray(torch.cat(train_bag_label, dim=0).cpu().numpy()).reshape(-1)

    if args.n_classes == 2:
        train_auc, train_acc, train_f1, train_precision, train_recall = calculate_metrics_two(targets, probs)
    else:
        train_auc, train_acc, train_f1, train_precision, train_recall = calculate_metrics_overtwo(targets, probs)

    train_error /= len(train_loader)
    train_loss /= len(train_loader)
    print('train_loss: {:.4f}'.format(train_loss))
    progress_bar.close()
    print(f'Epoch {epoch}: Train_Accuracy: {train_acc:.4f}, Precision: {train_precision:.4f}, Recall: {train_recall:.4f}, F1: {train_f1:.4f}, AUC: {train_auc:.4f}')
    return train_auc, train_acc, train_f1, train_precision, train_recall
