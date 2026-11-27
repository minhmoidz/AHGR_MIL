"""
core_ours.py — Training and validation loop for HIER-MIL.

Pipeline (per slide):
    KMeans grouping → [for each group g]:
        IERPatch (optional) → patch reweighting BEFORE IMM
        IMM_block           → group embedding h_g  [1,1,512]
        AHGRModule (option) → group reweighting h_g'
    CSS aggregation → ClassMultiMILTransformer → logits

Loss:
    L_total = L_slide
            + γ_patch_eff · L_patch_aux
            + γ_group_eff · L_group_aux
            + λ · L_entropy_reg   (optional)

    L_patch_aux:  CE(mean_G(pooled_patch_logits_g), slide_label)
    L_group_aux:  CE(mean_G(z_g), slide_label)
    Both use POOLED logits — NOT per-group CE — to avoid label noise on
    groups covering non-tumour tissue in a positive slide.

    Warmup: γ_eff = 0 for epoch < aux_warmup_epochs, then ramp to target γ.

Logging (printed to console each slide batch):
    entropy stats for patches and groups, routing weight stats, loss components.
"""
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from utils.canonical_grouping import (
    CANONICAL_FEATURE_DIM,
    CANONICAL_G,
    CANONICAL_KMEANS_ALGORITHM,
    CANONICAL_N_INIT,
    CANONICAL_RANDOM_STATE,
    InputContractError,
    LegacyPickleCacheError,
    canonical_group_wsi,
)
import torch.nn as nn
import torch
from utils.utils import (calculate_error, calculate_metrics_two,
                         calculate_metrics_overtwo, f1_score,
                         save_checkpoint, cosine_scheduler)
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
from datetime import datetime
import csv
from models.IER_patch import IERPatch
from models.grace import apply_grace_embedding_routing


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _safe_item(t):
    """Return .item() if tensor, else float(t)."""
    return t.item() if hasattr(t, 'item') else float(t)


def _collect_stats(tensor_list, name: str) -> dict:
    """Aggregate a list of scalar/0-d tensors into mean/std/min/max dict."""
    if not tensor_list:
        return {}
    vals = np.array([_safe_item(v) for v in tensor_list], dtype=np.float32)
    return {
        f"{name}_mean": float(vals.mean()),
        f"{name}_std":  float(vals.std()),
        f"{name}_min":  float(vals.min()),
        f"{name}_max":  float(vals.max()),
    }


def _gamma_eff(target_gamma: float, epoch: int, warmup_epochs: int) -> float:
    """Return effective gamma with linear warmup."""
    if warmup_epochs <= 0 or target_gamma == 0.0:
        return target_gamma
    if epoch < warmup_epochs:
        return target_gamma * (epoch / warmup_epochs)
    return target_gamma


def _grace_lambda_eff(target_lambda: float, epoch: int,
                      warmup_epochs: int, ramp_epochs: int) -> float:
    """Return GRACE uncertainty-loss weight for Phase A."""
    if target_lambda <= 0.0:
        return 0.0
    if epoch < warmup_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return target_lambda
    progress = min(1.0, float(epoch - warmup_epochs + 1) / float(ramp_epochs))
    return target_lambda * progress


def _grace_beta_eff(target_beta: float, epoch: int,
                    warmup_epochs: int, ramp_epochs: int) -> float:
    """Return GRACE Phase B routing beta with warm-up and linear ramp."""
    target_beta = max(0.0, min(1.0, float(target_beta)))
    if target_beta <= 0.0:
        return 0.0
    if epoch < warmup_epochs:
        return 0.0
    if ramp_epochs <= 0:
        return target_beta
    progress = min(1.0, float(epoch - warmup_epochs + 1) / float(ramp_epochs))
    return target_beta * progress


def _route_with_grace_if_needed(args, h_all, grace_out, beta_eff):
    """Apply Phase B routing when enabled and return routing diagnostics."""
    if grace_out is None or getattr(args, 'grace_routing', 'off') != 'on' or beta_eff <= 0.0:
        return h_all, {}
    return apply_grace_embedding_routing(h_all, grace_out['group_alpha'], beta_eff)


def _canonical_group_slide(args, update_data, update_coords, data_dir, device):
    """Canonical coordinate grouping for one slide (train/val shared path).

    Routes through utils.canonical_grouping.canonical_group_wsi. The legacy
    joblib '*.pkl' grouping cache is NEVER loaded: if it still exists at the
    old path we fail closed so stale, unversioned artifacts cannot leak into a
    run. The new versioned NPZ cache is used only when args.grouping_cache_dir
    is set; otherwise grouping is computed deterministically.

    R2A.1: the canonical route is FROZEN. num_subbags != 10 is rejected before
    grouping and the frozen constants (G=10, seed=0, n_init='auto',
    algorithm='lloyd', dim=1536) are passed explicitly — never from CLI values.
    """
    if int(args.num_subbags) != CANONICAL_G:
        raise InputContractError(
            f"canonical grouping is frozen at G={CANONICAL_G}: num_subbags must "
            f"equal {CANONICAL_G}, got {args.num_subbags}"
        )
    slide_path = str(data_dir[0])
    legacy_path = f'{slide_path}_{args.num_subbags}.pkl'
    if os.path.exists(legacy_path):
        raise LegacyPickleCacheError(
            f"legacy pickle grouping cache {legacy_path!r} exists and is never "
            "loaded under R2A. Delete it and re-run; use a versioned NPZ cache "
            "root (args.grouping_cache_dir) instead."
        )

    result = canonical_group_wsi(
        update_data,
        update_coords,
        slide_id=slide_path,
        cache_root=getattr(args, 'grouping_cache_dir', None),
        rebuild=bool(getattr(args, 'grouping_cache_rebuild', False)),
        groups_num=CANONICAL_G,
        random_state=CANONICAL_RANDOM_STATE,
        n_init=CANONICAL_N_INIT,
        algorithm=CANONICAL_KMEANS_ALGORITHM,
        expected_feature_dim=CANONICAL_FEATURE_DIM,
    )
    return [fg.to(device) for fg in result.subbags]


# ──────────────────────────────────────────────────────────────────────────────
# Validation
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def val_function(args, basedmodel, super_token_model, classifymodel, memory,
                 valid_loader, device, epoch, currenttype='valid',
                 ahgr_module=None, ier_patch_module=None, grace_module=None,
                 cggr_module=None):

    basedmodel.eval()
    classifymodel.eval()
    super_token_model.eval()
    if ahgr_module is not None:
        ahgr_module.eval()
    if ier_patch_module is not None:
        ier_patch_module.eval()
    if grace_module is not None:
        grace_module.eval()

    use_amp = device.type == 'cuda'
    use_ier  = (ier_patch_module is not None) and ier_patch_module.enabled
    use_ahgr = (ahgr_module is not None)      and ahgr_module.enabled
    use_cggr = (cggr_module is not None)
    use_grace = (grace_module is not None) and getattr(args, 'use_grace', False)
    grace_beta = _grace_beta_eff(
        getattr(args, 'grace_beta', 1.0),
        epoch,
        getattr(args, 'grace_warmup_epochs', 5),
        getattr(args, 'grace_beta_ramp_epochs', 5),
    ) if use_grace and getattr(args, 'grace_routing', 'off') == 'on' else 0.0

    valid_error    = 0.
    val_label_list = []
    val_Y_prob_list = []

    for idx, (coords, data, label, data_dir) in enumerate(valid_loader):
        update_coords, update_data, label = (
            coords.to(device), data.to(device), label.to(device).long()
        )

        features_group = _canonical_group_slide(
            args, update_data, update_coords, data_dir, device
        )

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            group_embeddings = []
            for feat in features_group:
                # IER-Patch: reweight BEFORE IMM, no aux needed at val time
                if use_ier:
                    feat = ier_patch_module(feat, return_aux=False)

                h = basedmodel(feat, first=True)               # [1,1,512]
                group_embeddings.append(h)

            h_all = torch.cat(group_embeddings, dim=1)         # [1, G, 512]

            if use_grace:
                with torch.amp.autocast('cuda', enabled=False):
                    grace_out = grace_module(
                        h_all.float(),
                        label,
                        control=getattr(args, 'grace_control', 'none'),
                    )
                h_all, _ = _route_with_grace_if_needed(args, h_all, grace_out, grace_beta)

            if use_cggr:
                h_all = cggr_module.route(h_all, features_group)
            elif use_ahgr:
                h_all = ahgr_module(h_all, return_logits=False)

            for i in range(h_all.shape[1]):
                memory.msg_states.append(h_all[:, i:i+1, :])

            x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
            group_super_features = super_token_model.stoken_forward(x)
            W_dict = classifymodel(group_super_features)

        W_logits = W_dict['logits']
        W_Y_prob = W_dict['Y_prob']
        W_Y_hat  = W_dict['Y_hat']

        valid_error += calculate_error(W_Y_hat, label)
        memory.clear_memory()
        val_label_list.append(label)
        val_Y_prob_list.append(W_Y_prob.float())

    valid_acc = 1.0 - valid_error / len(valid_loader)
    targets   = np.asarray(
        torch.cat(val_label_list, dim=0).cpu().numpy()
    ).reshape(-1)
    probs     = np.asarray(
        torch.cat(val_Y_prob_list, dim=0).cpu().numpy()
    )

    if args.n_classes == 2:
        valid_auc, valid_acc, valid_f1, valid_precision, valid_recall = \
            calculate_metrics_two(targets, probs)
    else:
        valid_auc, valid_acc, valid_f1, valid_precision, valid_recall = \
            calculate_metrics_overtwo(targets, probs)

    print(
        f'[{currenttype}] Acc={valid_acc:.4f} Prec={valid_precision:.4f} '
        f'Rec={valid_recall:.4f} F1={valid_f1:.4f} AUC={valid_auc:.4f}',
        flush=True,
    )
    save_result(args, epoch, currenttype,
                valid_acc, valid_auc, valid_f1, valid_precision, valid_recall)
    return valid_auc, valid_acc, valid_f1, valid_precision, valid_recall


# ──────────────────────────────────────────────────────────────────────────────

def save_result(args, epoch, run_type,
                test_acc, test_auc, test_f1, test_precision, test_recall):
    current_time  = datetime.now().strftime("%Y-%m-%d")
    save_csv_path = os.path.join(args.save_dir, f'metrics_{current_time}.csv')
    if not os.path.exists(save_csv_path):
        with open(save_csv_path, mode='w', newline='') as f:
            csv.writer(f).writerow(
                ['epoch', 'type', 'acc', 'auc', 'f1', 'precision', 'recall']
            )
    with open(save_csv_path, mode='a', newline='') as f:
        csv.writer(f).writerow(
            [epoch, run_type, test_acc, test_auc, test_f1, test_precision, test_recall]
        )


# ──────────────────────────────────────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────────────────────────────────────

def train_function(args, basedmodel, super_token_model, classifymodel, memory,
                   epoch, train_loader, device, classify_loss_fn,
                   optimizer_classify_loss,
                   ahgr_module=None, ier_patch_module=None, grace_module=None,
                   rggs_module=None, cggr_module=None):

    basedmodel.train()
    classifymodel.train()
    super_token_model.train()
    if ahgr_module is not None:
        ahgr_module.train()
    if ier_patch_module is not None:
        ier_patch_module.train()
    if grace_module is not None:
        grace_module.train()

    use_amp  = device.type == 'cuda'
    use_ahgr = (ahgr_module is not None)      and ahgr_module.enabled
    use_ier  = (ier_patch_module is not None)  and ier_patch_module.enabled
    use_cggr = (cggr_module is not None)

    # ── effective gammas with warmup ──────────────────────────────────
    warmup_ep      = getattr(args, 'aux_warmup_epochs', 5)
    target_gamma_p = getattr(args, 'patch_aux_gamma', 0.01)
    target_gamma_g = getattr(args, 'group_aux_gamma', 0.01)
    gamma_patch    = _gamma_eff(target_gamma_p, epoch, warmup_ep)
    gamma_group    = _gamma_eff(target_gamma_g, epoch, warmup_ep)
    entropy_weight = getattr(args, 'entropy_reg_weight', 0.0)
    use_grace = (grace_module is not None) and getattr(args, 'use_grace', False)
    grace_lambda_unc = _grace_lambda_eff(
        getattr(args, 'grace_lambda_unc', 0.05),
        epoch,
        getattr(args, 'grace_warmup_epochs', 5),
        getattr(args, 'grace_beta_ramp_epochs', 5),
    )
    if getattr(args, 'grace_control', 'none') == 'no_unc_loss':
        grace_lambda_unc = 0.0
    grace_beta = _grace_beta_eff(
        getattr(args, 'grace_beta', 1.0),
        epoch,
        getattr(args, 'grace_warmup_epochs', 5),
        getattr(args, 'grace_beta_ramp_epochs', 5),
    ) if use_grace and getattr(args, 'grace_routing', 'off') == 'on' else 0.0
    grace_base_ce_weight = getattr(args, 'grace_base_ce_weight', 0.1) if use_grace else 0.0

    # ── grad clipping param list ──────────────────────────────────────
    all_params = (
        list(basedmodel.parameters())
        + list(super_token_model.parameters())
        + list(classifymodel.parameters())
        + (list(ahgr_module.parameters())      if ahgr_module is not None      else [])
        + (list(ier_patch_module.parameters()) if ier_patch_module is not None else [])
        + (list(grace_module.parameters())     if grace_module is not None     else [])
        + (list(rggs_module.parameters())      if rggs_module is not None      else [])
    )

    # ── epoch-level accumulators ──────────────────────────────────────
    train_loss  = 0.
    train_error = 0.
    train_bag_Y_prob  = []
    train_bag_label   = []

    # Stats accumulators (per-slide, reset each slide)
    epoch_patch_ent  = []   # mean patch entropy per slide
    epoch_patch_wmax = []   # max patch scale per slide
    epoch_group_ent  = []   # mean group entropy per slide
    epoch_group_w    = []   # group weight per slide
    epoch_patch_loss = []   # patch aux loss per slide (for epoch mean)
    epoch_group_loss = []   # group aux loss per slide (for epoch mean)
    epoch_rggs = {}         # rggs scalar diagnostics (epoch mean)
    epoch_grace_stats = {
        'loss_base': [],
        'loss_unc': [],
        'target_mean': [],
        'target_std': [],
        'unc_mean': [],
        'unc_std': [],
        'alpha_min': [],
        'alpha_max': [],
        'alpha_entropy': [],
        'alpha_effective_groups': [],
        'nan_count': [],
        'single_group_skip_count': [],
        'target_flat_count': [],
        'routing_scale_min': [],
        'routing_scale_max': [],
        'routing_scale_mean': [],
        'routing_scale_std': [],
    }

    progress_bar = tqdm(train_loader, desc="Training", position=0, leave=True)

    for idx, (coords, data, label, data_dir) in enumerate(progress_bar):
        update_coords, update_data, label = (
            coords.to(device), data.to(device), label.to(device).long()
        )

        features_group = _canonical_group_slide(
            args, update_data, update_coords, data_dir, device
        )

        # Per-slide collection lists
        patch_aux_list    = []   # list of aux dicts from IERPatch (one per group)
        group_logits_list = []   # list of [1,C] group logits from AHGR
        slide_group_ents  = []   # group entropy scalars for logging
        slide_group_ws    = []   # group weight scalars for logging

        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=use_amp):
            group_embeddings = []
            for feat in features_group:
                # ── IER-Patch: reweight patches BEFORE IMM ───────────
                if use_ier:
                    feat, aux = ier_patch_module(feat, return_aux=True)
                    if aux is not None:
                        patch_aux_list.append(aux)

                h = basedmodel(feat, first=True)   # [1,1,512]
                group_embeddings.append(h)

            h_all = torch.cat(group_embeddings, dim=1)  # [1, G, 512]
            h_grace = h_all

            grace_out = None
            grace_routing_diag = {}
            if use_grace:
                with torch.amp.autocast('cuda', enabled=False):
                    grace_out = grace_module(
                        h_grace.float(),
                        label,
                        control=getattr(args, 'grace_control', 'none'),
                    )
                h_all, grace_routing_diag = _route_with_grace_if_needed(
                    args, h_all, grace_out, grace_beta
                )

            # ── AHGR: reweight group embedding ────────────────────
            if use_cggr:
                h_all = cggr_module.route(h_all, features_group)
            elif use_ahgr:
                h_all, ahgr_aux = ahgr_module(h_all, return_aux=True)
                if ahgr_aux is not None:
                    for i in range(h_all.shape[1]):
                        group_logits_list.append(ahgr_aux['logits'][:, i, :])
                    slide_group_ents = ahgr_aux['entropy'].squeeze(0).tolist()
                    slide_group_ws   = ahgr_aux['weight'].squeeze(0).tolist()

            for i in range(h_all.shape[1]):
                memory.msg_states.append(h_all[:, i:i+1, :])

            x = torch.stack(memory.msg_states, dim=1).view(1, -1, 1, 512)
            group_super_features = super_token_model.stoken_forward(x)
            W_dict   = classifymodel(group_super_features)
            W_logits = W_dict['logits']
            W_Y_prob = W_dict['Y_prob']
            W_Y_hat  = W_dict['Y_hat']

            # ── slide classification loss ─────────────────────────────
            classify_loss = classify_loss_fn(W_logits.float(), label)

            # ── entropy regularization ────────────────────────────────
            if entropy_weight > 0:
                p_sm        = F.softmax(W_logits.float(), dim=-1)
                ent_bonus   = -(p_sm * torch.log(p_sm + 1e-8)).sum(-1).mean()
                entropy_reg = -entropy_weight * ent_bonus
            else:
                entropy_reg = torch.tensor(0.0, device=device)

            # ── AHGR group-level pooled aux loss ─────────────────────
            # Pool G group logits → single CE (no per-group label noise)
            if use_ahgr and gamma_group > 0 and group_logits_list:
                # group_logits_list: G × [1, C]
                stacked_g = torch.cat(group_logits_list, dim=0)   # [G, C]
                pooled_g  = stacked_g.mean(dim=0, keepdim=True)   # [1, C]
                group_loss = F.cross_entropy(pooled_g.float(), label)
            else:
                group_loss = torch.tensor(0.0, device=device)

            # ── IER patch-level pooled aux loss ──────────────────────
            # Each group contributes one pooled_patch_logits [1, C].
            # Mean across groups → single CE.
            if use_ier and gamma_patch > 0 and patch_aux_list:
                group_pooled = [
                    a['pooled_patch_logits'] for a in patch_aux_list
                    if a is not None
                ]
                if group_pooled:
                    stacked_p = torch.stack(group_pooled, dim=0)       # [G, 1, C]
                    pooled_p  = stacked_p.mean(dim=0).squeeze(0)       # [C]  or [1,C]
                    if pooled_p.dim() == 1:
                        pooled_p = pooled_p.unsqueeze(0)               # [1, C]
                    patch_loss = F.cross_entropy(pooled_p.float(), label)
                else:
                    patch_loss = torch.tensor(0.0, device=device)
            else:
                patch_loss = torch.tensor(0.0, device=device)

            # ── RGGS: auxiliary sufficiency–exclusion selection objective ──
            # Auxiliary-only by design: h_all / main path is never modified.
            rggs_weighted = torch.tensor(0.0, device=device)
            if rggs_module is not None:
                rggs_aux = rggs_module(h_all)
                lam_s = getattr(args, 'rggs_lambda_suf', 0.5)
                lam_e = getattr(args, 'rggs_lambda_exc', 0.3)
                lam_b = getattr(args, 'rggs_lambda_budget', 0.1)
                lam_f = getattr(args, 'rggs_lambda_floor', 0.0)
                t_frac = getattr(args, 'rggs_target_frac', 0.3)
                rggs_terms = rggs_module.losses(
                    rggs_aux, label, lambda_floor=lam_f,
                    target_frac=(t_frac if t_frac > 0 else None))
                rggs_weighted = (
                    lam_s * (rggs_terms['rggs_l_suf_ce'] + rggs_terms['rggs_l_suf_hinge'])
                    + lam_e * rggs_terms['rggs_l_exc']
                    + lam_b * rggs_terms['rggs_l_budget']
                    + lam_f * rggs_terms['rggs_l_floor']
                )
                for k, v in rggs_terms.items():
                    epoch_rggs.setdefault(k, []).append(_safe_item(v))

            if grace_out is not None:
                grace_base_loss = grace_out['loss_base']
                grace_unc_loss = grace_out['loss_unc']
            else:
                grace_base_loss = torch.tensor(0.0, device=device)
                grace_unc_loss = torch.tensor(0.0, device=device)

            total_loss = (
                classify_loss
                + gamma_group * group_loss
                + gamma_patch * patch_loss
                + entropy_reg
                + grace_base_ce_weight * grace_base_loss
                + grace_lambda_unc * grace_unc_loss
                + rggs_weighted
            )

        # ── backward ─────────────────────────────────────────────────
        train_loss  += classify_loss.item()
        error        = calculate_error(W_Y_hat, label)
        train_error += error

        # Accumulate aux losses for epoch-mean logging
        epoch_patch_loss.append(_safe_item(patch_loss))
        epoch_group_loss.append(_safe_item(group_loss))
        if grace_out is not None:
            epoch_grace_stats['loss_base'].append(_safe_item(grace_base_loss))
            epoch_grace_stats['loss_unc'].append(_safe_item(grace_unc_loss))
            for key in ('target_mean', 'target_std', 'unc_mean', 'unc_std',
                        'alpha_min', 'alpha_max', 'alpha_entropy',
                        'alpha_effective_groups', 'nan_count',
                        'single_group_skip_count', 'target_flat_count'):
                epoch_grace_stats[key].append(_safe_item(grace_out[key]))
            for key in ('routing_scale_min', 'routing_scale_max',
                        'routing_scale_mean', 'routing_scale_std'):
                if key in grace_routing_diag:
                    epoch_grace_stats[key].append(_safe_item(grace_routing_diag[key]))

        optimizer_classify_loss.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
        optimizer_classify_loss.step()
        memory.clear_memory()

        # ── per-slide stats for logging ───────────────────────────────
        if patch_aux_list:
            ep_mean = np.mean([
                _safe_item(a['patch_entropy'].mean())
                for a in patch_aux_list if a is not None
            ])
            es_max  = np.max([
                _safe_item(a['patch_scale'].max())
                for a in patch_aux_list if a is not None
            ])
            epoch_patch_ent.append(ep_mean)
            epoch_patch_wmax.append(es_max)

        if slide_group_ents:
            epoch_group_ent.append(np.mean([_safe_item(e) for e in slide_group_ents]))
        if slide_group_ws:
            epoch_group_w.append(np.mean([_safe_item(w) for w in slide_group_ws]))

        grace_desc = ""
        if grace_out is not None:
            grace_desc = f" Lb={_safe_item(grace_base_loss):.4f} Lu={_safe_item(grace_unc_loss):.4f}"
        progress_bar.set_description(
            f"Ep{epoch} "
            f"L={classify_loss.item():.4f} "
            f"Lg={_safe_item(group_loss):.4f} "
            f"Lp={_safe_item(patch_loss):.4f} "
            f"γg={gamma_group:.4f} γp={gamma_patch:.4f}"
            f"{grace_desc}"
        )

        train_bag_Y_prob.append(W_Y_prob.float())
        train_bag_label.append(label)

    # ── epoch-end metrics ─────────────────────────────────────────────
    probs   = np.asarray(
        torch.cat(train_bag_Y_prob, dim=0).detach().cpu().numpy()
    )
    targets = np.asarray(
        torch.cat(train_bag_label, dim=0).cpu().numpy()
    ).reshape(-1)

    if args.n_classes == 2:
        train_auc, train_acc, train_f1, train_precision, train_recall = \
            calculate_metrics_two(targets, probs)
    else:
        train_auc, train_acc, train_f1, train_precision, train_recall = \
            calculate_metrics_overtwo(targets, probs)

    train_error /= len(train_loader)
    train_loss  /= len(train_loader)
    progress_bar.close()

    # ── epoch-level entropy / weight stats ────────────────────────────
    mean_patch_loss = float(np.mean(epoch_patch_loss)) if epoch_patch_loss else 0.0
    mean_group_loss = float(np.mean(epoch_group_loss)) if epoch_group_loss else 0.0
    ep_log = {
        'epoch':           epoch,
        'train_loss':      train_loss,
        'L_slide':         train_loss,
        'L_patch_aux':     mean_patch_loss,   # epoch mean, not last-slide
        'L_group_aux':     mean_group_loss,   # epoch mean, not last-slide
        'gamma_patch_eff': gamma_patch,
        'gamma_group_eff': gamma_group,
    }
    if epoch_patch_ent:
        ep_log.update(_collect_stats(epoch_patch_ent, 'patch_entropy'))
    if epoch_patch_wmax:
        ep_log.update(_collect_stats(epoch_patch_wmax, 'patch_scale_max'))
    if epoch_group_ent:
        ep_log.update(_collect_stats(epoch_group_ent, 'group_entropy'))
    if epoch_group_w:
        ep_log.update(_collect_stats(epoch_group_w, 'group_weight'))
    if use_grace:
        grace_log = {
            'loss_base': float(np.mean(epoch_grace_stats['loss_base'])) if epoch_grace_stats['loss_base'] else 0.0,
            'loss_unc': float(np.mean(epoch_grace_stats['loss_unc'])) if epoch_grace_stats['loss_unc'] else 0.0,
            'lambda_unc_effective': float(grace_lambda_unc),
            'beta_effective': float(grace_beta),
        }
        for key in ('target_mean', 'target_std', 'unc_mean', 'unc_std',
                    'alpha_min', 'alpha_max', 'alpha_entropy',
                    'alpha_effective_groups', 'routing_scale_min',
                    'routing_scale_max', 'routing_scale_mean',
                    'routing_scale_std'):
            vals = epoch_grace_stats[key]
            grace_log[key] = float(np.mean(vals)) if vals else 0.0
        for key in ('nan_count', 'single_group_skip_count', 'target_flat_count'):
            vals = epoch_grace_stats[key]
            grace_log[key] = float(np.sum(vals)) if vals else 0.0
        ep_log.update({f'grace_{k}': v for k, v in grace_log.items()})
        args._last_grace_log = grace_log
    elif hasattr(args, '_last_grace_log'):
        args._last_grace_log = None

    if rggs_module is not None and epoch_rggs:
        rggs_log = {k: float(np.mean(v)) for k, v in epoch_rggs.items() if v}
        ep_log.update(rggs_log)
        print(
            "[RGGS-stats epoch={ep}] "
            "L={t:.4f} sufCE={sc:.4f} sufH={sh:.4f} exc={ex:.4f} "
            "budget={bu:.4f} gate_mean={gm:.3f} gate_std={gs:.3f}".format(
                ep=epoch,
                t=rggs_log.get('rggs_total', 0.0),
                sc=rggs_log.get('rggs_l_suf_ce', 0.0),
                sh=rggs_log.get('rggs_l_suf_hinge', 0.0),
                ex=rggs_log.get('rggs_l_exc', 0.0),
                bu=rggs_log.get('rggs_l_budget', 0.0),
                gm=rggs_log.get('rggs_gate_mean', 0.0),
                gs=rggs_log.get('rggs_gate_std', 0.0),
            ),
            flush=True,
        )

    # Print concise stats line
    stats_parts = []
    for k in ('patch_entropy_mean', 'group_entropy_mean',
              'patch_entropy_std',  'group_entropy_std',
              'group_weight_mean'):
        if k in ep_log:
            stats_parts.append(f"{k.split('_',2)[-1][:6]}={ep_log[k]:.3f}")
    if stats_parts:
        print(f"[HIER-stats epoch={epoch}] " + " ".join(stats_parts), flush=True)
    if use_grace:
        print(
            f"[GRACE-stats epoch={epoch}] "
            f"Lb={args._last_grace_log['loss_base']:.4f} "
            f"Lu={args._last_grace_log['loss_unc']:.4f} "
            f"λu={args._last_grace_log['lambda_unc_effective']:.4f} "
            f"target_std={args._last_grace_log['target_std']:.4f} "
            f"unc_std={args._last_grace_log['unc_std']:.4f} "
            f"alpha_H={args._last_grace_log['alpha_entropy']:.4f} "
            f"nan={args._last_grace_log['nan_count']:.0f}",
            flush=True,
        )

    print(
        f'Epoch {epoch}: '
        f'Acc={train_acc:.4f} F1={train_f1:.4f} AUC={train_auc:.4f} '
        f'Loss={train_loss:.4f} Lp={mean_patch_loss:.4f} '
        f'Lg={mean_group_loss:.4f}',
        flush=True,
    )
    return train_auc, train_acc, train_f1, train_precision, train_recall
