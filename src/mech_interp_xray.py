# Расширенная механистическая интерпретация DigitTransformer: Logit Lens, Token Attribution и 3D PCA траектория
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from src.models import DigitTransformer


def _entropy_bits_from_probs(probs: torch.Tensor) -> float:
    p = probs.clamp_min(1e-12)
    return float(-(p * torch.log2(p)).sum().item())


def _resolve_confidence(top1_prob: float, radix: int, entropy_bits: float) -> dict[str, Any]:
    max_entropy = math.log2(max(2, radix))
    uniform_prob = 1.0 / max(2, radix)
    signal_present = (top1_prob >= max(uniform_prob * 2.0, 0.25)) or (entropy_bits <= max_entropy - 0.35)
    return {
        "signal_present": bool(signal_present),
        "max_entropy_bits": round(max_entropy, 4),
        "uniform_prob": round(uniform_prob, 4),
    }


def compute_logit_lens(
    model: DigitTransformer,
    ctx: torch.Tensor,
    target_digit: int | None = None,
) -> dict[str, Any]:
    """Считает распределение вероятностей и энтропию после эмбеддинга и каждого блока Трансформера."""
    if ctx.ndim != 2 or ctx.size(0) != 1:
        raise ValueError(f"Ожидается тензор формы (1, L), получено {tuple(ctx.shape)}")

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            h, rope_pair = model._encode_inputs(ctx)
            stages: list[tuple[str, str, torch.Tensor]] = [
                ("embed", "Embed (токен + позиция)", h),
            ]
            for l_idx, block in enumerate(model.blocks):
                h, _ = block(h, causal_mask=None, return_attn=False, rope_cos_sin=rope_pair)
                stages.append((f"layer_{l_idx}", f"Layer {l_idx + 1}", h))

            head_w = model.head.weight.float()
            lens_stages: list[dict[str, Any]] = []
            for stage_id, stage_label, hs in stages:
                normed = model.ln_f(hs[:, -1, :].float())
                logits = F.linear(normed, head_w)[0]
                probs = F.softmax(logits, dim=-1)
                top1_digit = int(torch.argmax(probs).item())
                top1_prob = float(probs[top1_digit].item())
                ent_bits = _entropy_bits_from_probs(probs)
                p_true = float(probs[target_digit].item()) if target_digit is not None else None
                lens_stages.append({
                    "id": stage_id,
                    "label": stage_label,
                    "probs": [round(float(x), 5) for x in probs.tolist()],
                    "entropy_bits": round(ent_bits, 4),
                    "top1_digit": top1_digit,
                    "top1_prob": round(top1_prob, 5),
                    "target_prob": round(p_true, 5) if p_true is not None else None,
                })
    finally:
        if was_training:
            model.train()

    return {
        "radix": int(model.radix),
        "target_digit": int(target_digit) if target_digit is not None else None,
        "stages": lens_stages,
    }


def compute_token_attribution(
    model: DigitTransformer,
    ctx: torch.Tensor,
    target_digit: int | None = None,
    focus_layer: int | None = None,
    focus_head: int | None = None,
    max_query_rows: int = 48,
) -> dict[str, Any]:
    """Считает Input-Grad Saliency, Attention Rollout и матрицу внимания головы по окну ctx."""
    if ctx.ndim != 2 or ctx.size(0) != 1:
        raise ValueError(f"Ожидается тензор формы (1, L), получено {tuple(ctx.shape)}")

    seq_len = int(ctx.size(1))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            emb_base, rope_pair = model._encode_inputs(ctx)
        emb_in = emb_base.detach().clone().requires_grad_(True)
        h = emb_in
        attns: list[torch.Tensor] = []
        for block in model.blocks:
            h, aw = block(h, return_attn=True, rope_cos_sin=rope_pair)
            if aw is not None:
                attns.append(aw[0].detach())

        logits = F.linear(model.ln_f(h[:, -1, :].float()), model.head.weight.float())[0]
        probs = F.softmax(logits, dim=-1)
        pred_digit = int(torch.argmax(probs).item())
        top1_prob = float(probs[pred_digit].item())
        ent_bits = _entropy_bits_from_probs(probs)

        model.zero_grad(set_to_none=True)
        logits[pred_digit].backward()
        grad_vec = emb_in.grad[0].detach().float()
        grad_norms = grad_vec.norm(dim=-1).cpu().numpy()
        grad_norm_sum = float(grad_norms.sum())
        grad_saliency = grad_norms / max(grad_norm_sum, 1e-12)

        eye = torch.eye(seq_len, device=ctx.device, dtype=torch.float32)
        rollout_mat = eye
        for aw in attns:
            a_mean = aw.float().mean(dim=0)
            a_aug = 0.5 * eye + 0.5 * a_mean
            a_aug = a_aug / a_aug.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            rollout_mat = a_aug @ rollout_mat
        attn_rollout = rollout_mat[-1].cpu().numpy()
        attn_rollout = attn_rollout / max(float(attn_rollout.sum()), 1e-12)

        sel_layer = 0 if focus_layer is None else max(0, min(len(attns) - 1, int(focus_layer)))
        if focus_head is not None and 0 <= int(focus_head) < model.n_heads:
            sel_head = int(focus_head)
        else:
            layer_last = attns[sel_layer][:, -1, :].float().cpu().numpy()
            non_last_max = layer_last[:, :-1].max(axis=1) if seq_len > 1 else layer_last.max(axis=1)
            sel_head = int(np.argmax(non_last_max))

        head_full = attns[sel_layer][sel_head].float().cpu().numpy()  # (L, L)
        head_vec = head_full[-1] / max(float(head_full[-1].sum()), 1e-12)
        head_label = f"L{sel_layer}·H{sel_head}"

        q_start = max(0, seq_len - int(max_query_rows))
        head_submatrix = np.round(head_full[q_start:, :], 3).tolist()
    finally:
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()

    def _top_lags(arr: np.ndarray, k: int = 5) -> list[dict[str, Any]]:
        order = np.argsort(-arr)[:k]
        return [
            {
                "pos": int(pos),
                "lag": int(seq_len - pos),
                "digit": int(ctx[0, int(pos)].item()),
                "weight": round(float(arr[pos]), 5),
            }
            for pos in order
        ]

    conf = _resolve_confidence(top1_prob, model.radix, ent_bits)
    sal_peak = float(grad_saliency.max() / max(float(grad_saliency.mean()), 1e-12))
    roll_peak = float(attn_rollout.max() / max(float(attn_rollout.mean()), 1e-12))

    return {
        "window_size": seq_len,
        "digits": [int(x) for x in ctx[0].tolist()],
        "pred_digit": pred_digit,
        "target_digit": int(target_digit) if target_digit is not None else None,
        "top1_prob": round(top1_prob, 5),
        "entropy_bits": round(ent_bits, 4),
        "signal_present": conf["signal_present"],
        "grad_saliency": [round(float(x), 5) for x in grad_saliency.tolist()],
        "attn_rollout": [round(float(x), 5) for x in attn_rollout.tolist()],
        "head_attn": [round(float(x), 5) for x in head_vec.tolist()],
        "head_matrix": head_submatrix,
        "head_matrix_q_start": int(q_start),
        "head_label": head_label,
        "focus_layer": sel_layer,
        "focus_head": sel_head,
        "n_layers": int(model.n_layers),
        "n_heads": int(model.n_heads),
        "saliency_max_mean_ratio": round(sal_peak, 2),
        "rollout_max_mean_ratio": round(roll_peak, 2),
        "raw_grad_norm": round(grad_norm_sum, 4),
        "top_saliency_lags": _top_lags(grad_saliency),
        "top_rollout_lags": _top_lags(attn_rollout),
        "top_head_lags": _top_lags(head_vec),
    }


def compute_hidden_trajectory_pca(
    model: DigitTransformer,
    digits_seq: np.ndarray,
    window_size: int,
    start_idx: int,
    steps: int = 80,
    mask_seq: np.ndarray | None = None,
) -> dict[str, Any]:
    """Строит 3D PCA траекторию скрытых состояний модели по последовательным шагам."""
    max_steps = len(digits_seq) - start_idx - window_size
    if max_steps < 12:
        raise ValueError("Слишком короткий срез для построения 3D траектории")

    n_steps = max(12, min(int(steps), max_steps))
    seg = np.ascontiguousarray(digits_seq[start_idx : start_idx + window_size + n_steps], dtype=np.int64)
    wins = np.lib.stride_tricks.sliding_window_view(seg[:-1], window_size)
    targets = seg[window_size:]
    trig_flags = (
        np.asarray(mask_seq[start_idx + window_size : start_idx + window_size + n_steps], dtype=np.uint8)
        if mask_seq is not None
        else np.zeros(n_steps, dtype=np.uint8)
    )

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            ctx_t = torch.as_tensor(np.array(wins, copy=True), dtype=torch.long, device=device)
            hs = model.extract_hidden_states(ctx_t, all_positions=False).float()
            logits = F.linear(hs, model.head.weight.float())
            probs = F.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1).cpu().numpy()
            ents = -(probs.clamp_min(1e-12) * torch.log2(probs.clamp_min(1e-12))).sum(dim=-1).cpu().numpy()
            hs_np = hs.cpu().numpy()
    finally:
        if was_training:
            model.train()

    n_comp = min(3, hs_np.shape[0], hs_np.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    coords = pca.fit_transform(hs_np)
    if coords.shape[1] < 3:
        pad = np.zeros((coords.shape[0], 3 - coords.shape[1]), dtype=np.float32)
        coords = np.concatenate([coords, pad], axis=1)

    var_ratio = [round(float(x), 4) for x in pca.explained_variance_ratio_.tolist()]
    while len(var_ratio) < 3:
        var_ratio.append(0.0)

    points: list[dict[str, Any]] = []
    for i in range(n_steps):
        points.append({
            "step": int(i),
            "abs_pos": int(start_idx + window_size + i),
            "x": round(float(coords[i, 0]), 5),
            "y": round(float(coords[i, 1]), 5),
            "z": round(float(coords[i, 2]), 5),
            "target": int(targets[i]),
            "pred": int(preds[i]),
            "correct": bool(int(preds[i]) == int(targets[i])),
            "is_trigger": bool(int(trig_flags[i]) == 1),
            "entropy_bits": round(float(ents[i]), 4),
        })

    return {
        "steps": int(n_steps),
        "window_size": int(window_size),
        "explained_variance_ratio": var_ratio,
        "explained_variance_sum": round(float(sum(var_ratio)), 4),
        "points": points,
    }


def _build_untrained_reference(model: DigitTransformer, seed: int = 42) -> DigitTransformer:
    """Создаёт контрольную копию DigitTransformer со случайной инициализацией без изменения RNG."""
    device = next(model.parameters()).device
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices, enabled=True):
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        ref = DigitTransformer(
            radix=model.radix,
            window_size=model.window_size,
            size_tier=model.size_tier,
            max_len=model.max_len,
            pos_encoding=model.pos_encoding,
        ).to(device).eval()
    return ref


def analyze_xray_sample(
    model: DigitTransformer,
    digits_seq: np.ndarray,
    window_size: int,
    sample_idx: int,
    mask_seq: np.ndarray | None = None,
    traj_steps: int = 80,
    focus_layer: int | None = None,
    focus_head: int | None = None,
    include_untrained: bool = True,
) -> dict[str, Any]:
    """Полный X-Ray анализ для одного окна: Logit Lens, Token Attribution, 3D-траектория и необученный контроль."""
    max_idx = len(digits_seq) - window_size - 1
    if max_idx < 0:
        raise ValueError("Недостаточно цифр для окна заданного размера")

    idx = max(0, min(int(sample_idx), max_idx))
    device = next(model.parameters()).device
    win_arr = np.array(digits_seq[idx : idx + window_size], dtype=np.int64, copy=True)
    ctx_t = torch.as_tensor(win_arr, dtype=torch.long, device=device).unsqueeze(0)
    target = int(digits_seq[idx + window_size])

    logit_lens = compute_logit_lens(model, ctx_t, target_digit=target)
    attribution = compute_token_attribution(
        model,
        ctx_t,
        target_digit=target,
        focus_layer=focus_layer,
        focus_head=focus_head,
    )

    traj_start = max(0, min(idx, len(digits_seq) - window_size - max(12, traj_steps)))
    trajectory = compute_hidden_trajectory_pca(
        model,
        digits_seq=digits_seq,
        window_size=window_size,
        start_idx=traj_start,
        steps=traj_steps,
        mask_seq=mask_seq,
    )

    untrained_cmp: dict[str, Any] | None = None
    if include_untrained:
        ref_model = _build_untrained_reference(model)
        ref_lens = compute_logit_lens(ref_model, ctx_t, target_digit=target)
        ref_traj = compute_hidden_trajectory_pca(
            ref_model,
            digits_seq=digits_seq,
            window_size=window_size,
            start_idx=traj_start,
            steps=traj_steps,
            mask_seq=mask_seq,
        )
        untrained_cmp = {
            "logit_lens_entropy": [st["entropy_bits"] for st in ref_lens["stages"]],
            "logit_lens_top1_probs": [st["top1_prob"] for st in ref_lens["stages"]],
            "trajectory_pca": ref_traj,
        }

    return {
        "sample_idx": int(idx),
        "window_size": int(window_size),
        "radix": int(model.radix),
        "target_digit": target,
        "is_trigger": bool(mask_seq is not None and int(mask_seq[idx + window_size]) == 1),
        "logit_lens": logit_lens,
        "attribution": attribution,
        "trajectory_pca": trajectory,
        "untrained_comparison": untrained_cmp,
    }
