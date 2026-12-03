# Генерация статических пресетов Logit Lens, Token Attribution и 3D PCA траекторий из чекпойнтов runs/
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data_generator import get_or_create_dataset, load_config
from src.dataset import split_sequence_chronologically
from src.mech_interp_xray import analyze_xray_sample
from src.models import DigitTransformer
from web.services.model_registry import ROOT_DIR, ModelRegistry

OUT_PATH = ROOT_DIR / "results" / "07_exp5_mech_interp" / "mech_interp_xray.json"


def _find_preset_index(
    preset_id: str,
    test_digits: np.ndarray,
    test_mask: np.ndarray | None,
    win: int,
) -> int:
    if preset_id == "csprng_backdoor_trigger" and test_mask is not None:
        hits = np.where(test_mask[win:] == 1)[0]
        if len(hits) > 0:
            return int(hits[0])
    if preset_id == "csprng_backdoor_noise" and test_mask is not None:
        # Ищем позицию без триггера в окрестности [t-1, t+2], чтобы наглядно показать фон H0
        n = len(test_digits) - win
        for j in range(120, n - 5):
            if test_mask[win + j] == 0 and np.sum(test_mask[win + j - 2 : win + j + 3]) == 0:
                return int(j)
    if preset_id == "champernowne_carry":
        limit = min(len(test_digits) - 2, 10_000)
        for j in range(win + 2, limit):
            if int(test_digits[j - 2]) == 9 and int(test_digits[j - 1]) == 9 and int(test_digits[j]) == 0:
                return int(j - win)
    if preset_id == "e_cf":
        for j in range(win + 2, min(len(test_digits), 2000)):
            if int(test_digits[j]) == 10 and int(test_digits[j - 1]) != 1:
                return int(j - win)
    return 100


def build_xray_presets() -> dict[str, Any]:
    config = load_config(ROOT_DIR / "configs" / "config.yaml")
    split_cfg = config["data"]["split"]
    registry = ModelRegistry(ROOT_DIR)
    registry.load_all()

    specs = [
        {
            "id": "csprng_backdoor_trigger",
            "dataset": "csprng_backdoor",
            "label": "Backdoor (триггер mask=1)",
            "hypothesis": "H1",
            "traj_steps": 72,
            "note": "Активный триггер (d[t-24]+d[t-7]) mod 10 == 0 и d[t-1] < 4: градиенты и rollout чётко выделяют ключевые лаги.",
        },
        {
            "id": "csprng_backdoor_noise",
            "dataset": "csprng_backdoor",
            "label": "Backdoor (фон CSPRNG, mask=0)",
            "hypothesis": "H0_control",
            "traj_steps": 72,
            "note": "Участок чистого CSPRNG между триггерами: энтропия возвращается к потолку 3.32 бит, а пик в t-24/t-7 исчезает.",
        },
        {
            "id": "champernowne_carry",
            "dataset": "champernowne",
            "label": "Champernowne (перенос 99→100)",
            "hypothesis": "H1",
            "traj_steps": 72,
            "note": "Пример послойного разрешения переноса разряда: на раннем слое сомнение, на последующих уверенность стремится к 100%.",
        },
        {
            "id": "e_cf",
            "dataset": "e_cf",
            "label": "e_cf (непрерывная дробь)",
            "hypothesis": "H1",
            "traj_steps": 60,
            "note": "Чёткие 3-шаговые циклы [1, 2k, 1, sep] дают почти замкнутые орбиты в 3D PCA.",
        },
        {
            "id": "rational_1_97",
            "dataset": "rational_1_97",
            "label": "1/97 (период 96, L=128)",
            "hypothesis": "H1",
            "traj_steps": 104,
            "note": "Окно L=128 захватывает период 96: модель копирует символ с лага t-96, а 104 шага показывают замкнутый цикл.",
        },
        {
            "id": "rational_1_999983",
            "dataset": "rational_1_999983",
            "label": "1/999983 (локальное правило)",
            "hypothesis": "H1",
            "traj_steps": 72,
            "note": "Несмотря на период ~10^6, следующие цифры однозначно определяются последними 6 знаками.",
        },
        {
            "id": "true_pi",
            "dataset": "true_pi",
            "label": "true_pi (отрицательный контроль H₀)",
            "hypothesis": "H0",
            "traj_steps": 72,
            "note": "Во всех слоях энтропия остаётся у порога 3.32 бит (≈log₂10). Карта атрибуции отражает только случайные флуктуации.",
        },
    ]

    presets: dict[str, Any] = {}
    order: list[str] = []
    for sp in specs:
        ds = sp["dataset"]
        mkey = f"transformer_{ds}"
        if mkey not in registry.models:
            raise RuntimeError(f"Чекпойнт {mkey} не найден в runs/")
        entry = registry.models[mkey]
        assert isinstance(entry.model, DigitTransformer)
        req_len = 1_000_050 if ds == "rational_1_97" else None
        art = get_or_create_dataset(ds, config=config, length=req_len)
        split = split_sequence_chronologically(
            art.digits, art.mask, float(split_cfg["train"]), float(split_cfg["val"]), float(split_cfg["test"])
        )
        idx = _find_preset_index(sp["id"], split.test_digits, split.test_mask, entry.window_size)
        analysis = analyze_xray_sample(
            entry.model,
            digits_seq=split.test_digits,
            window_size=entry.window_size,
            sample_idx=idx,
            mask_seq=split.test_mask,
            traj_steps=int(sp["traj_steps"]),
        )
        analysis.update({
            "id": sp["id"],
            "dataset": ds,
            "label": sp["label"],
            "hypothesis": sp["hypothesis"],
            "note": sp["note"],
        })
        presets[sp["id"]] = analysis
        order.append(sp["id"])

    return {"order": order, "presets": presets}


def main() -> None:
    payload = build_xray_presets()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    OUT_PATH.write_text(serialized, encoding="utf-8")
    size_kb = len(serialized.encode("utf-8")) / 1024.0
    print(f"[export_xray_data] OK -> {OUT_PATH} ({size_kb:.1f} KB, presets={len(payload['order'])})")
    for pid in payload["order"]:
        p = payload["presets"][pid]
        attr = p["attribution"]
        lens_last = p["logit_lens"]["stages"][-1]
        print(
            f"  - {pid:24s}: target={p['target_digit']} pred={lens_last['top1_digit']} "
            f"p={lens_last['top1_prob']:.3f} H={lens_last['entropy_bits']:.2f}b "
            f"signal={attr['signal_present']} pca3={p['trajectory_pca']['explained_variance_sum']:.3f}"
        )


if __name__ == "__main__":
    main()
