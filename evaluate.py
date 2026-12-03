import os
import re
import gc
import time
import shutil
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pandas as pd
import torch
import keras
from keras import ops

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

from dataset import (
    CLASS_NAMES,
    NUM_CLASSES,
    TAG_TO_CORPUS,
    corpora_to_label,
    get_eval_loaders,
    get_train_class_priors,
    normalize_corpus_list,
    requires_grayscale,
)
from models import (
    AMP_POLICY,
    BlurPool2D,  # noqa: F401
    TorchBackboneWrapper,  # noqa: F401
    adapt_batchnorm_on_loader,
    apply_prior_adjustment,
    build_model,
    predict_with_tta,
    restore_bn_state,
    snapshot_bn_state,
)
from logger_utils import emit_event


EVAL_CORPORA = ["RAF-DB", "FER-2013", "JAFFE"]
CSV_COLUMNS = [
    "Model_ID",
    "Saved_Folder",
    "Train_Corpus",
    "Color_Mode",
    "CLAHE",
    "Architecture",
    "Antialiased",
    "Img_Size",
    "Batch_Size",
    "Phase1_Ep",
    "Phase2_Ep",
    "Drop1",
    "Drop2",
    "Eval_Corpus",
    "Samples",
    "Accuracy_Pct",
    "Macro_F1_Pct",
    "Weighted_F1_Pct",
    "Loss",
    "PriorAdj_Acc_Pct",
    "PriorAdj_MacroF1_Pct",
    "AdaBN_Acc_Pct",
    "AdaBN_MacroF1_Pct",
]

HYPER_RE = re.compile(r"^(\d+)px_bs(\d+)_ep(\d+)-(\d+)_dr(\d+)-(\d+)$")


def _is_valid_ds_tag(tag: str) -> bool:
    tokens = [t.strip().lower() for t in tag.split("+") if t.strip()]
    return bool(tokens) and all(t in TAG_TO_CORPUS for t in tokens)


def discover_saved_models(saved_models_dir: str = "saved_models") -> list[tuple[str, str, str]]:
    """
    Recursively finds all finished .keras checkpoints under saved_models/
    (ignoring saved_models/_in_progress/).
    Returns list of (stem, folder_label, full_path).
    """
    root = Path(saved_models_dir)
    if not root.exists():
        return []

    found = []
    for p in sorted(root.rglob("*.keras")):
        if "_in_progress" in p.parts:
            continue
        rel_parent = p.parent.relative_to(root).as_posix()
        folder_label = "root" if rel_parent == "." else rel_parent
        found.append((p.stem, folder_label, str(p)))
    return found


def parse_model_stem(stem: str):
    """
    Parses all three naming conventions cleanly:
      1. New format:  {arch}__{ds}__{color}[_clahe]__{aa|std}__{img}px_bs{bs}_ep{ep1}-{ep2}_dr{d1}-{d2}
      2. Mid format:  {ds}_{arch}_{aa|std}_{img}_{bs}_{ep1}_{ep2}_d{d1}_d{d2}
      3. Old format:  raffer_{arch}_{img}_{bs}_{ep1}_{ep2}
    """
    # 1. New double-underscore format
    if "__" in stem:
        sections = stem.split("__")
        if len(sections) == 5:
            arch, ds_tag, prep_tag, aa_tag, hyper_tag = sections
            if _is_valid_ds_tag(ds_tag) and aa_tag in ("aa", "std"):
                m = HYPER_RE.match(hyper_tag)
                if m:
                    img_size, batch_size, ep1, ep2, d1, d2 = (int(g) for g in m.groups())
                    corpora = normalize_corpus_list(ds_tag)
                    prep_tokens = prep_tag.lower().split("_")
                    use_gray = prep_tokens[0] == "gray"
                    use_clahe = "clahe" in prep_tokens
                    return {
                        "Model_ID": stem,
                        "Train_Corpus": corpora_to_label(corpora),
                        "Train_Corpora_List": corpora,
                        "Use_Grayscale": use_gray,
                        "Color_Mode": "Grayscale" if use_gray else "RGB",
                        "Use_CLAHE": use_clahe,
                        "Architecture": arch,
                        "Antialiased": (aa_tag == "aa") and (arch not in ("convnext", "vggface2")),
                        "Img_Size": img_size,
                        "Batch_Size": batch_size,
                        "Phase1_Ep": ep1,
                        "Phase2_Ep": ep2,
                        "Drop1": round(d1 / 100.0, 2),
                        "Drop2": round(d2 / 100.0, 2),
                    }

    parts = stem.split("_")

    # 2. Previous single-underscore format
    if len(parts) >= 9 and parts[-1].startswith("d") and parts[-2].startswith("d"):
        ds_tag = parts[0]
        if _is_valid_ds_tag(ds_tag):
            try:
                drop2 = int(parts[-1][1:]) / 100.0
                drop1 = int(parts[-2][1:]) / 100.0
                ep2 = int(parts[-3])
                ep1 = int(parts[-4])
                batch_size = int(parts[-5])
                img_size = int(parts[-6])
                aa_flag = parts[-7].lower()
                if aa_flag not in ("aa", "std"):
                    return None
                arch = "_".join(parts[1:-7])
                corpora = normalize_corpus_list(ds_tag)
                use_gray = requires_grayscale(corpora)
                return {
                    "Model_ID": stem,
                    "Train_Corpus": corpora_to_label(corpora),
                    "Train_Corpora_List": corpora,
                    "Use_Grayscale": use_gray,
                    "Color_Mode": "Grayscale" if use_gray else "RGB",
                    "Use_CLAHE": False,
                    "Architecture": arch,
                    "Antialiased": (aa_flag == "aa") and (arch not in ("convnext", "vggface2")),
                    "Img_Size": img_size,
                    "Batch_Size": batch_size,
                    "Phase1_Ep": ep1,
                    "Phase2_Ep": ep2,
                    "Drop1": round(drop1, 2),
                    "Drop2": round(drop2, 2),
                }
            except ValueError:
                return None

    # 3. Earlier raffer_ format
    if len(parts) >= 6 and parts[0] == "raffer":
        try:
            ep2 = int(parts[-1])
            ep1 = int(parts[-2])
            batch_size = int(parts[-3])
            img_size = int(parts[-4])
            arch = "_".join(parts[1:-4])
            return {
                "Model_ID": stem,
                "Train_Corpus": "RAF-DB + FER-2013",
                "Train_Corpora_List": ["RAF-DB", "FER-2013"],
                "Use_Grayscale": True,
                "Color_Mode": "Grayscale",
                "Use_CLAHE": False,
                "Architecture": arch,
                "Antialiased": False,
                "Img_Size": img_size,
                "Batch_Size": batch_size,
                "Phase1_Ep": ep1,
                "Phase2_Ep": ep2,
                "Drop1": 0.50,
                "Drop2": 0.30,
            }
        except ValueError:
            return None

    return None


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)

    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)

    present = support > 0
    macro_f1 = float(np.mean(f1[present])) if np.any(present) else 0.0
    weighted_f1 = float(np.sum(f1 * support) / max(1.0, np.sum(support)))
    acc = float(np.sum(tp) / max(1.0, np.sum(support)))
    return acc, macro_f1, weighted_f1, cm


def save_confusion_matrix(cm: np.ndarray, model_id: str, corpus_name: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    corpus_slug = corpus_name.lower().replace("-", "")
    safe_id = model_id.replace("+", "_")
    base_name = os.path.join(out_dir, f"{safe_id}_{corpus_slug}_cm")

    cm_df = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
    cm_df.to_csv(f"{base_name}.csv")

    if plt is not None:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(
            cm.astype(np.float64),
            row_sums,
            out=np.zeros_like(cm, dtype=np.float64),
            where=row_sums > 0,
        )

        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ax.set_xticks(np.arange(NUM_CLASSES))
        ax.set_yticks(np.arange(NUM_CLASSES))
        ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"{model_id}\n{corpus_name} (3-View TTA)", fontsize=9)

        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8,
                )

        fig.tight_layout()
        fig.savefig(f"{base_name}.png", dpi=150)
        plt.close(fig)


def collect_tta_predictions(model, loader, device, model_stem: str, corpus_name: str, tag: str = "TTA"):
    all_probs = []
    all_y = []
    total_batches = len(loader)
    total_samples = 0
    start_t = time.time()

    with torch.no_grad():
        for b_idx, (x, y) in enumerate(loader, start=1):
            x = x.to(device, non_blocking=True)
            preds_np = predict_with_tta(model, x)
            y_np = y.numpy() if hasattr(y, "numpy") else ops.convert_to_numpy(y)

            all_probs.append(preds_np)
            all_y.append(y_np)
            total_samples += len(y_np)

            if b_idx == 1 or b_idx % 20 == 0 or b_idx == total_batches:
                elapsed = max(1e-3, time.time() - start_t)
                speed_ips = total_samples / elapsed
                emit_event(
                    "EVAL",
                    "BATCH",
                    f"[{corpus_name} {tag}] Batch {b_idx}/{total_batches} ({total_samples} imgs | {speed_ips:.1f} img/s)",
                    {
                        "status": f"EVALUATING ({corpus_name})",
                        "model": model_stem,
                        "phase": f"Eval {tag}: {corpus_name}",
                        "epoch": 1,
                        "total_epochs": 1,
                        "batch": b_idx,
                        "total_batches": total_batches,
                        "speed_ips": round(speed_ips, 1),
                        "eta_sec": round((elapsed / b_idx) * (total_batches - b_idx), 1),
                    },
                )

    probs = np.concatenate(all_probs, axis=0)
    y_onehot = np.concatenate(all_y, axis=0)
    return probs, y_onehot


def evaluate_corpus_full(model, loader, device, model_stem: str, corpus_name: str, train_priors: np.ndarray):
    # 1. Strict Zero-Shot / Standard 3-View TTA
    probs, y_onehot = collect_tta_predictions(model, loader, device, model_stem, corpus_name, tag="TTA")
    y_true = np.argmax(y_onehot, axis=-1)
    y_pred = np.argmax(probs, axis=-1)

    probs_clip = np.clip(probs.astype(np.float64), 1e-7, 1.0 - 1e-7)
    avg_loss = float(-np.sum(y_onehot * np.log(probs_clip))) / max(1, len(y_true))
    acc, macro_f1, weighted_f1, cm = compute_metrics(y_true, y_pred, NUM_CLASSES)

    # 2. Post-Hoc Prior Adjustment (tau = 0.5, zero retraining)
    adj_probs = apply_prior_adjustment(probs, train_priors, tau=0.5)
    adj_acc, adj_macro_f1, _, _ = compute_metrics(y_true, np.argmax(adj_probs, axis=-1), NUM_CLASSES)

    # 3. Transductive AdaBN (reversible BN stat adaptation on unlabeled target corpus)
    bn_snapshot = snapshot_bn_state(model)
    adapted = adapt_batchnorm_on_loader(model, loader, device)
    if adapted:
        adabn_probs, _ = collect_tta_predictions(model, loader, device, model_stem, corpus_name, tag="AdaBN")
        adabn_acc, adabn_macro_f1, _, _ = compute_metrics(y_true, np.argmax(adabn_probs, axis=-1), NUM_CLASSES)
        restore_bn_state(model, bn_snapshot)
    else:
        adabn_acc, adabn_macro_f1 = acc, macro_f1

    return {
        "samples": len(y_true),
        "acc": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "loss": avg_loss,
        "cm": cm,
        "prior_acc": adj_acc,
        "prior_f1": adj_macro_f1,
        "adabn_acc": adabn_acc,
        "adabn_f1": adabn_macro_f1,
    }


def load_or_init_csv(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        return pd.DataFrame(columns=CSV_COLUMNS)

    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return pd.DataFrame(columns=CSV_COLUMNS)

    if not {"Model_ID", "Eval_Corpus"}.issubset(df.columns):
        legacy_path = csv_path.replace(".csv", "_legacy.csv")
        if not os.path.exists(legacy_path):
            shutil.copy2(csv_path, legacy_path)
            emit_event("EVAL", "INFO", f"Backed up legacy single-corpus CSV to {legacy_path}")
        return pd.DataFrame(columns=CSV_COLUMNS)

    defaults = {
        "Saved_Folder": "root",
        "Color_Mode": "Grayscale",
        "CLAHE": False,
        "Antialiased": False,
        "Drop1": 0.50,
        "Drop2": 0.30,
        "PriorAdj_Acc_Pct": np.nan,
        "PriorAdj_MacroF1_Pct": np.nan,
        "AdaBN_Acc_Pct": np.nan,
        "AdaBN_MacroF1_Pct": np.nan,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val

    return df[CSV_COLUMNS]


def print_summary(df: pd.DataFrame):
    if df.empty:
        return
    print("\n==========================================================================================")
    print("CROSS-CORPUS BENCHMARK SUMMARY (3-View TTA | Strict vs Prior-Adjusted vs AdaBN)")
    print("==========================================================================================")
    acc_pivot = df.pivot_table(
        index=["Saved_Folder", "Train_Corpus", "Model_ID"], columns="Eval_Corpus", values="Accuracy_Pct"
    )
    ordered_cols = [c for c in EVAL_CORPORA if c in acc_pivot.columns]
    print("\n--- Strict Zero-Shot Accuracy (%) ---")
    print(acc_pivot[ordered_cols].round(2).to_string())

    if "PriorAdj_Acc_Pct" in df.columns and df["PriorAdj_Acc_Pct"].notna().any():
        pa_pivot = df.pivot_table(
            index=["Saved_Folder", "Train_Corpus", "Model_ID"], columns="Eval_Corpus", values="PriorAdj_Acc_Pct"
        )
        print("\n--- Post-Hoc Prior-Adjusted Accuracy (%, tau=0.5) ---")
        print(pa_pivot[[c for c in EVAL_CORPORA if c in pa_pivot.columns]].round(2).to_string())

    if "AdaBN_Acc_Pct" in df.columns and df["AdaBN_Acc_Pct"].notna().any():
        bn_pivot = df.pivot_table(
            index=["Saved_Folder", "Train_Corpus", "Model_ID"], columns="Eval_Corpus", values="AdaBN_Acc_Pct"
        )
        print("\n--- Transductive AdaBN Accuracy (%) ---")
        print(bn_pivot[[c for c in EVAL_CORPORA if c in bn_pivot.columns]].round(2).to_string())
    print("==========================================================================================\n", flush=True)


def main():
    saved_models_dir = "saved_models"
    results_dir = "results"
    cm_dir = os.path.join(results_dir, "confusion_matrices")
    csv_path = os.path.join(results_dir, "model_comparison.csv")

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(cm_dir, exist_ok=True)

    discovered = discover_saved_models(saved_models_dir)
    if not discovered:
        print("No saved .keras models found.", flush=True)
        return

    existing_df = load_or_init_csv(csv_path)
    evaluated_pairs = set()
    if not existing_df.empty:
        for _, row in existing_df.iterrows():
            evaluated_pairs.add((str(row["Model_ID"]), str(row["Eval_Corpus"])))

    pending = []
    for stem, folder_label, full_path in discovered:
        meta = parse_model_stem(stem)
        if meta is None:
            continue
        missing_corpora = [c for c in EVAL_CORPORA if (stem, c) not in evaluated_pairs]
        if missing_corpora:
            pending.append((full_path, folder_label, meta, missing_corpora))

    if not pending:
        print("All parsed models are already evaluated across all corpora.", flush=True)
        print_summary(existing_df)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emit_event(
        "EVAL",
        "EVAL",
        f"Starting cross-corpus evaluation for {len(pending)} model(s) on {device} (Policy: {AMP_POLICY})",
    )
    print(f"\nFound {len(pending)} model(s) pending cross-corpus evaluation on {device} ({AMP_POLICY})...", flush=True)

    loader_cache = {}
    new_rows = []

    for model_path, folder_label, meta, missing_corpora in pending:
        stem = meta["Model_ID"]
        arch = meta["Architecture"]
        img_size = (meta["Img_Size"], meta["Img_Size"])
        eval_bs = max(32, meta["Batch_Size"])
        jaffe_in_train = "JAFFE" in meta["Train_Corpora_List"]
        use_grayscale = meta["Use_Grayscale"]
        use_clahe = meta["Use_CLAHE"]

        emit_event("EVAL", "EVAL", f"Loading weights for {stem} ({folder_label})...", {"status": "LOADING CHECKPOINT", "model": stem})
        print(
            f"\n--> Evaluating: {stem} [Folder={folder_label} | Train={meta['Train_Corpus']} | "
            f"Mode={meta['Color_Mode']} | CLAHE={use_clahe} | BlurPool={meta['Antialiased']}]",
            flush=True,
        )

        try:
            cache_key = (img_size, eval_bs, jaffe_in_train, use_grayscale, use_clahe)
            if cache_key not in loader_cache:
                eval_loaders, _, _ = get_eval_loaders(
                    batch_size=eval_bs,
                    img_size=img_size,
                    num_workers=0,
                    jaffe_heldout_only=jaffe_in_train,
                    force_grayscale=use_grayscale,
                    use_clahe=use_clahe,
                    seed=42,
                )
                loader_cache[cache_key] = eval_loaders
            eval_loaders = loader_cache[cache_key]
            train_priors = get_train_class_priors(meta["Train_Corpora_List"])

            model, _ = build_model(
                model_name=arch,
                num_classes=NUM_CLASSES,
                img_size=img_size,
                pretrained=False,
                antialiased=meta["Antialiased"],
                drop1=meta["Drop1"],
                drop2=meta["Drop2"],
            )
            model.load_weights(model_path)

            for corpus_name in missing_corpora:
                loader = eval_loaders[corpus_name]
                res = evaluate_corpus_full(model, loader, device, stem, corpus_name, train_priors)
                save_confusion_matrix(res["cm"], stem, corpus_name, cm_dir)

                new_rows.append({
                    "Model_ID": stem,
                    "Saved_Folder": folder_label,
                    "Train_Corpus": meta["Train_Corpus"],
                    "Color_Mode": meta["Color_Mode"],
                    "CLAHE": use_clahe,
                    "Architecture": arch,
                    "Antialiased": meta["Antialiased"],
                    "Img_Size": meta["Img_Size"],
                    "Batch_Size": meta["Batch_Size"],
                    "Phase1_Ep": meta["Phase1_Ep"],
                    "Phase2_Ep": meta["Phase2_Ep"],
                    "Drop1": meta["Drop1"],
                    "Drop2": meta["Drop2"],
                    "Eval_Corpus": corpus_name,
                    "Samples": res["samples"],
                    "Accuracy_Pct": round(res["acc"] * 100.0, 2),
                    "Macro_F1_Pct": round(res["macro_f1"] * 100.0, 2),
                    "Weighted_F1_Pct": round(res["weighted_f1"] * 100.0, 2),
                    "Loss": round(res["loss"], 4),
                    "PriorAdj_Acc_Pct": round(res["prior_acc"] * 100.0, 2),
                    "PriorAdj_MacroF1_Pct": round(res["prior_f1"] * 100.0, 2),
                    "AdaBN_Acc_Pct": round(res["adabn_acc"] * 100.0, 2),
                    "AdaBN_MacroF1_Pct": round(res["adabn_f1"] * 100.0, 2),
                })

                domain_tag = "IN-DOMAIN" if corpus_name in meta["Train_Corpora_List"] else "CROSS-CORPUS"
                res_msg = (
                    f"{stem} [{corpus_name} | {domain_tag}] -> "
                    f"TTA: {res['acc']*100:.2f}% (F1 {res['macro_f1']*100:.2f}%) | "
                    f"PriorAdj: {res['prior_acc']*100:.2f}% | "
                    f"AdaBN: {res['adabn_acc']*100:.2f}% | Loss: {res['loss']:.4f}"
                )
                emit_event("EVAL", "EPOCH", res_msg)
                print(f"    {res_msg}", flush=True)

            del model
            keras.backend.clear_session()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            import traceback
            traceback.print_exc()
            emit_event("EVAL", "ERROR", f"Failed evaluating {stem}: {e}")
            print(f"    [ERROR] Failed evaluating {stem}: {e}", flush=True)

    if new_rows:
        new_df = pd.DataFrame(new_rows, columns=CSV_COLUMNS)
        combined_df = pd.concat([existing_df, new_df], ignore_index=True) if not existing_df.empty else new_df
        combined_df = combined_df.drop_duplicates(subset=["Model_ID", "Eval_Corpus"], keep="last")

        corpus_order = {c: i for i, c in enumerate(EVAL_CORPORA)}
        combined_df["_sort_corpus"] = combined_df["Eval_Corpus"].map(lambda c: corpus_order.get(c, 99))
        combined_df = combined_df.sort_values(
            by=["Saved_Folder", "Train_Corpus", "Architecture", "Model_ID", "_sort_corpus"]
        ).drop(columns=["_sort_corpus"])

        combined_df.to_csv(csv_path, index=False)
        emit_event("EVAL", "CKPT", f"Updated graph-ready benchmark CSV -> {csv_path}")
        print(f"\nSaved graph-ready results to {csv_path}", flush=True)
        print_summary(combined_df)


if __name__ == "__main__":
    main()