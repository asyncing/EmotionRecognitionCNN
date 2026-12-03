import os
import gc
import argparse

os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import pandas as pd
import torch
import keras

from dataset import NUM_CLASSES, get_eval_loaders, get_train_class_priors
from models import (
    AMP_POLICY,
    adapt_batchnorm_on_loader,
    apply_prior_adjustment,
    build_model,
    restore_bn_state,
    snapshot_bn_state,
)
from evaluate import (
    EVAL_CORPORA,
    collect_tta_predictions,
    compute_metrics,
    discover_saved_models,
    parse_model_stem,
    save_confusion_matrix,
)


def select_diverse_models(csv_path: str, top_k: int = 4, target_corpus: str = "JAFFE"):
    """
    Automatically picks the highest-scoring checkpoint per distinct architecture
    (excluding broken resnet152) from saved_models/.
    """
    discovered = {stem: path for stem, _, path in discover_saved_models("saved_models")}
    parsed = {}
    for stem, path in discovered.items():
        meta = parse_model_stem(stem)
        if meta is not None and meta["Architecture"] != "resnet152":
            parsed[stem] = (meta, path)

    if not parsed:
        raise RuntimeError("No valid checkpoints found under saved_models/.")

    ranked_stems = list(parsed.keys())
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            sub = df[df["Eval_Corpus"] == target_corpus].sort_values("Accuracy_Pct", ascending=False)
            ranked = [s for s in sub["Model_ID"].astype(str).tolist() if s in parsed]
            for s in ranked_stems:
                if s not in ranked:
                    ranked.append(s)
            ranked_stems = ranked
        except Exception:
            pass

    chosen = []
    seen_arch = set()
    for stem in ranked_stems:
        meta, path = parsed[stem]
        if meta["Architecture"] not in seen_arch:
            chosen.append((stem, meta, path))
            seen_arch.add(meta["Architecture"])
        if len(chosen) >= top_k:
            break
    return chosen


def run_ensemble(top_k: int = 4, use_adabn: bool = False):
    csv_path = os.path.join("results", "model_comparison.csv")
    out_csv = os.path.join("results", "ensemble_comparison.csv")
    cm_dir = os.path.join("results", "confusion_matrices")
    os.makedirs("results", exist_ok=True)

    chosen = select_diverse_models(csv_path, top_k=top_k, target_corpus="JAFFE")
    print("\n============================================================================")
    print(f"ENSEMBLE EVALUATION ({len(chosen)} Diverse Backbones | Policy: {AMP_POLICY} | AdaBN={use_adabn})")
    print("============================================================================")
    for stem, meta, path in chosen:
        print(f"  + {stem} [{meta['Architecture']} | Train={meta['Train_Corpus']} | Mode={meta['Color_Mode']}]")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader_cache = {}
    per_corpus_probs = {c: [] for c in EVAL_CORPORA}
    per_corpus_priors = {c: [] for c in EVAL_CORPORA}
    per_corpus_labels = {}

    for stem, meta, model_path in chosen:
        img_size = (meta["Img_Size"], meta["Img_Size"])
        eval_bs = max(32, meta["Batch_Size"])
        jaffe_in_train = "JAFFE" in meta["Train_Corpora_List"]
        use_gray = meta["Use_Grayscale"]
        use_clahe = meta["Use_CLAHE"]

        cache_key = (img_size, eval_bs, jaffe_in_train, use_gray, use_clahe)
        if cache_key not in loader_cache:
            eval_loaders, _, _ = get_eval_loaders(
                batch_size=eval_bs,
                img_size=img_size,
                num_workers=0,
                jaffe_heldout_only=jaffe_in_train,
                force_grayscale=use_gray,
                use_clahe=use_clahe,
                seed=42,
            )
            loader_cache[cache_key] = eval_loaders
        eval_loaders = loader_cache[cache_key]
        priors = get_train_class_priors(meta["Train_Corpora_List"])

        model, _ = build_model(
            model_name=meta["Architecture"],
            num_classes=NUM_CLASSES,
            img_size=img_size,
            pretrained=False,
            antialiased=meta["Antialiased"],
            drop1=meta["Drop1"],
            drop2=meta["Drop2"],
        )
        model.load_weights(model_path)

        print(f"\n--> Collecting 3-View TTA probabilities for: {stem}")
        for corpus_name in EVAL_CORPORA:
            loader = eval_loaders[corpus_name]
            bn_snap = snapshot_bn_state(model) if use_adabn else None
            if use_adabn:
                adapt_batchnorm_on_loader(model, loader, device)

            probs, y_onehot = collect_tta_predictions(model, loader, device, stem, corpus_name, tag="ENS")
            if use_adabn and bn_snap is not None:
                restore_bn_state(model, bn_snap)

            y_true = np.argmax(y_onehot, axis=-1)
            acc, f1, _, _ = compute_metrics(y_true, np.argmax(probs, axis=-1), NUM_CLASSES)
            print(f"    [{corpus_name:<8}] Individual TTA Acc: {acc*100:6.2f}% | Macro-F1: {f1*100:6.2f}%")

            per_corpus_probs[corpus_name].append(probs)
            per_corpus_priors[corpus_name].append(priors)
            if corpus_name not in per_corpus_labels:
                per_corpus_labels[corpus_name] = y_onehot

        del model
        keras.backend.clear_session()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n============================================================================")
    print("ENSEMBLE + POST-HOC PRIOR ADJUSTMENT SWEEP (tau = 0.00 -> 1.00)")
    print("============================================================================")
    rows = []
    mode_tag = "Ensemble_AdaBN_TTA" if use_adabn else "Ensemble_Strict_TTA"

    for corpus_name in EVAL_CORPORA:
        y_onehot = per_corpus_labels[corpus_name]
        y_true = np.argmax(y_onehot, axis=-1)
        prob_list = per_corpus_probs[corpus_name]
        prior_list = per_corpus_priors[corpus_name]

        print(f"\n--- {corpus_name} (N={len(y_true)}) ---")
        best_tau = 0.0
        best_acc = -1.0
        best_cm = None

        for tau in [0.0, 0.25, 0.50, 0.75, 1.00]:
            adj_stack = [apply_prior_adjustment(p, pi, tau=tau) for p, pi in zip(prob_list, prior_list)]
            ens_probs = np.mean(adj_stack, axis=0)
            ens_clip = np.clip(ens_probs, 1e-7, 1.0 - 1e-7)
            loss = float(-np.sum(y_onehot * np.log(ens_clip))) / max(1, len(y_true))
            acc, macro_f1, weighted_f1, cm = compute_metrics(y_true, np.argmax(ens_probs, axis=-1), NUM_CLASSES)

            print(
                f"  tau={tau:.2f} -> Acc: {acc*100:6.2f}% | Macro-F1: {macro_f1*100:6.2f}% | "
                f"Weighted-F1: {weighted_f1*100:6.2f}% | Loss: {loss:.4f}"
            )
            rows.append({
                "Ensemble_Mode": mode_tag,
                "Num_Models": len(chosen),
                "Models": " + ".join(s for s, _, _ in chosen),
                "Eval_Corpus": corpus_name,
                "Tau": tau,
                "Samples": len(y_true),
                "Accuracy_Pct": round(acc * 100.0, 2),
                "Macro_F1_Pct": round(macro_f1 * 100.0, 2),
                "Weighted_F1_Pct": round(weighted_f1 * 100.0, 2),
                "Loss": round(loss, 4),
            })

            if acc > best_acc:
                best_acc = acc
                best_tau = tau
                best_cm = cm

        if best_cm is not None:
            save_confusion_matrix(best_cm, f"ensemble_{mode_tag.lower()}_tau{int(best_tau*100)}", corpus_name, cm_dir)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)
    print(f"\nSaved ensemble sweep results to {out_csv}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate diverse multi-model ensemble with prior adjustment.")
    parser.add_argument("--top-k", type=int, default=4, help="Number of distinct architectures to ensemble")
    parser.add_argument("--adabn", action="store_true", help="Enable transductive AdaBN before TTA")
    args = parser.parse_args()
    run_ensemble(top_k=args.top_k, use_adabn=args.adabn)