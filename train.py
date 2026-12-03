import os
import sys
import gc
import math
import time
import shutil
import argparse
import warnings
from datetime import datetime

warnings.filterwarnings("ignore", message=".*Gradients do not exist for variables.*")
os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import torch
import keras
from keras import ops

from dataset import (
    NUM_CLASSES,
    corpora_to_label,
    get_eval_loaders,
    get_train_val_loaders,
    normalize_corpus_list,
    requires_grayscale,
)
from models import (
    AMP_POLICY,
    build_model,
    freeze_backbone,
    predict_with_tta,
    unfreeze_backbone,
)
from logger_utils import emit_event, get_control_command, set_control_command


def _count_params(model):
    total = sum(math.prod(w.shape) for w in model.weights)
    trainable = sum(math.prod(w.shape) for w in model.trainable_weights)
    return total, trainable


def _quick_eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int):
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
    acc = float(np.sum(tp) / max(1.0, np.sum(support)))
    return acc, macro_f1


class InteractiveTrainingLogger(keras.callbacks.Callback):
    def __init__(
        self,
        model_stem: str,
        staging_path: str,
        phase_label: str,
        total_epochs: int,
        total_batches: int,
        batch_size: int,
        eval_config: dict,
        shared_state: dict,
        initial_best_val: float | None = None,
        log_every: int = 25,
    ):
        super().__init__()
        self.model_stem = model_stem
        self.staging_path = staging_path
        self.phase_label = phase_label
        self.total_epochs = total_epochs
        self.total_batches = total_batches
        self.batch_size = batch_size
        self.eval_config = eval_config
        self.shared_state = shared_state
        self.best_val_acc = initial_best_val if initial_best_val is not None else 0.0
        self.log_every = log_every
        self.epoch_start_time = 0.0
        self.current_epoch = 1
        self.current_batch = 0

    def _ensure_eval_loaders(self):
        if self.shared_state.get("eval_loaders") is None:
            emit_event(
                "EVAL",
                "INFO",
                "Preparing RAF-DB, FER-2013, and JAFFE loaders for cross-corpus test...",
                {"status": "LOADING EVAL SETS"},
            )
            loaders, _, _ = get_eval_loaders(
                batch_size=max(32, self.batch_size),
                img_size=self.eval_config["img_size"],
                num_workers=0,
                jaffe_heldout_only=self.eval_config["jaffe_in_train"],
                force_grayscale=self.eval_config["use_grayscale"],
                use_clahe=self.eval_config["use_clahe"],
                seed=42,
            )
            self.shared_state["eval_loaders"] = loaders
        return self.shared_state["eval_loaders"]

    def _run_cross_corpus_tta_eval(self, result_prefix: str, log_tag: str, status_banner: str):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loaders = self._ensure_eval_loaders()
        train_corpora_set = set(self.eval_config["train_corpora"])

        emit_event(
            "EVAL",
            "PHASE",
            f"{log_tag} — running 3-view TTA cross-corpus evaluation...",
            {"status": status_banner},
        )

        with torch.no_grad():
            for corpus_name in ["RAF-DB", "FER-2013", "JAFFE"]:
                loader = loaders[corpus_name]
                all_true = []
                all_pred = []
                total_loss = 0.0
                total_samples = 0

                for x, y in loader:
                    x = x.to(device, non_blocking=True)
                    preds_np = predict_with_tta(self.model, x)
                    y_np = y.numpy() if hasattr(y, "numpy") else ops.convert_to_numpy(y)

                    preds_np = np.clip(preds_np.astype(np.float64), 1e-7, 1.0 - 1e-7)
                    total_loss += float(-np.sum(y_np * np.log(preds_np)))
                    total_samples += len(y_np)

                    all_true.append(np.argmax(y_np, axis=-1))
                    all_pred.append(np.argmax(preds_np, axis=-1))

                y_true = np.concatenate(all_true, axis=0)
                y_pred = np.concatenate(all_pred, axis=0)
                acc, macro_f1 = _quick_eval_metrics(y_true, y_pred, NUM_CLASSES)
                avg_loss = total_loss / max(1, total_samples)
                domain = "IN-DOMAIN" if corpus_name in train_corpora_set else "CROSS-CORPUS"

                print(
                    f"{result_prefix}:{corpus_name},{domain},{acc * 100:.2f},{macro_f1 * 100:.2f},{avg_loss:.4f}",
                    flush=True,
                )
                emit_event(
                    "EVAL",
                    "EPOCH",
                    f"[{log_tag} | {corpus_name} ({domain})] Acc: {acc * 100:.2f}% | Macro-F1: {macro_f1 * 100:.2f}% | Loss: {avg_loss:.4f}",
                )

    def _run_best_weights_check_and_resume(self):
        set_control_command("RUN")

        if not os.path.exists(self.staging_path):
            msg = "No best-validation checkpoint saved yet (wait for Epoch 1 validation to finish)."
            print(f"BEST_TEST_SKIPPED:{msg}", flush=True)
            emit_event("EVAL", "WARN", msg)
            return

        test_start = time.time()
        val_pct = self.best_val_acc * 100.0
        print(
            f"BEST_TEST_START:Best Val {val_pct:.2f}%,{self.phase_label} Ep {self.current_epoch}/{self.total_epochs} Batch {self.current_batch}/{self.total_batches}",
            flush=True,
        )

        live_weights = self.model.get_weights()
        try:
            self.model.load_weights(self.staging_path)
            self._run_cross_corpus_tta_eval(
                result_prefix="BEST_TEST_RESULT",
                log_tag=f"BEST WEIGHTS ({val_pct:.2f}% Val)",
                status_banner="TESTING BEST WEIGHTS",
            )
        except Exception as e:
            err = f"Best-weights test failed: {e}"
            print(f"BEST_TEST_SKIPPED:{err}", flush=True)
            emit_event("EVAL", "ERROR", err)
        finally:
            self.model.set_weights(live_weights)
            del live_weights
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self.epoch_start_time += time.time() - test_start
        done_msg = "Live weights restored — resuming training automatically..."
        print(f"BEST_TEST_DONE:{done_msg}", flush=True)
        emit_event(
            "TRAIN",
            "INFO",
            done_msg,
            {"status": f"TRAINING ({self.phase_label})"},
        )

    def _check_control(self):
        cmd = get_control_command()
        if cmd == "ABORT":
            self.shared_state["user_aborted"] = True
            self.model.stop_training = True
            return

        if cmd == "TEST_BEST":
            self._run_best_weights_check_and_resume()
            return

        if cmd != "PAUSE":
            return

        pause_start = time.time()
        print(
            f"PAUSED_EVAL_START:{self.phase_label},Ep {self.current_epoch}/{self.total_epochs},Batch {self.current_batch}/{self.total_batches}",
            flush=True,
        )
        self._run_cross_corpus_tta_eval(
            result_prefix="PAUSED_EVAL_RESULT",
            log_tag="LIVE PAUSE TEST",
            status_banner="PAUSED // TESTING",
        )

        print("PAUSED_WAITING:Select 'SAVE & FINISH' or 'CONTINUE TRAINING' in the Control Panel.", flush=True)
        emit_event(
            "TRAIN",
            "CKPT",
            "Cross-corpus test complete. Waiting for user decision (Save & Finish vs. Continue Training)...",
            {"status": "PAUSED // AWAITING DECISION"},
        )

        while True:
            time.sleep(0.20)
            decision = get_control_command()

            if decision == "CONTINUE":
                set_control_command("RUN")
                self.epoch_start_time += time.time() - pause_start
                print("PAUSED_RESUMED:Resuming training from current state...", flush=True)
                emit_event(
                    "TRAIN",
                    "INFO",
                    f"Resumed training [{self.phase_label}] Ep {self.current_epoch}/{self.total_epochs} Batch {self.current_batch}/{self.total_batches}",
                    {"status": f"TRAINING ({self.phase_label})"},
                )
                return

            if decision == "SAVE_AND_FINISH":
                set_control_command("RUN")
                self.model.save(self.staging_path)
                self.shared_state["user_saved_early"] = True
                self.model.stop_training = True
                msg = "User accepted paused model -> finalizing into finish-date folder..."
                print(f"PAUSED_SAVED:{msg}", flush=True)
                emit_event("TRAIN", "CKPT", msg, {"status": "SAVING CHECKPOINT"})
                return

            if decision == "ABORT":
                self.shared_state["user_aborted"] = True
                self.model.stop_training = True
                return

    def on_epoch_begin(self, epoch, logs=None):
        self.current_epoch = epoch + 1
        self.current_batch = 0
        self.epoch_start_time = time.time()
        msg = f"[{self.phase_label}] Epoch {self.current_epoch}/{self.total_epochs} started ({self.total_batches} batches)..."
        print(f"STATUS_MSG:{msg}", flush=True)
        emit_event(
            "TRAIN",
            "INFO",
            msg,
            {
                "status": f"TRAINING ({self.phase_label})",
                "model": self.model_stem,
                "phase": self.phase_label,
                "epoch": self.current_epoch,
                "total_epochs": self.total_epochs,
                "batch": 0,
                "total_batches": self.total_batches,
            },
        )

    def on_train_batch_end(self, batch, logs=None):
        step = batch + 1
        self.current_batch = step
        logs = logs or {}
        loss = float(logs.get("loss", 0.0))

        if math.isnan(loss) or math.isinf(loss):
            err_msg = f"[{self.phase_label}] NaN/Inf loss detected at Ep {self.current_epoch}, Batch {step}! Stopping."
            print(f"FATAL_ERROR:{err_msg}", flush=True)
            emit_event("TRAIN", "ERROR", err_msg, {"status": "NAN DETECTED"})
            self.model.stop_training = True
            return

        if step == 1 or step % self.log_every == 0 or step == self.total_batches:
            elapsed = max(1e-3, time.time() - self.epoch_start_time)
            samples_done = step * self.batch_size
            speed_ips = samples_done / elapsed
            remaining_batches = max(0, self.total_batches - step)
            eta_sec = (elapsed / step) * remaining_batches

            acc = float(logs.get("accuracy", 0.0))
            pct = (step / max(1, self.total_batches)) * 100.0

            eta_m, eta_s = divmod(int(eta_sec), 60)
            msg = (
                f"[{self.phase_label}] Ep {self.current_epoch}/{self.total_epochs} | "
                f"Batch {step}/{self.total_batches} ({pct:.1f}%) | "
                f"loss={loss:.4f}, acc={acc:.4f} | {speed_ips:.1f} img/s | ETA {eta_m:02d}m{eta_s:02d}s"
            )
            print(f"BATCH_LOG:{msg}", flush=True)
            emit_event(
                "TRAIN",
                "BATCH",
                msg,
                {
                    "status": f"TRAINING ({self.phase_label})",
                    "model": self.model_stem,
                    "phase": self.phase_label,
                    "epoch": self.current_epoch,
                    "total_epochs": self.total_epochs,
                    "batch": step,
                    "total_batches": self.total_batches,
                    "speed_ips": round(speed_ips, 1),
                    "eta_sec": round(eta_sec, 1),
                    "loss": loss,
                    "acc": acc,
                },
            )

        self._check_control()

    def on_test_begin(self, logs=None):
        if self.model.stop_training:
            return
        msg = f"[{self.phase_label}] Ep {self.current_epoch}/{self.total_epochs} running validation pass..."
        print(f"STATUS_MSG:{msg}", flush=True)
        emit_event("TRAIN", "INFO", msg, {"status": f"VALIDATING ({self.phase_label})"})

    def on_epoch_end(self, epoch, logs=None):
        if self.shared_state.get("user_saved_early") or self.shared_state.get("user_aborted"):
            return

        logs = logs or {}
        elapsed = time.time() - self.epoch_start_time
        loss = float(logs.get("loss", 0.0))
        acc = float(logs.get("accuracy", 0.0))
        val_loss = float(logs.get("val_loss", 0.0))
        val_acc = float(logs.get("val_accuracy", 0.0))

        improved = (not math.isnan(val_acc)) and (val_acc > self.best_val_acc)
        if improved:
            self.best_val_acc = val_acc

        print(
            f"EPOCH_END:{self.phase_label},{epoch + 1},{loss:.4f},{acc:.4f},{val_loss:.4f},{val_acc:.4f}",
            flush=True,
        )
        emit_event(
            "TRAIN",
            "EPOCH",
            f"[{self.phase_label}] Ep {epoch + 1}/{self.total_epochs} finished in {elapsed:.1f}s -> "
            f"loss={loss:.4f}, acc={acc:.4f} | val_loss={val_loss:.4f}, val_acc={val_acc:.4f}",
            {
                "loss": loss,
                "acc": acc,
                "best_val_acc": self.best_val_acc,
            },
        )
        if improved:
            ckpt_msg = f"New best val_accuracy={val_acc * 100:.2f}% -> checkpoint updated"
            print(f"CKPT_SAVED:{ckpt_msg}", flush=True)
            emit_event("TRAIN", "CKPT", ckpt_msg, {"best_val_acc": self.best_val_acc})

        self._check_control()


def _make_warmup_cosine(peak_lr: float, total_epochs: int, steps_per_epoch: int, warmup_epochs: int = 2):
    total_steps = max(1, total_epochs * steps_per_epoch)
    warmup_steps = min(warmup_epochs * steps_per_epoch, total_steps // 4)
    decay_steps = max(1, total_steps - warmup_steps)
    if warmup_steps > 0:
        return keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=peak_lr * 0.1,
            decay_steps=decay_steps,
            alpha=1e-2,
            warmup_target=peak_lr,
            warmup_steps=warmup_steps,
        )
    return keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=peak_lr,
        decay_steps=total_steps,
        alpha=1e-2,
    )


def _finalize_into_date_folder(staging_path: str, base_save_dir: str, model_stem: str) -> str:
    """Moves finished checkpoint into saved_models/<DD_Month>/<model_stem>.keras (e.g., 02_December)."""
    date_folder_name = datetime.now().strftime("%d_%B")
    target_dir = os.path.join(base_save_dir, date_folder_name)
    os.makedirs(target_dir, exist_ok=True)
    final_path = os.path.join(target_dir, f"{model_stem}.keras").replace("\\", "/")
    shutil.move(staging_path, final_path)
    return final_path


def train_job(
    datasets: str,
    model_name: str,
    antialiased: bool,
    force_grayscale: bool,
    use_clahe: bool,
    img_size: int,
    batch_size: int,
    ep1: int,
    ep2: int,
    drop1: float,
    drop2: float,
    model_stem: str,
    base_save_dir: str = "saved_models",
    num_workers: int = 0,
):
    corpora = normalize_corpus_list(datasets)
    corpus_label = corpora_to_label(corpora)
    use_grayscale = requires_grayscale(corpora, force_grayscale=force_grayscale)

    staging_dir = os.path.join(base_save_dir, "_in_progress")
    os.makedirs(staging_dir, exist_ok=True)
    staging_path = os.path.join(staging_dir, f"{model_stem}.keras").replace("\\", "/")
    if os.path.exists(staging_path):
        os.remove(staging_path)

    set_control_command("RUN")

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        device_desc = f"{props.name} ({vram_gb:.1f} GB VRAM) | Policy: {AMP_POLICY}"
    else:
        device_desc = f"CPU | Policy: {AMP_POLICY}"

    print(f"DEVICE:{device_desc}", flush=True)
    emit_event(
        "TRAIN",
        "MODEL",
        f"Job {model_stem} | Train: {corpus_label} | Gray={use_grayscale}, CLAHE={use_clahe}, BlurPool={antialiased}",
        {"status": "PREPARING DATA", "model": model_stem, "phase": "Data Setup"},
    )

    train_loader, val_loader, class_names, num_classes = get_train_val_loaders(
        train_corpora=corpora,
        batch_size=batch_size,
        img_size=(img_size, img_size),
        val_ratio=0.10,
        force_grayscale=use_grayscale,
        use_clahe=use_clahe,
        num_workers=num_workers,
        seed=42,
    )
    steps_per_epoch = len(train_loader)
    log_every = max(1, min(25, steps_per_epoch // 4))

    print(
        f"DATA_READY:corpus={corpus_label},train={len(train_loader.dataset)},val={len(val_loader.dataset)},batches={steps_per_epoch}",
        flush=True,
    )

    effective_aa = antialiased and (model_name not in ("convnext", "vggface2"))
    if antialiased and not effective_aa:
        emit_event("TRAIN", "WARN", f"BlurPool skipped for '{model_name}' (native architecture used).")

    model, base = build_model(
        model_name=model_name,
        num_classes=num_classes,
        img_size=(img_size, img_size),
        pretrained=True,
        antialiased=effective_aa,
        drop1=drop1,
        drop2=drop2,
    )
    total_p, train_p = _count_params(model)
    wd = 1e-2 if model_name == "convnext" else 1e-4
    emit_event(
        "TRAIN",
        "MODEL",
        f"Built '{model_name}' (BlurPool={effective_aa}, WD={wd}) -> Params: {total_p:,} (Trainable: {train_p:,})",
    )

    eval_config = {
        "train_corpora": corpora,
        "img_size": (img_size, img_size),
        "jaffe_in_train": "JAFFE" in corpora,
        "use_grayscale": use_grayscale,
        "use_clahe": use_clahe,
    }
    shared_state = {
        "eval_loaders": None,
        "user_saved_early": False,
        "user_aborted": False,
    }

    # Label smoothing 0.10 + MixUp/CutMix suppresses cross-corpus logit overconfidence
    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=0.10)
    nan_guard = keras.callbacks.TerminateOnNaN()

    if model_name == "simple_cnn":
        total_epochs = ep1 + ep2
        phase_title = f"Full Training ({total_epochs} epochs)"
        print(f"PHASE_START:{phase_title}", flush=True)
        emit_event("TRAIN", "PHASE", f"Starting {phase_title}")

        logger = InteractiveTrainingLogger(
            model_stem=model_stem,
            staging_path=staging_path,
            phase_label="Train",
            total_epochs=total_epochs,
            total_batches=steps_per_epoch,
            batch_size=batch_size,
            eval_config=eval_config,
            shared_state=shared_state,
            log_every=log_every,
        )
        mc = keras.callbacks.ModelCheckpoint(
            staging_path,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
        )
        lr_schedule = _make_warmup_cosine(1e-3, total_epochs, steps_per_epoch, warmup_epochs=2)
        model.compile(
            optimizer=keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=wd, clipnorm=1.0),
            loss=loss_fn,
            metrics=["accuracy"],
        )
        model.fit(
            train_loader,
            validation_data=val_loader,
            epochs=total_epochs,
            callbacks=[nan_guard, logger, mc],
            verbose=0,
        )
    else:
        best_val_acc = None

        if ep1 > 0 and not shared_state["user_saved_early"] and not shared_state["user_aborted"]:
            phase_title = f"Phase 1 - Frozen Backbone ({ep1} epochs)"
            print(f"PHASE_START:{phase_title}", flush=True)
            freeze_backbone(base)
            total_p, train_p = _count_params(model)
            emit_event(
                "TRAIN",
                "PHASE",
                f"Starting {phase_title} | Trainable params: {train_p:,} / {total_p:,}",
            )

            logger_p1 = InteractiveTrainingLogger(
                model_stem=model_stem,
                staging_path=staging_path,
                phase_label="P1",
                total_epochs=ep1,
                total_batches=steps_per_epoch,
                batch_size=batch_size,
                eval_config=eval_config,
                shared_state=shared_state,
                log_every=log_every,
            )
            mc_p1 = keras.callbacks.ModelCheckpoint(
                staging_path,
                monitor="val_accuracy",
                save_best_only=True,
                save_weights_only=False,
            )
            model.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=1e-3, weight_decay=wd, clipnorm=1.0),
                loss=loss_fn,
                metrics=["accuracy"],
            )
            model.fit(
                train_loader,
                validation_data=val_loader,
                epochs=ep1,
                callbacks=[nan_guard, logger_p1, mc_p1],
                verbose=0,
            )
            best_val_acc = logger_p1.best_val_acc
            if not shared_state["user_aborted"] and not os.path.exists(staging_path):
                model.save(staging_path)

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if ep2 > 0 and not shared_state["user_saved_early"] and not shared_state["user_aborted"]:
            phase_title = f"Phase 2 - Full Fine-Tune ({ep2} epochs)"
            print(f"PHASE_START:{phase_title}", flush=True)
            unfreeze_backbone(model_name, base)
            total_p, train_p = _count_params(model)
            peak_lr = 5e-5 if model_name in ("convnext", "vggface2") else 3e-5
            emit_event(
                "TRAIN",
                "PHASE",
                f"Starting {phase_title} | Unfrozen params: {train_p:,} / {total_p:,} | Peak LR={peak_lr}, WD={wd}",
            )

            logger_p2 = InteractiveTrainingLogger(
                model_stem=model_stem,
                staging_path=staging_path,
                phase_label="P2",
                total_epochs=ep2,
                total_batches=steps_per_epoch,
                batch_size=batch_size,
                eval_config=eval_config,
                shared_state=shared_state,
                initial_best_val=best_val_acc,
                log_every=log_every,
            )

            lr_schedule = _make_warmup_cosine(peak_lr, ep2, steps_per_epoch, warmup_epochs=2)
            model.compile(
                optimizer=keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=wd, clipnorm=1.0),
                loss=loss_fn,
                metrics=["accuracy"],
            )
            mc_p2 = keras.callbacks.ModelCheckpoint(
                staging_path,
                monitor="val_accuracy",
                save_best_only=True,
                save_weights_only=False,
                initial_value_threshold=best_val_acc,
            )
            model.fit(
                train_loader,
                validation_data=val_loader,
                epochs=ep2,
                callbacks=[nan_guard, logger_p2, mc_p2],
                verbose=0,
            )

    aborted = shared_state["user_aborted"]
    if not aborted and not os.path.exists(staging_path):
        model.save(staging_path)

    del model, base, train_loader, val_loader
    shared_state.clear()
    keras.backend.clear_session()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if aborted:
        if os.path.exists(staging_path):
            os.remove(staging_path)
        emit_event("TRAIN", "WARN", f"Job {model_stem} aborted by user.", {"status": "ABORTED"})
        sys.exit(2)

    final_path = _finalize_into_date_folder(staging_path, base_save_dir, model_stem)
    emit_event(
        "TRAIN",
        "CKPT",
        f"Training complete -> moved to finish-date folder: {final_path}",
        {"status": "TRAINING COMPLETE"},
    )
    print(f"FINAL_SAVED_PATH:{final_path}", flush=True)
    print("TRAINING_COMPLETE", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Train FER model on single or combined corpora.")
    parser.add_argument("--datasets", required=True, help="Comma-separated corpora, e.g. 'RAF-DB' or 'RAF-DB,FER-2013'")
    parser.add_argument(
        "--model",
        required=True,
        choices=["vggface2", "convnext", "resnet50", "resnet152", "densenet", "resnext", "simple_cnn"],
    )
    parser.add_argument("--antialiased", action="store_true", help="Enable Adobe BlurPool anti-aliased downsampling")
    parser.add_argument("--force-grayscale", action="store_true", help="Force 3-ch Grayscale even on solo RAF-DB")
    parser.add_argument("--clahe", action="store_true", help="Apply CLAHE contrast normalization")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ep1", type=int, default=5)
    parser.add_argument("--ep2", type=int, default=25)
    parser.add_argument("--drop1", type=float, default=0.50)
    parser.add_argument("--drop2", type=float, default=0.30)
    parser.add_argument("--stem", required=True, help="Model filename stem (without .keras)")
    parser.add_argument("--save-dir", default="saved_models")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        train_job(
            datasets=args.datasets,
            model_name=args.model,
            antialiased=args.antialiased,
            force_grayscale=args.force_grayscale,
            use_clahe=args.clahe,
            img_size=args.img_size,
            batch_size=args.batch_size,
            ep1=args.ep1,
            ep2=args.ep2,
            drop1=args.drop1,
            drop2=args.drop2,
            model_stem=args.stem,
            base_save_dir=args.save_dir,
            num_workers=args.num_workers,
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        emit_event("TRAIN", "ERROR", f"Fatal training error: {e}", {"status": "ERROR"})
        print(f"FATAL_ERROR:{e}", flush=True)
        sys.exit(1)