import sys
import os
import subprocess
import json
import traceback
from pathlib import Path
import pandas as pd
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QComboBox, QSpinBox, QDoubleSpinBox, QCheckBox,
    QPushButton, QTableWidget, QTableWidgetItem, QHeaderView,
    QTextEdit, QGroupBox, QFrame
)
from PyQt6.QtCore import QThread, pyqtSignal, Qt

from dataset import corpora_to_tag, normalize_corpus_list, requires_grayscale
from logger_utils import init_log_session, emit_event, set_control_command


def _excepthook(exc_type, exc_value, exc_tb):
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.stderr.flush()


sys.excepthook = _excepthook


EXPECTED_CORPORA = {"RAF-DB", "FER-2013", "JAFFE"}
CSV_PATH = os.path.join("results", "model_comparison.csv")
ALL_MODELS = ["vggface2", "convnext", "resnet50", "resnet152", "resnext", "densenet", "simple_cnn"]
NON_AA_MODELS = {"convnext", "vggface2"}


def build_job_stem(job: dict) -> str:
    """
    New readable naming scheme:
      {arch}__{datasets}__{color}[_clahe]__{aa|std}__{img}px_bs{bs}_ep{ep1}-{ep2}_dr{d1}-{d2}
    """
    corpora = normalize_corpus_list(job.get("datasets", ["RAF-DB"]))
    ds_tag = corpora_to_tag(corpora)
    m_name = job["model"]
    use_gray = requires_grayscale(corpora, force_grayscale=bool(job.get("force_grayscale", False)))
    use_clahe = bool(job.get("clahe", False))
    prep_tag = ("gray" if use_gray else "rgb") + ("_clahe" if use_clahe else "")
    use_aa = bool(job.get("antialiased", False)) and (m_name not in NON_AA_MODELS)
    aa_tag = "aa" if use_aa else "std"
    img_size = int(job.get("img_size", 224))
    b_size = int(job["bs"])
    ep1 = int(job["ep1"])
    ep2 = int(job["ep2"])
    d1 = int(round(float(job.get("drop1", 0.50)) * 100))
    d2 = int(round(float(job.get("drop2", 0.30)) * 100))
    return f"{m_name}__{ds_tag}__{prep_tag}__{aa_tag}__{img_size}px_bs{b_size}_ep{ep1}-{ep2}_dr{d1:02d}-{d2:02d}"


def find_finished_checkpoint(stem: str, saved_dir: str = "saved_models") -> str | None:
    root = Path(saved_dir)
    if not root.exists():
        return None
    target = f"{stem}.keras"
    for p in root.rglob(target):
        if "_in_progress" not in p.parts:
            return str(p).replace("\\", "/")
    return None


def is_fully_evaluated(stem: str, csv_path: str = CSV_PATH) -> bool:
    if not os.path.exists(csv_path):
        return False
    try:
        df = pd.read_csv(csv_path)
        if not {"Model_ID", "Eval_Corpus"}.issubset(df.columns):
            return False
        done = set(df.loc[df["Model_ID"] == stem, "Eval_Corpus"].astype(str).tolist())
        return EXPECTED_CORPORA.issubset(done)
    except Exception:
        return False


class TrainingWorker(QThread):
    log_signal = pyqtSignal(str)
    paused_waiting_signal = pyqtSignal(bool)
    best_test_active_signal = pyqtSignal(bool)
    finished_signal = pyqtSignal()

    def __init__(self, job_queue):
        super().__init__()
        self.job_queue = list(job_queue)
        self.active_proc = None
        self.stop_requested = False

    def request_stop(self):
        self.stop_requested = True
        set_control_command("ABORT")
        if self.active_proc is not None and self.active_proc.poll() is None:
            try:
                self.active_proc.terminate()
            except Exception:
                pass

    def _utf8_env(self):
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        return env

    def _run_evaluation(self):
        self.active_proc = subprocess.Popen(
            [sys.executable, "evaluate.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=self._utf8_env(),
            bufsize=1,
        )
        for line in self.active_proc.stdout:
            line = line.rstrip()
            if line:
                self.log_signal.emit(f"  [EVAL] {line}")
        self.active_proc.wait()
        self.active_proc = None

    def run(self):
        try:
            os.makedirs("saved_models", exist_ok=True)
            os.makedirs("results", exist_ok=True)
            set_control_command("RUN")

            self.log_signal.emit("STARTING EXPERIMENT BATCH QUEUE (PyTorch Backend)")
            emit_event(
                "GUI",
                "INFO",
                f"Batch queue started ({len(self.job_queue)} job(s))",
                {"status": "BATCH RUNNING"},
            )

            for idx, job in enumerate(self.job_queue):
                if self.stop_requested:
                    self.log_signal.emit("[STOPPED] Queue cancelled by user.")
                    emit_event("GUI", "WARN", "Batch queue cancelled by user.", {"status": "STOPPED"})
                    break

                set_control_command("RUN")
                corpora = normalize_corpus_list(job.get("datasets", ["RAF-DB"]))
                ds_csv_arg = ",".join(corpora)
                m_name = job["model"]
                use_aa = bool(job.get("antialiased", False)) and (m_name not in NON_AA_MODELS)
                force_gray = bool(job.get("force_grayscale", False))
                use_clahe = bool(job.get("clahe", False))
                b_size = int(job["bs"])
                ep1 = int(job["ep1"])
                ep2 = int(job["ep2"])
                img_size = int(job.get("img_size", 224))
                drop1 = float(job.get("drop1", 0.50))
                drop2 = float(job.get("drop2", 0.30))

                stem = build_job_stem(job)
                existing_ckpt = find_finished_checkpoint(stem)
                evaluated = is_fully_evaluated(stem)

                if existing_ckpt and evaluated:
                    msg = f"[SKIP] {stem} already trained ({existing_ckpt}) and cross-corpus evaluated."
                    self.log_signal.emit(msg)
                    emit_event("GUI", "INFO", msg)
                    continue

                if existing_ckpt and not evaluated:
                    msg = f"[EVALUATE] {stem} already trained ({existing_ckpt}); running cross-corpus evaluation..."
                    self.log_signal.emit(msg)
                    emit_event("GUI", "EVAL", msg)
                    self._run_evaluation()
                    continue

                job_header = f"[Job {idx + 1}/{len(self.job_queue)}] Training {stem}"
                self.log_signal.emit(f"\n{job_header}")
                emit_event(
                    "GUI",
                    "PHASE",
                    job_header,
                    {"status": f"JOB {idx + 1}/{len(self.job_queue)}", "model": stem},
                )

                cmd = [
                    sys.executable, "train.py",
                    "--datasets", ds_csv_arg,
                    "--model", str(m_name),
                    "--img-size", str(img_size),
                    "--batch-size", str(b_size),
                    "--ep1", str(ep1),
                    "--ep2", str(ep2),
                    "--drop1", f"{drop1:.2f}",
                    "--drop2", f"{drop2:.2f}",
                    "--stem", stem,
                    "--save-dir", "saved_models",
                    "--num-workers", "0",
                ]
                if use_aa:
                    cmd.append("--antialiased")
                if force_gray:
                    cmd.append("--force-grayscale")
                if use_clahe:
                    cmd.append("--clahe")

                self.active_proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=self._utf8_env(),
                    bufsize=1,
                )

                for raw_line in self.active_proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith("DEVICE:"):
                        self.log_signal.emit(f"  [GPU] {line.split(':', 1)[1]}")
                    elif line.startswith("DATA_READY:"):
                        self.log_signal.emit(f"  [DATA] {line.split(':', 1)[1]}")
                    elif line.startswith("PHASE_START:"):
                        self.log_signal.emit(f"  --- {line.split(':', 1)[1]} ---")
                    elif line.startswith("STATUS_MSG:"):
                        self.log_signal.emit(f"  [INFO] {line.split(':', 1)[1]}")
                    elif line.startswith("BATCH_LOG:"):
                        self.log_signal.emit(f"  [STEP] {line.split(':', 1)[1]}")
                    elif line.startswith("CKPT_SAVED:"):
                        self.log_signal.emit(f"  [CKPT] {line.split(':', 1)[1]}")
                    elif line.startswith("FINAL_SAVED_PATH:"):
                        self.log_signal.emit(f"  [SAVED] {line.split(':', 1)[1]}")
                    elif line.startswith("BEST_TEST_START:"):
                        _, info = line.split(":", 1)
                        self.best_test_active_signal.emit(True)
                        self.log_signal.emit("\n  ============================================================")
                        self.log_signal.emit(f"  [BEST WEIGHTS TEST] Halted training to test saved best weights ({info})...")
                    elif line.startswith("BEST_TEST_RESULT:"):
                        _, payload = line.split(":", 1)
                        corpus, domain, acc_s, f1_s, loss_s = payload.split(",")
                        self.log_signal.emit(
                            f"    -> {corpus:<8} ({domain:<12}) | "
                            f"Acc: {float(acc_s):6.2f}% | Macro-F1: {float(f1_s):6.2f}% | Loss: {loss_s}"
                        )
                    elif line.startswith("BEST_TEST_DONE:"):
                        self.log_signal.emit("  ============================================================")
                        self.log_signal.emit(f"  [RESUMED] {line.split(':', 1)[1]}\n")
                        self.best_test_active_signal.emit(False)
                    elif line.startswith("BEST_TEST_SKIPPED:"):
                        self.log_signal.emit(f"  [WARN] {line.split(':', 1)[1]}")
                        self.best_test_active_signal.emit(False)
                    elif line.startswith("PAUSED_EVAL_START:"):
                        _, info = line.split(":", 1)
                        self.log_signal.emit("\n  ============================================================")
                        self.log_signal.emit(f"  [PAUSED TEST] Evaluating live model ({info})...")
                    elif line.startswith("PAUSED_EVAL_RESULT:"):
                        _, payload = line.split(":", 1)
                        corpus, domain, acc_s, f1_s, loss_s = payload.split(",")
                        self.log_signal.emit(
                            f"    -> {corpus:<8} ({domain:<12}) | "
                            f"Acc: {float(acc_s):6.2f}% | Macro-F1: {float(f1_s):6.2f}% | Loss: {loss_s}"
                        )
                    elif line.startswith("PAUSED_WAITING:"):
                        self.log_signal.emit("  ============================================================")
                        self.log_signal.emit(f"  [ACTION NEEDED] {line.split(':', 1)[1]}\n")
                        self.paused_waiting_signal.emit(True)
                    elif line.startswith("PAUSED_RESUMED:"):
                        self.paused_waiting_signal.emit(False)
                        self.log_signal.emit(f"  [RESUMED] {line.split(':', 1)[1]}")
                    elif line.startswith("PAUSED_SAVED:"):
                        self.paused_waiting_signal.emit(False)
                        self.log_signal.emit(f"  [SAVED] {line.split(':', 1)[1]}")
                    elif line.startswith("EPOCH_END:"):
                        _, data = line.split(":", 1)
                        phase, ep, loss, acc, val_loss, val_acc = data.split(",")
                        self.log_signal.emit(
                            f"  -> [{phase}] Ep {int(ep):02d}: "
                            f"loss={loss}, acc={acc} | val_loss={val_loss}, val_acc={val_acc}"
                        )
                    elif line == "TRAINING_COMPLETE":
                        pass
                    elif line.startswith("FATAL_ERROR:"):
                        self.log_signal.emit(f"  [ERROR] {line.split(':', 1)[1]}")
                    elif "WARNING" in line or "UserWarning" in line or "data_adapters.get_data_adapter" in line:
                        pass
                    else:
                        self.log_signal.emit(f"  [LOG] {line}")

                rc = self.active_proc.wait()
                self.active_proc = None
                self.paused_waiting_signal.emit(False)
                self.best_test_active_signal.emit(False)

                if self.stop_requested or rc == 2:
                    self.log_signal.emit(f"[STOPPED] {stem} terminated by user.")
                    emit_event("GUI", "WARN", f"Job {stem} stopped by user.", {"status": "STOPPED"})
                    break

                if rc == 0:
                    self.log_signal.emit(f"Running official cross-corpus evaluation (TTA + PriorAdj + AdaBN) for {stem}...")
                    self._run_evaluation()
                else:
                    err_msg = f"[FAILED] Job {stem} exited with code {rc}. Evaluation skipped."
                    self.log_signal.emit(err_msg)
                    emit_event("GUI", "ERROR", err_msg, {"status": "JOB FAILED"})

            if not self.stop_requested:
                self.log_signal.emit("\nALL TRAINING & CROSS-CORPUS EVALUATION JOBS COMPLETE")
                emit_event(
                    "GUI",
                    "EPOCH",
                    "All training & cross-corpus evaluation jobs complete!",
                    {"status": "ALL JOBS COMPLETE"},
                )
        except Exception:
            err_msg = traceback.format_exc()
            print(err_msg, file=sys.stderr, flush=True)
            self.log_signal.emit(f"\n[WORKER EXCEPTION]\n{err_msg}")
            emit_event("GUI", "ERROR", err_msg, {"status": "WORKER EXCEPTION"})
        finally:
            self.active_proc = None
            set_control_command("RUN")
            self.paused_waiting_signal.emit(False)
            self.best_test_active_signal.emit(False)
            self.finished_signal.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Emotion Recognition Experiment Control Panel (Single & Cross-Corpus | PyTorch)")
        self.resize(1240, 790)
        self.job_queue = []
        self.monitor_proc = None
        self.worker = None

        init_log_session(reset=True)
        emit_event("GUI", "INFO", "Control Panel initialized.", {"status": "IDLE // Ready"})

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(18)

        left_panel = QVBoxLayout()

        control_group = QGroupBox("Experiment Configuration")
        form_layout = QVBoxLayout()
        form_layout.setSpacing(9)
        form_layout.setContentsMargins(14, 22, 14, 14)

        form_layout.addWidget(QLabel("Training Dataset(s) (Select 1 or Combine):"))
        ds_row = QHBoxLayout()
        self.cb_raf = QCheckBox("RAF-DB")
        self.cb_raf.setChecked(True)
        self.cb_fer = QCheckBox("FER-2013")
        self.cb_jaffe = QCheckBox("JAFFE")
        ds_row.addWidget(self.cb_raf)
        ds_row.addWidget(self.cb_fer)
        ds_row.addWidget(self.cb_jaffe)
        form_layout.addLayout(ds_row)

        self.model_combo = QComboBox()
        self.model_combo.addItems(ALL_MODELS)
        form_layout.addWidget(QLabel("Model Architecture:"))
        form_layout.addWidget(self.model_combo)

        # Preprocessing & Architecture Toggles
        self.force_gray_cb = QCheckBox("Force Grayscale (even on solo RAF-DB)")
        self.force_gray_cb.setToolTip(
            "Automatically enabled whenever FER-2013 or JAFFE is selected; check this to train solo RAF-DB in pure Grayscale."
        )
        form_layout.addWidget(self.force_gray_cb)

        self.clahe_cb = QCheckBox("CLAHE Local Contrast Normalization")
        self.clahe_cb.setChecked(True)
        self.clahe_cb.setToolTip(
            "Applies CLAHE luminance equalization to bridge flat studio lighting (JAFFE) and in-the-wild shadows (RAF-DB/FER-2013)."
        )
        form_layout.addWidget(self.clahe_cb)

        self.aa_checkbox = QCheckBox("Adobe Antialiased Conv (BlurPool)")
        self.aa_checkbox.setToolTip(
            "Replaces strided downsampling with low-pass BlurPool filters (auto-skipped for ConvNeXt & VGGFace2)."
        )
        form_layout.addWidget(self.aa_checkbox)

        size_bs_row = QHBoxLayout()
        col_img = QVBoxLayout()
        col_img.addWidget(QLabel("Image Size:"))
        self.img_size_combo = QComboBox()
        self.img_size_combo.addItems(["112", "224"])
        self.img_size_combo.setCurrentText("224")
        col_img.addWidget(self.img_size_combo)

        col_bs = QVBoxLayout()
        col_bs.addWidget(QLabel("Batch Size:"))
        self.bs_spin = QSpinBox()
        self.bs_spin.setRange(4, 256)
        self.bs_spin.setValue(32)
        col_bs.addWidget(self.bs_spin)

        size_bs_row.addLayout(col_img)
        size_bs_row.addLayout(col_bs)
        form_layout.addLayout(size_bs_row)

        ep_row = QHBoxLayout()
        col_ep1 = QVBoxLayout()
        col_ep1.addWidget(QLabel("Phase 1 Ep (Frozen):"))
        self.ep1_spin = QSpinBox()
        self.ep1_spin.setRange(0, 100)
        self.ep1_spin.setValue(5)
        col_ep1.addWidget(self.ep1_spin)

        col_ep2 = QVBoxLayout()
        col_ep2.addWidget(QLabel("Phase 2 Ep (Fine-Tune):"))
        self.ep2_spin = QSpinBox()
        self.ep2_spin.setRange(0, 200)
        self.ep2_spin.setValue(25)
        col_ep2.addWidget(self.ep2_spin)

        ep_row.addLayout(col_ep1)
        ep_row.addLayout(col_ep2)
        form_layout.addLayout(ep_row)

        drop_row = QHBoxLayout()
        col_d1 = QVBoxLayout()
        col_d1.addWidget(QLabel("Head Dropout 1:"))
        self.drop1_spin = QDoubleSpinBox()
        self.drop1_spin.setRange(0.0, 0.85)
        self.drop1_spin.setSingleStep(0.05)
        self.drop1_spin.setDecimals(2)
        self.drop1_spin.setValue(0.50)
        col_d1.addWidget(self.drop1_spin)

        col_d2 = QVBoxLayout()
        col_d2.addWidget(QLabel("Head Dropout 2:"))
        self.drop2_spin = QDoubleSpinBox()
        self.drop2_spin.setRange(0.0, 0.85)
        self.drop2_spin.setSingleStep(0.05)
        self.drop2_spin.setDecimals(2)
        self.drop2_spin.setValue(0.30)
        col_d2.addWidget(self.drop2_spin)

        drop_row.addLayout(col_d1)
        drop_row.addLayout(col_d2)
        form_layout.addLayout(drop_row)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        form_layout.addWidget(line)

        self.add_btn = QPushButton("Add Single Model to Queue")
        self.add_btn.setObjectName("actionBtn")
        self.add_btn.clicked.connect(self.add_to_queue)
        form_layout.addWidget(self.add_btn)

        self.batch_add_btn = QPushButton("Generate Batch (All 7 Models)")
        self.batch_add_btn.setObjectName("actionBtn")
        self.batch_add_btn.clicked.connect(self.add_batch_to_queue)
        form_layout.addWidget(self.batch_add_btn)

        queue_controls_layout = QHBoxLayout()
        self.save_btn = QPushButton("Save Queue")
        self.save_btn.setObjectName("toolBtn")
        self.save_btn.clicked.connect(self.save_queue)
        queue_controls_layout.addWidget(self.save_btn)

        self.load_btn = QPushButton("Load Queue")
        self.load_btn.setObjectName("toolBtn")
        self.load_btn.clicked.connect(self.load_queue)
        queue_controls_layout.addWidget(self.load_btn)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setObjectName("toolBtn")
        self.clear_btn.clicked.connect(self.clear_queue)
        queue_controls_layout.addWidget(self.clear_btn)
        form_layout.addLayout(queue_controls_layout)

        self.monitor_btn = QPushButton("Open Live Telemetry Window")
        self.monitor_btn.setObjectName("toolBtn")
        self.monitor_btn.clicked.connect(self.launch_live_monitor)
        form_layout.addWidget(self.monitor_btn)

        control_group.setLayout(form_layout)
        left_panel.addWidget(control_group)
        left_panel.addStretch()

        right_panel = QVBoxLayout()
        right_panel.setSpacing(10)

        self.queue_table = QTableWidget(0, 8)
        self.queue_table.setHorizontalHeaderLabels(
            ["Model", "Dataset(s)", "Mode", "BlurPool", "Size", "Batch", "Ep1/Ep2", "Dropout"]
        )
        self.queue_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.queue_table.setShowGrid(False)
        self.queue_table.setAlternatingRowColors(True)
        self.queue_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        right_panel.addWidget(QLabel("Pending Experiment Jobs (Saved to saved_models/<DD_Month>/ on Finish):"))
        right_panel.addWidget(self.queue_table)

        self.console = QTextEdit()
        self.console.setReadOnly(True)
        right_panel.addWidget(QLabel("Console Output:"))
        right_panel.addWidget(self.console)

        # Row 1: Start | Test Best Weights | Pause & Test | Stop
        run_row = QHBoxLayout()
        self.start_btn = QPushButton("START BATCH RUN")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.setMinimumHeight(42)
        self.start_btn.clicked.connect(self.start_training)
        run_row.addWidget(self.start_btn, 3)

        self.test_best_btn = QPushButton("TEST BEST WEIGHTS")
        self.test_best_btn.setObjectName("bestBtn")
        self.test_best_btn.setMinimumHeight(42)
        self.test_best_btn.setEnabled(False)
        self.test_best_btn.clicked.connect(self.test_best_weights)
        run_row.addWidget(self.test_best_btn, 2)

        self.pause_test_btn = QPushButton("PAUSE && TEST")
        self.pause_test_btn.setObjectName("pauseBtn")
        self.pause_test_btn.setMinimumHeight(42)
        self.pause_test_btn.setEnabled(False)
        self.pause_test_btn.clicked.connect(self.pause_and_test)
        run_row.addWidget(self.pause_test_btn, 2)

        self.stop_btn = QPushButton("STOP")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setMinimumHeight(42)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_training)
        run_row.addWidget(self.stop_btn, 1)
        right_panel.addLayout(run_row)

        # Row 2: Interactive Pause Decision Row
        decision_row = QHBoxLayout()
        self.save_finish_btn = QPushButton("SATISFACTORY -> SAVE && FINISH MODEL")
        self.save_finish_btn.setObjectName("acceptBtn")
        self.save_finish_btn.setMinimumHeight(38)
        self.save_finish_btn.setEnabled(False)
        self.save_finish_btn.clicked.connect(self.accept_and_save_paused)
        decision_row.addWidget(self.save_finish_btn, 1)

        self.continue_btn = QPushButton("NOT YET -> CONTINUE TRAINING")
        self.continue_btn.setObjectName("resumeBtn")
        self.continue_btn.setMinimumHeight(38)
        self.continue_btn.setEnabled(False)
        self.continue_btn.clicked.connect(self.continue_paused_training)
        decision_row.addWidget(self.continue_btn, 1)
        right_panel.addLayout(decision_row)

        layout.addLayout(left_panel, 2)
        layout.addLayout(right_panel, 4)

        self.apply_dark_theme()
        self.launch_live_monitor()

    def _get_selected_datasets(self) -> list[str]:
        selected = []
        if self.cb_raf.isChecked():
            selected.append("RAF-DB")
        if self.cb_fer.isChecked():
            selected.append("FER-2013")
        if self.cb_jaffe.isChecked():
            selected.append("JAFFE")
        return selected

    def launch_live_monitor(self):
        if self.monitor_proc is not None and self.monitor_proc.poll() is None:
            self.log_message("Live Telemetry Monitor window is already running.")
            return

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        creation_flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0

        try:
            self.monitor_proc = subprocess.Popen(
                [sys.executable, "live_monitor.py"],
                creationflags=creation_flags,
                env=env,
            )
            self.log_message("Launched Live Telemetry & Log Monitor in a separate window.")
        except Exception as e:
            self.log_message(f"Could not launch Live Monitor window: {e}")

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_stop()
        if self.monitor_proc is not None and self.monitor_proc.poll() is None:
            try:
                self.monitor_proc.terminate()
            except Exception:
                pass
        super().closeEvent(event)

    def apply_dark_theme(self):
        dark_stylesheet = """
            QWidget {
                background-color: #0f172a;
                color: #f8fafc;
                font-family: 'Segoe UI', system-ui, sans-serif;
                font-size: 10pt;
            }
            QGroupBox {
                border: 1px solid #334155;
                border-radius: 8px;
                margin-top: 15px;
                font-weight: 600;
                font-size: 11pt;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #94a3b8;
            }
            QLabel {
                font-weight: 500;
                color: #cbd5e1;
            }
            QCheckBox {
                spacing: 6px;
                color: #e2e8f0;
                font-weight: 500;
            }
            QPushButton {
                border: none;
                border-radius: 6px;
                padding: 9px;
                font-weight: 600;
                font-size: 10pt;
            }
            QPushButton:disabled {
                background-color: #1e293b;
                color: #475569;
            }
            QPushButton#actionBtn {
                background-color: #3b82f6;
                color: #ffffff;
            }
            QPushButton#actionBtn:hover {
                background-color: #2563eb;
            }
            QPushButton#toolBtn {
                background-color: #475569;
                color: #ffffff;
            }
            QPushButton#toolBtn:hover {
                background-color: #334155;
            }
            QPushButton#startBtn {
                background-color: #10b981;
                color: #ffffff;
                font-size: 10.5pt;
                font-weight: bold;
                letter-spacing: 0.5px;
            }
            QPushButton#startBtn:hover {
                background-color: #059669;
            }
            QPushButton#bestBtn {
                background-color: #0ea5e9;
                color: #0f172a;
                font-size: 9.5pt;
                font-weight: bold;
            }
            QPushButton#bestBtn:hover {
                background-color: #0284c7;
                color: #ffffff;
            }
            QPushButton#pauseBtn {
                background-color: #f59e0b;
                color: #0f172a;
                font-size: 9.5pt;
                font-weight: bold;
            }
            QPushButton#pauseBtn:hover {
                background-color: #d97706;
            }
            QPushButton#acceptBtn {
                background-color: #14b8a6;
                color: #0f172a;
                font-size: 10pt;
                font-weight: bold;
            }
            QPushButton#acceptBtn:hover {
                background-color: #0d9488;
                color: #ffffff;
            }
            QPushButton#resumeBtn {
                background-color: #6366f1;
                color: #ffffff;
                font-size: 10pt;
                font-weight: bold;
            }
            QPushButton#resumeBtn:hover {
                background-color: #4f46e5;
            }
            QPushButton#stopBtn {
                background-color: #ef4444;
                color: #ffffff;
                font-size: 10pt;
                font-weight: bold;
            }
            QPushButton#stopBtn:hover {
                background-color: #dc2626;
            }
            QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #1e293b;
                border: 1px solid #334155;
                padding: 7px;
                border-radius: 6px;
                color: #f8fafc;
            }
            QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {
                border: 1px solid #475569;
            }
            QComboBox::drop-down {
                border: none;
            }
            QTableWidget {
                background-color: #1e293b;
                alternate-background-color: #0f172a;
                border: 1px solid #334155;
                border-radius: 8px;
                outline: none;
            }
            QTableWidget::item:selected {
                background-color: #3b82f6;
                color: #ffffff;
            }
            QHeaderView::section {
                background-color: #0f172a;
                color: #94a3b8;
                padding: 8px;
                border: none;
                border-bottom: 1px solid #334155;
                font-weight: 600;
            }
            QTextEdit {
                background-color: #1e293b;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 10px;
                font-family: 'Consolas', monospace;
                font-size: 9pt;
            }
        """
        self.setStyleSheet(dark_stylesheet)

    def _append_table_row(self, job: dict):
        row = self.queue_table.rowCount()
        self.queue_table.insertRow(row)
        ds_display = "+".join(job["datasets"])
        use_gray = requires_grayscale(job["datasets"], force_grayscale=bool(job.get("force_grayscale", False)))
        mode_display = ("Gray" if use_gray else "RGB") + ("+CLAHE" if job.get("clahe", False) else "")
        use_aa = bool(job.get("antialiased", False)) and (job["model"] not in NON_AA_MODELS)
        aa_display = "BlurPool" if use_aa else ("N/A" if job["model"] in NON_AA_MODELS else "Std")
        values = [
            job["model"],
            ds_display,
            mode_display,
            aa_display,
            str(job["img_size"]),
            str(job["bs"]),
            f"{job['ep1']}/{job['ep2']}",
            f"{job['drop1']:.2f}/{job['drop2']:.2f}",
        ]
        for col, val in enumerate(values):
            item = QTableWidgetItem(val)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.queue_table.setItem(row, col, item)

    def clear_queue(self):
        self.job_queue.clear()
        self.queue_table.setRowCount(0)
        self.log_message("Cleared pending job queue.")

    def save_queue(self):
        with open("job_queue.json", "w") as f:
            json.dump(self.job_queue, f, indent=2)
        self.log_message("Queue saved to job_queue.json")
        emit_event("GUI", "INFO", f"Saved {len(self.job_queue)} job(s) to job_queue.json")

    def load_queue(self):
        if not os.path.exists("job_queue.json"):
            self.log_message("No saved queue found.")
            return

        with open("job_queue.json", "r") as f:
            saved_jobs = json.load(f)

        added = 0
        for job in saved_jobs:
            job.setdefault("datasets", ["RAF-DB"])
            job.setdefault("antialiased", False)
            job.setdefault("force_grayscale", False)
            job.setdefault("clahe", False)
            job.setdefault("img_size", 224)
            job.setdefault("drop1", 0.50)
            job.setdefault("drop2", 0.30)
            self.job_queue.append(job)
            self._append_table_row(job)
            added += 1

        self.log_message(f"Loaded {added} jobs from queue.")
        emit_event("GUI", "INFO", f"Loaded {added} job(s) from job_queue.json")

    def add_single_job(self, datasets, m_name, antialiased, force_gray, clahe, img_size, b_size, ep1, ep2, drop1, drop2):
        use_aa = bool(antialiased) and (m_name not in NON_AA_MODELS)
        job = {
            "datasets": list(datasets),
            "model": m_name,
            "antialiased": use_aa,
            "force_grayscale": bool(force_gray),
            "clahe": bool(clahe),
            "img_size": int(img_size),
            "bs": int(b_size),
            "ep1": int(ep1),
            "ep2": int(ep2),
            "drop1": round(float(drop1), 2),
            "drop2": round(float(drop2), 2),
        }
        stem = build_job_stem(job)
        existing_ckpt = find_finished_checkpoint(stem)

        if existing_ckpt and is_fully_evaluated(stem):
            self.log_message(f"[SKIPPED] {stem} already trained ({existing_ckpt}) and evaluated.")
            emit_event("GUI", "INFO", f"Skipped already-evaluated job: {stem}")
            return

        if int(img_size) == 224 and int(b_size) > 16 and m_name in ("resnet152", "densenet"):
            self.log_message(
                f"[VRAM TIP] {m_name} at 224x224 with batch_size={b_size} can exceed 8GB VRAM in Phase 2; "
                f"batch_size=16 is recommended on an RTX 3060 Ti."
            )

        self.job_queue.append(job)
        self._append_table_row(job)
        emit_event("GUI", "INFO", f"Queued job: {stem}")

    def _validate_and_collect_inputs(self):
        datasets = self._get_selected_datasets()
        if not datasets:
            self.log_message("[ERROR] Select at least one training dataset (RAF-DB, FER-2013, or JAFFE).")
            return None
        return (
            datasets,
            self.aa_checkbox.isChecked(),
            self.force_gray_cb.isChecked(),
            self.clahe_cb.isChecked(),
            self.img_size_combo.currentText(),
            self.bs_spin.value(),
            self.ep1_spin.value(),
            self.ep2_spin.value(),
            self.drop1_spin.value(),
            self.drop2_spin.value(),
        )

    def add_to_queue(self):
        params = self._validate_and_collect_inputs()
        if params is None:
            return
        datasets, aa, force_gray, clahe, img_size, b_size, ep1, ep2, drop1, drop2 = params
        self.add_single_job(
            datasets, self.model_combo.currentText(), aa, force_gray, clahe, img_size, b_size, ep1, ep2, drop1, drop2
        )

    def add_batch_to_queue(self):
        params = self._validate_and_collect_inputs()
        if params is None:
            return
        datasets, aa, force_gray, clahe, img_size, b_size, ep1, ep2, drop1, drop2 = params
        for m in ALL_MODELS:
            self.add_single_job(datasets, m, aa, force_gray, clahe, img_size, b_size, ep1, ep2, drop1, drop2)

    def log_message(self, msg):
        self.console.append(msg)
        scrollbar = self.console.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _set_controls_enabled(self, idle: bool):
        self.start_btn.setEnabled(idle)
        self.test_best_btn.setEnabled(not idle)
        self.test_best_btn.setText("TEST BEST WEIGHTS")
        self.pause_test_btn.setEnabled(not idle)
        self.pause_test_btn.setText("PAUSE && TEST")
        self.stop_btn.setEnabled(not idle)
        self.save_finish_btn.setEnabled(False)
        self.continue_btn.setEnabled(False)

        self.add_btn.setEnabled(idle)
        self.batch_add_btn.setEnabled(idle)
        self.save_btn.setEnabled(idle)
        self.load_btn.setEnabled(idle)
        self.clear_btn.setEnabled(idle)
        self.queue_table.setEnabled(idle)

    def on_best_test_active_changed(self, is_testing: bool):
        if is_testing:
            self.test_best_btn.setEnabled(False)
            self.test_best_btn.setText("TESTING BEST...")
            self.pause_test_btn.setEnabled(False)
        else:
            if self.worker is not None and self.worker.isRunning():
                self.test_best_btn.setEnabled(True)
                self.test_best_btn.setText("TEST BEST WEIGHTS")
                self.pause_test_btn.setEnabled(True)
                self.pause_test_btn.setText("PAUSE && TEST")

    def on_paused_waiting_changed(self, is_waiting: bool):
        self.save_finish_btn.setEnabled(is_waiting)
        self.continue_btn.setEnabled(is_waiting)
        if is_waiting:
            self.pause_test_btn.setEnabled(False)
            self.pause_test_btn.setText("PAUSED")
            self.test_best_btn.setEnabled(False)
        else:
            if self.worker is not None and self.worker.isRunning():
                self.pause_test_btn.setEnabled(True)
                self.pause_test_btn.setText("PAUSE && TEST")
                self.test_best_btn.setEnabled(True)
                self.test_best_btn.setText("TEST BEST WEIGHTS")

    def test_best_weights(self):
        if self.worker is None or not self.worker.isRunning():
            return
        self.test_best_btn.setEnabled(False)
        self.test_best_btn.setText("WAITING BATCH...")
        self.pause_test_btn.setEnabled(False)
        self.log_message("[BEST TEST] Requested cross-corpus test of saved best weights — finishing current batch...")
        emit_event("GUI", "INFO", "User requested Cross-Corpus Test of Best Saved Weights.")
        set_control_command("TEST_BEST")

    def pause_and_test(self):
        if self.worker is None or not self.worker.isRunning():
            return
        self.pause_test_btn.setEnabled(False)
        self.pause_test_btn.setText("PAUSING...")
        self.test_best_btn.setEnabled(False)
        self.log_message("[PAUSE] Pause & cross-corpus test requested — completing current batch...")
        emit_event("GUI", "WARN", "User requested Pause & Cross-Corpus Test.")
        set_control_command("PAUSE")

    def accept_and_save_paused(self):
        self.save_finish_btn.setEnabled(False)
        self.continue_btn.setEnabled(False)
        self.log_message("[DECISION] Accuracies accepted — saving checkpoint into finish-date folder...")
        set_control_command("SAVE_AND_FINISH")

    def continue_paused_training(self):
        self.save_finish_btn.setEnabled(False)
        self.continue_btn.setEnabled(False)
        self.log_message("[DECISION] Continuing training from paused state...")
        set_control_command("CONTINUE")

    def start_training(self):
        if not self.job_queue:
            self.log_message("Queue is empty.")
            return

        self._set_controls_enabled(False)
        self.worker = TrainingWorker(self.job_queue)
        self.worker.log_signal.connect(self.log_message)
        self.worker.paused_waiting_signal.connect(self.on_paused_waiting_changed)
        self.worker.best_test_active_signal.connect(self.on_best_test_active_changed)
        self.worker.finished_signal.connect(self.on_training_finished)
        self.worker.start()

    def stop_training(self):
        if self.worker is not None and self.worker.isRunning():
            self.log_message("Stopping active training process...")
            self.stop_btn.setEnabled(False)
            self.test_best_btn.setEnabled(False)
            self.pause_test_btn.setEnabled(False)
            self.save_finish_btn.setEnabled(False)
            self.continue_btn.setEnabled(False)
            self.worker.request_stop()

    def on_training_finished(self):
        self._set_controls_enabled(True)
        self.job_queue.clear()
        self.queue_table.setRowCount(0)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())