import os
import re
import math
import random
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import kagglehub

from logger_utils import emit_event

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from facenet_pytorch import MTCNN
    HAS_MTCNN = True
except ImportError:
    MTCNN = None
    HAS_MTCNN = False


# ---------------------------------------------------------------------------
# Canonical 7-Class Schema & Corpus Metadata
# ---------------------------------------------------------------------------
CLASS_NAMES = [
    "anger",      # 0
    "disgust",    # 1
    "fear",       # 2
    "happiness",  # 3
    "neutral",    # 4
    "sadness",    # 5
    "surprise",   # 6
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

ALL_CORPORA = ["RAF-DB", "FER-2013", "JAFFE"]
GRAYSCALE_CORPORA = {"FER-2013", "JAFFE"}

CORPUS_SHORT_TAGS = {
    "RAF-DB": "raf",
    "FER-2013": "fer",
    "JAFFE": "jaffe",
}
TAG_TO_CORPUS = {v: k for k, v in CORPUS_SHORT_TAGS.items()}

RAFDB_SLUG = "shuvoalok/raf-db-dataset"
FER2013_SLUG = "msambare/fer2013"
JAFFE_SLUGS = [
    "mohamedaliabdeldaym/dataset-jaffe",
    "shuvoalok/jaffe-facial-expression-dataset",
    "kasikrit/jaffe-facial-expression-dataset",
]

RAFDB_NUMERIC_MAP = {
    "1": "surprise",
    "2": "fear",
    "3": "disgust",
    "4": "happiness",
    "5": "sadness",
    "6": "anger",
    "7": "neutral",
}

EMOTION_ALIASES = {
    "anger": "anger", "angry": "anger", "an": "anger",
    "disgust": "disgust", "disgusted": "disgust", "di": "disgust",
    "fear": "fear", "fearful": "fear", "fe": "fear",
    "happiness": "happiness", "happy": "happiness", "ha": "happiness",
    "neutral": "neutral", "ne": "neutral",
    "sadness": "sadness", "sad": "sadness", "sa": "sadness",
    "surprise": "surprise", "surprised": "surprise", "su": "surprise",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
JAFFE_CODE_RE = re.compile(r"(?:^|[._-])(AN|DI|FE|HA|NE|SA|SU)\d*", re.IGNORECASE)

JAFFE_CACHE_DIR = Path("data") / "cache_jaffe_mtcnn_v1"
JAFFE_PREVIEW_PATH = Path("results") / "jaffe_crop_preview.png"

_FACE_CASCADE = None
_MTCNN_DETECTOR = None
_PRIOR_CACHE = {}
_RESAMPLE_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR
_RESAMPLE_BICUBIC = getattr(Image, "Resampling", Image).BICUBIC


def normalize_corpus_list(corpora) -> list[str]:
    if isinstance(corpora, str):
        raw_items = re.split(r"[,+]", corpora)
    else:
        raw_items = list(corpora)

    normalized = set()
    for item in raw_items:
        key = item.strip()
        if not key:
            continue
        low = key.lower()
        if low in TAG_TO_CORPUS:
            normalized.add(TAG_TO_CORPUS[low])
        elif low in ("raf-db", "rafdb"):
            normalized.add("RAF-DB")
        elif low in ("fer-2013", "fer2013"):
            normalized.add("FER-2013")
        elif low == "jaffe":
            normalized.add("JAFFE")
        else:
            raise ValueError(f"Unknown corpus identifier: '{item}'")

    ordered = [c for c in ALL_CORPORA if c in normalized]
    if not ordered:
        raise ValueError("At least one training dataset must be selected.")
    return ordered


def requires_grayscale(corpora, force_grayscale: bool = False) -> bool:
    """
    Returns True if force_grayscale is checked OR if any grayscale corpus (FER-2013, JAFFE)
    is part of the training selection. Solo RAF-DB stays RGB unless force_grayscale=True.
    """
    if force_grayscale:
        return True
    selected = normalize_corpus_list(corpora)
    return any(c in GRAYSCALE_CORPORA for c in selected)


def corpora_to_tag(corpora) -> str:
    ordered = normalize_corpus_list(corpora)
    return "+".join(CORPUS_SHORT_TAGS[c] for c in ordered)


def corpora_to_label(corpora) -> str:
    ordered = normalize_corpus_list(corpora)
    return " + ".join(ordered)


# ---------------------------------------------------------------------------
# MTCNN 5-Point Eye-Aligned Face Cropper (Cached to Disk for JAFFE)
# ---------------------------------------------------------------------------
def _get_face_cascade():
    global _FACE_CASCADE
    if _FACE_CASCADE is None and cv2 is not None:
        xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(xml_path):
            _FACE_CASCADE = cv2.CascadeClassifier(xml_path)
    return _FACE_CASCADE


def _get_mtcnn():
    global _MTCNN_DETECTOR
    if _MTCNN_DETECTOR is None and HAS_MTCNN:
        # Run MTCNN on CPU to leave 100% of GPU VRAM free for training/eval
        _MTCNN_DETECTOR = MTCNN(keep_all=True, device="cpu")
    return _MTCNN_DETECTOR


def _haar_or_center_crop(img: Image.Image) -> Image.Image:
    w, h = img.size
    if min(w, h) <= 128:
        return img

    cascade = _get_face_cascade()
    if cascade is not None:
        gray_arr = np.array(img.convert("L"), dtype=np.uint8)
        faces = cascade.detectMultiScale(
            gray_arr, scaleFactor=1.08, minNeighbors=4, minSize=(int(w * 0.25), int(h * 0.25))
        )
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            trim_x = int(fw * 0.04)
            top_shift = int(fh * 0.03)
            bot_pad = int(fh * 0.04)
            x1 = max(0, x + trim_x)
            y1 = max(0, y + top_shift)
            x2 = min(w, x + fw - trim_x)
            y2 = min(h, y + fh + bot_pad)
            if (x2 - x1) > 32 and (y2 - y1) > 32:
                return img.crop((x1, y1, x2, y2))

    return img.crop((int(w * 0.24), int(h * 0.27), int(w * 0.76), int(h * 0.84)))


def align_and_crop_face_mtcnn(img: Image.Image) -> Image.Image:
    """
    Uses MTCNN 5-point landmarks (left eye, right eye, nose, mouth corners) to rotate
    the face horizontally and crop tightly to match RAF-DB aligned framing.
    """
    w, h = img.size
    if min(w, h) <= 128:
        return img

    detector = _get_mtcnn()
    if detector is None:
        return _haar_or_center_crop(img)

    rgb = img.convert("RGB")
    try:
        boxes, probs, landmarks = detector.detect(rgb, landmarks=True)
    except Exception:
        return _haar_or_center_crop(img)

    if boxes is None or landmarks is None or len(boxes) == 0:
        return _haar_or_center_crop(img)

    # Select largest / most confident face
    best_idx = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
    lm = landmarks[best_idx]  # (5, 2): [left_eye, right_eye, nose, left_mouth, right_mouth]
    left_eye, right_eye = lm[0], lm[1]
    left_mouth, right_mouth = lm[3], lm[4]

    dx = float(right_eye[0] - left_eye[0])
    dy = float(right_eye[1] - left_eye[1])
    eye_dist = math.hypot(dx, dy)
    if eye_dist < 8.0:
        return _haar_or_center_crop(img)

    angle_deg = math.degrees(math.atan2(dy, dx))
    eye_cx = float((left_eye[0] + right_eye[0]) * 0.5)
    eye_cy = float((left_eye[1] + right_eye[1]) * 0.5)

    # Rotate counter-clockwise by angle_deg around eye center to level eyes horizontally
    aligned = rgb.rotate(
        angle_deg,
        resample=_RESAMPLE_BICUBIC,
        center=(eye_cx, eye_cy),
    )

    # Rotate mouth midpoint by the same transform to measure exact eye-to-mouth height
    mouth_cx = float((left_mouth[0] + right_mouth[0]) * 0.5)
    mouth_cy = float((left_mouth[1] + right_mouth[1]) * 0.5)
    rad = math.radians(-angle_deg)
    rx = math.cos(rad) * (mouth_cx - eye_cx) - math.sin(rad) * (mouth_cy - eye_cy)
    ry = math.sin(rad) * (mouth_cx - eye_cx) + math.cos(rad) * (mouth_cy - eye_cy)
    em_dist = max(eye_dist * 0.85, abs(ry))

    # RAF-DB aligned geometry: eyes sit ~38% down, mouth ~77% down, width ~2.35x eye_dist
    side = max(eye_dist * 2.35, em_dist * 2.45)
    half_w = side * 0.50
    x1 = int(round(eye_cx - half_w))
    x2 = int(round(eye_cx + half_w))
    y1 = int(round(eye_cy - side * 0.38))
    y2 = int(round(eye_cy + side * 0.62))

    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)

    if (x2 - x1) < 32 or (y2 - y1) < 32:
        return _haar_or_center_crop(img)

    return aligned.crop((x1, y1, x2, y2))


def _save_jaffe_preview_grid(cached_samples):
    """Saves a 3x3 visual sanity-check grid of aligned JAFFE faces to results/jaffe_crop_preview.png."""
    if JAFFE_PREVIEW_PATH.exists() or len(cached_samples) < 9:
        return
    try:
        JAFFE_PREVIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
        step = max(1, len(cached_samples) // 9)
        chosen = cached_samples[::step][:9]
        tile = 160
        canvas = Image.new("RGB", (tile * 3, tile * 3), (20, 20, 20))
        for i, (p, _, _) in enumerate(chosen):
            with Image.open(p) as im:
                patch = im.convert("RGB").resize((tile, tile), resample=_RESAMPLE_BILINEAR)
            r, c = divmod(i, 3)
            canvas.paste(patch, (c * tile, r * tile))
        canvas.save(JAFFE_PREVIEW_PATH)
        emit_event("DATA", "DATA", f"Saved MTCNN JAFFE alignment preview grid -> {JAFFE_PREVIEW_PATH}")
    except Exception:
        pass


def _prepare_cached_jaffe_samples(raw_samples):
    """
    Runs MTCNN 5-point eye alignment once per JAFFE image and caches PNGs to
    data/cache_jaffe_mtcnn_v1/ so evaluation and training stay instant.
    """
    JAFFE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = []
    newly_aligned = 0

    for idx, (orig_path, label_idx, corpus) in enumerate(raw_samples):
        src = Path(orig_path)
        cache_name = f"{idx:04d}_{CLASS_NAMES[label_idx]}_{src.stem}.png"
        dst = JAFFE_CACHE_DIR / cache_name
        if not dst.exists():
            with Image.open(src) as img:
                cropped = align_and_crop_face_mtcnn(img)
                cropped.save(dst)
            newly_aligned += 1
        cached.append((str(dst), label_idx, corpus))

    if newly_aligned > 0:
        method = "MTCNN 5-point eye alignment" if HAS_MTCNN else "Haar/center crop fallback"
        emit_event("DATA", "DATA", f"Aligned & cached {newly_aligned} JAFFE faces via {method} -> {JAFFE_CACHE_DIR}")

    _save_jaffe_preview_grid(cached)
    return cached


# ---------------------------------------------------------------------------
# CLAHE Contrast Normalization
# ---------------------------------------------------------------------------
def apply_clahe_pil(img: Image.Image, is_gray: bool) -> Image.Image:
    """Applies local contrast normalization (CLAHE) to equalize studio vs in-the-wild lighting."""
    if cv2 is None:
        return ImageOps.autocontrast(img, cutoff=1)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    if is_gray:
        arr = np.asarray(img, dtype=np.uint8)
        eq = clahe.apply(arr)
        return Image.fromarray(eq, mode="L")

    rgb = np.asarray(img, dtype=np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    rgb_eq = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb_eq, mode="RGB")


# ---------------------------------------------------------------------------
# Directory & File Discovery Helpers
# ---------------------------------------------------------------------------
def _find_split_dir(root: Path, split_name: str) -> Path:
    candidates = [p for p in root.rglob(split_name) if p.is_dir()]
    for cand in candidates:
        subdirs = [d for d in cand.iterdir() if d.is_dir()]
        if len(subdirs) >= 5:
            return cand
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"Could not find '{split_name}' directory inside: {root}")


def _resolve_folder_label(folder_name: str, numeric_map=None):
    key = folder_name.strip().lower()
    if key in EMOTION_ALIASES:
        return CLASS_TO_IDX[EMOTION_ALIASES[key]]
    if numeric_map and key in numeric_map:
        return CLASS_TO_IDX[numeric_map[key]]
    return None


def _collect_folder_samples(split_dir: Path, corpus_name: str, numeric_map=None):
    samples = []
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        label_idx = _resolve_folder_label(class_dir.name, numeric_map=numeric_map)
        if label_idx is None:
            continue
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                samples.append((str(img_path), label_idx, corpus_name))
    if not samples:
        raise RuntimeError(f"No valid labeled images found in {split_dir} for {corpus_name}")
    return samples


def _collect_jaffe_samples(root: Path):
    samples = []
    for img_path in sorted(root.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
            continue

        label_idx = _resolve_folder_label(img_path.parent.name)
        if label_idx is None:
            match = JAFFE_CODE_RE.search(img_path.stem)
            if match:
                code = match.group(1).lower()
                if code in EMOTION_ALIASES:
                    label_idx = CLASS_TO_IDX[EMOTION_ALIASES[code]]

        if label_idx is not None:
            samples.append((str(img_path), label_idx, "JAFFE"))

    if not samples:
        raise RuntimeError(f"No valid JAFFE images could be parsed inside: {root}")
    return _prepare_cached_jaffe_samples(samples)


def download_rafdb() -> tuple[Path, Path]:
    emit_event("DATA", "DATA", f"Fetching RAF-DB ({RAFDB_SLUG}) via KaggleHub...", {"status": "FETCHING RAF-DB"})
    raw_path = Path(kagglehub.dataset_download(RAFDB_SLUG))
    return _find_split_dir(raw_path, "train"), _find_split_dir(raw_path, "test")


def download_fer2013() -> tuple[Path, Path]:
    emit_event("DATA", "DATA", f"Fetching FER-2013 ({FER2013_SLUG}) via KaggleHub...", {"status": "FETCHING FER-2013"})
    raw_path = Path(kagglehub.dataset_download(FER2013_SLUG))
    return _find_split_dir(raw_path, "train"), _find_split_dir(raw_path, "test")


def download_jaffe() -> Path:
    env_slug = os.environ.get("JAFFE_KAGGLE_SLUG")
    slugs = ([env_slug] if env_slug else []) + JAFFE_SLUGS
    errors = []

    for slug in slugs:
        try:
            emit_event("DATA", "DATA", f"Fetching JAFFE ({slug}) via KaggleHub...", {"status": "FETCHING JAFFE"})
            return Path(kagglehub.dataset_download(slug))
        except Exception as e:
            errors.append(f"{slug}: {e}")

    local_fallback = Path("data") / "jaffe"
    if local_fallback.exists():
        return local_fallback

    error_summary = "\n  ".join(errors)
    raise RuntimeError(
        "Failed to download JAFFE via KaggleHub.\n"
        f"Tried slugs:\n  {error_summary}\n"
        "Set JAFFE_KAGGLE_SLUG or place JAFFE images in ./data/jaffe."
    )


def get_train_class_priors(train_corpora, seed: int = 42) -> np.ndarray:
    """Computes normalized 7-class training frequencies pi_train for post-hoc logit adjustment."""
    selected = tuple(normalize_corpus_list(train_corpora))
    if selected in _PRIOR_CACHE:
        return _PRIOR_CACHE[selected]

    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    if "RAF-DB" in selected:
        raf_train_dir, _ = download_rafdb()
        for _, lbl, _ in _collect_folder_samples(raf_train_dir, "RAF-DB", numeric_map=RAFDB_NUMERIC_MAP):
            counts[lbl] += 1
    if "FER-2013" in selected:
        fer_train_dir, _ = download_fer2013()
        for _, lbl, _ in _collect_folder_samples(fer_train_dir, "FER-2013"):
            counts[lbl] += 1
    if "JAFFE" in selected:
        jaffe_root = download_jaffe()
        all_jaffe = _collect_jaffe_samples(jaffe_root)
        jaffe_train, _ = _stratified_split(all_jaffe, val_ratio=0.20, seed=seed)
        for _, lbl, _ in jaffe_train:
            counts[lbl] += 1

    priors = np.clip(counts, 1.0, None)
    priors = priors / priors.sum()
    _PRIOR_CACHE[selected] = priors
    return priors


# ---------------------------------------------------------------------------
# Domain-Bridge Augmentations + MixUp / CutMix
# ---------------------------------------------------------------------------
def _apply_domain_bridge_pil(img: Image.Image, target_wh: tuple[int, int], force_grayscale: bool) -> Image.Image:
    if not force_grayscale and random.random() < 0.35:
        img = img.convert("L").convert("RGB")

    if random.random() < 0.70:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.75, 1.25))
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.75, 1.25))

    if random.random() < 0.25:
        low_res = random.randint(40, 64)
        img = img.resize((low_res, low_res), resample=_RESAMPLE_BILINEAR)

    return img.resize(target_wh, resample=_RESAMPLE_BILINEAR)


def _apply_random_erasing(arr: np.ndarray, prob: float = 0.25) -> np.ndarray:
    if random.random() >= prob:
        return arr
    h, w, _ = arr.shape
    area = h * w
    target_area = random.uniform(0.03, 0.15) * area
    aspect = random.uniform(0.5, 2.0)
    eh = int(round(np.sqrt(target_area * aspect)))
    ew = int(round(np.sqrt(target_area / aspect)))
    if 0 < eh < h and 0 < ew < w:
        top = random.randint(0, h - eh)
        left = random.randint(0, w - ew)
        arr[top:top + eh, left:left + ew, :] = float(arr.mean())
    return arr


class EmotionDataset(Dataset):
    """Loads images as float32 tensors in [0.0, 255.0] with shape (H, W, 3)."""

    def __init__(
        self,
        samples,
        img_size=(224, 224),
        force_grayscale=False,
        use_clahe=False,
        is_train=False,
    ):
        self.samples = samples
        self.img_size = (int(img_size[0]), int(img_size[1]))  # (H, W)
        self.force_grayscale = bool(force_grayscale)
        self.use_clahe = bool(use_clahe)
        self.is_train = bool(is_train)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label_idx, _ = self.samples[idx]
        target_wh = (self.img_size[1], self.img_size[0])

        with Image.open(path) as img:
            if self.force_grayscale:
                gray = img.convert("L")
                if self.use_clahe:
                    gray = apply_clahe_pil(gray, is_gray=True)
                if self.is_train:
                    gray = _apply_domain_bridge_pil(gray, target_wh, force_grayscale=True)
                else:
                    gray = gray.resize(target_wh, resample=_RESAMPLE_BILINEAR)
                arr_2d = np.asarray(gray, dtype=np.float32)
                arr = np.repeat(arr_2d[:, :, None], 3, axis=2)
            else:
                rgb = img.convert("RGB")
                if self.use_clahe:
                    rgb = apply_clahe_pil(rgb, is_gray=False)
                if self.is_train:
                    rgb = _apply_domain_bridge_pil(rgb, target_wh, force_grayscale=False)
                else:
                    rgb = rgb.resize(target_wh, resample=_RESAMPLE_BILINEAR)
                arr = np.array(rgb, dtype=np.float32, copy=True)

        if self.is_train:
            arr = _apply_random_erasing(arr, prob=0.25)

        x = torch.from_numpy(arr)
        y = torch.zeros(NUM_CLASSES, dtype=torch.float32)
        y[label_idx] = 1.0
        return x, y


def mixup_cutmix_collate_fn(batch, mixup_alpha: float = 0.2, cutmix_alpha: float = 1.0, prob: float = 0.5):
    """Applies 50/50 MixUp or CutMix to soften logits and curb cross-corpus overconfidence."""
    xs, ys = zip(*batch)
    x = torch.stack(xs, dim=0)
    y = torch.stack(ys, dim=0)
    if x.size(0) <= 1 or random.random() >= prob:
        return x, y

    perm = torch.randperm(x.size(0))
    if random.random() < 0.5:
        # MixUp
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        x = lam * x + (1.0 - lam) * x[perm]
        y = lam * y + (1.0 - lam) * y[perm]
    else:
        # CutMix
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        _, h, w, _ = x.shape
        cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
        cut_h = int(h * cut_ratio)
        cut_w = int(w * cut_ratio)
        cy = random.randint(0, h - 1)
        cx = random.randint(0, w - 1)
        y1 = max(0, cy - cut_h // 2)
        y2 = min(h, cy + cut_h // 2)
        x1 = max(0, cx - cut_w // 2)
        x2 = min(w, cx + cut_w // 2)
        if y2 > y1 and x2 > x1:
            x = x.clone()
            x[:, y1:y2, x1:x2, :] = x[perm, y1:y2, x1:x2, :]
            eff_lam = 1.0 - ((y2 - y1) * (x2 - x1)) / float(h * w)
            y = eff_lam * y + (1.0 - eff_lam) * y[perm]

    return x, y


def _stratified_split(samples, val_ratio=0.10, seed=42):
    rng = np.random.default_rng(seed)
    strata = {}
    for item in samples:
        key = (item[2], item[1])
        strata.setdefault(key, []).append(item)

    primary_samples = []
    heldout_samples = []
    for key in sorted(strata.keys()):
        group = strata[key]
        indices = rng.permutation(len(group))
        n_held = max(1, int(round(len(group) * val_ratio)))
        held_idx = set(indices[:n_held].tolist())
        for i, item in enumerate(group):
            if i in held_idx:
                heldout_samples.append(item)
            else:
                primary_samples.append(item)

    return primary_samples, heldout_samples


def _build_balanced_sampler(samples, power: float = 0.75) -> WeightedRandomSampler:
    counts = Counter(label for _, label, _ in samples)
    total = float(len(samples))
    class_weight = {
        idx: (total / max(1.0, float(counts.get(idx, 1)))) ** power
        for idx in range(NUM_CLASSES)
    }
    sample_weights = [class_weight[label] for _, label, _ in samples]
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(samples),
        replacement=True,
    )


def get_train_val_loaders(
    train_corpora,
    batch_size=32,
    img_size=(224, 224),
    val_ratio=0.10,
    force_grayscale=False,
    use_clahe=False,
    num_workers=0,
    seed=42,
):
    selected = normalize_corpus_list(train_corpora)
    use_grayscale = requires_grayscale(selected, force_grayscale=force_grayscale)
    color_label = "3-ch Grayscale" if use_grayscale else "Native RGB + 35% RandGray"
    if use_clahe:
        color_label += " + CLAHE"

    pooled_samples = []
    breakdown_parts = []

    if "RAF-DB" in selected:
        raf_train_dir, _ = download_rafdb()
        raf_samples = _collect_folder_samples(raf_train_dir, "RAF-DB", numeric_map=RAFDB_NUMERIC_MAP)
        pooled_samples.extend(raf_samples)
        breakdown_parts.append(f"RAF-DB={len(raf_samples):,}")

    if "FER-2013" in selected:
        fer_train_dir, _ = download_fer2013()
        fer_samples = _collect_folder_samples(fer_train_dir, "FER-2013")
        pooled_samples.extend(fer_samples)
        breakdown_parts.append(f"FER-2013={len(fer_samples):,}")

    if "JAFFE" in selected:
        jaffe_root = download_jaffe()
        all_jaffe = _collect_jaffe_samples(jaffe_root)
        jaffe_train, _ = _stratified_split(all_jaffe, val_ratio=0.20, seed=seed)
        pooled_samples.extend(jaffe_train)
        breakdown_parts.append(f"JAFFE={len(jaffe_train):,}")

    train_samples, val_samples = _stratified_split(pooled_samples, val_ratio=val_ratio, seed=seed)
    sampler = _build_balanced_sampler(train_samples, power=0.75)

    emit_event(
        "DATA",
        "DATA",
        f"Loaded [{' + '.join(breakdown_parts)}] -> Train={len(train_samples):,} | Val={len(val_samples):,} "
        f"({color_label} {img_size[0]}x{img_size[1]} | Balanced Sampler + MixUp/CutMix)",
    )

    train_ds = EmotionDataset(
        train_samples,
        img_size=img_size,
        force_grayscale=use_grayscale,
        use_clahe=use_clahe,
        is_train=True,
    )
    val_ds = EmotionDataset(
        val_samples,
        img_size=img_size,
        force_grayscale=use_grayscale,
        use_clahe=use_clahe,
        is_train=False,
    )

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=mixup_cutmix_collate_fn,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    return train_loader, val_loader, CLASS_NAMES, NUM_CLASSES


def get_eval_loaders(
    batch_size=64,
    img_size=(224, 224),
    num_workers=0,
    jaffe_heldout_only=False,
    force_grayscale=False,
    use_clahe=False,
    seed=42,
):
    _, raf_test_dir = download_rafdb()
    _, fer_test_dir = download_fer2013()
    jaffe_root = download_jaffe()

    all_jaffe = _collect_jaffe_samples(jaffe_root)
    if jaffe_heldout_only:
        _, jaffe_eval_samples = _stratified_split(all_jaffe, val_ratio=0.20, seed=seed)
    else:
        jaffe_eval_samples = all_jaffe

    corpus_samples = {
        "RAF-DB": _collect_folder_samples(raf_test_dir, "RAF-DB", numeric_map=RAFDB_NUMERIC_MAP),
        "FER-2013": _collect_folder_samples(fer_test_dir, "FER-2013"),
        "JAFFE": jaffe_eval_samples,
    }

    pin = torch.cuda.is_available()
    loaders = {}
    for corpus_name, samples in corpus_samples.items():
        ds = EmotionDataset(
            samples,
            img_size=img_size,
            force_grayscale=force_grayscale,
            use_clahe=use_clahe,
            is_train=False,
        )
        loaders[corpus_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        )

    return loaders, CLASS_NAMES, NUM_CLASSES