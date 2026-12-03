import os

os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import keras
from keras import layers, models, ops

try:
    import antialiased_cnns
    HAS_ANTIALIASED = True
except ImportError:
    antialiased_cnns = None
    HAS_ANTIALIASED = False

try:
    from facenet_pytorch import InceptionResnetV1
    HAS_FACENET = True
except ImportError:
    InceptionResnetV1 = None
    HAS_FACENET = False


def get_amp_policy() -> str:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return "mixed_bfloat16"
    return "mixed_float16"


AMP_POLICY = get_amp_policy()
keras.mixed_precision.set_global_policy(AMP_POLICY)


# ---------------------------------------------------------------------------
# GPU 3-View TTA + Post-Hoc Prior Adjustment + Reversible AdaBN Helpers
# ---------------------------------------------------------------------------
def predict_with_tta(model, x_cuda: torch.Tensor) -> np.ndarray:
    """
    3-view Test-Time Augmentation directly on GPU (B, H, W, 3):
      1. Original  2. Horizontal Flip  3. 92% Center Crop resized to (H, W)
    """
    def _forward_np(batch_x):
        preds = model(batch_x, training=False)
        try:
            return ops.convert_to_numpy(ops.cast(preds, "float32"))
        except Exception:
            return preds.detach().float().cpu().numpy()

    p1 = _forward_np(x_cuda)
    p2 = _forward_np(torch.flip(x_cuda, dims=[2]))

    h, w = x_cuda.shape[1], x_cuda.shape[2]
    mh = max(1, int(round(h * 0.04)))
    mw = max(1, int(round(w * 0.04)))
    x_crop = x_cuda[:, mh:h - mh, mw:w - mw, :].permute(0, 3, 1, 2)
    x_crop = F.interpolate(x_crop, size=(h, w), mode="bilinear", align_corners=False)
    x_crop = x_crop.permute(0, 2, 3, 1).contiguous()
    p3 = _forward_np(x_crop)

    return (p1 + p2 + p3) / 3.0


def apply_prior_adjustment(probs: np.ndarray, train_priors: np.ndarray, tau: float = 0.5) -> np.ndarray:
    """
    Post-hoc logit adjustment: log(p) - tau * log(pi_train), re-normalized via softmax.
    Removes source-corpus class-frequency bias when testing on balanced corpora like JAFFE.
    """
    if tau <= 0.0 or train_priors is None:
        return probs
    eps = 1e-7
    p_clip = np.clip(probs.astype(np.float64), eps, 1.0)
    pi_clip = np.clip(train_priors.astype(np.float64), eps, 1.0)
    adj_logits = np.log(p_clip) - float(tau) * np.log(pi_clip)[None, :]
    adj_logits -= np.max(adj_logits, axis=-1, keepdims=True)
    exp_l = np.exp(adj_logits)
    return exp_l / np.sum(exp_l, axis=-1, keepdims=True)


def _iter_torch_wrappers(model):
    for layer in model.layers:
        if isinstance(layer, TorchBackboneWrapper):
            yield layer


def _iter_keras_bn_layers(layer_or_model):
    if isinstance(layer_or_model, keras.layers.BatchNormalization):
        yield layer_or_model
    elif hasattr(layer_or_model, "layers"):
        for sub in layer_or_model.layers:
            yield from _iter_keras_bn_layers(sub)


def snapshot_bn_state(model) -> dict:
    """Saves all PyTorch and Keras BatchNorm running statistics so AdaBN can be reverted cleanly."""
    torch_state = []
    for wrapper in _iter_torch_wrappers(model):
        for m in wrapper.module.modules():
            if isinstance(m, nn.BatchNorm2d):
                torch_state.append((
                    m,
                    m.running_mean.detach().cpu().clone(),
                    m.running_var.detach().cpu().clone(),
                    m.num_batches_tracked.detach().cpu().clone(),
                    m.momentum,
                ))

    keras_state = []
    for bn in _iter_keras_bn_layers(model):
        keras_state.append((bn, [w.copy() for w in bn.get_weights()], bn.momentum))

    return {"torch": torch_state, "keras": keras_state}


def restore_bn_state(model, state: dict):
    for wrapper in _iter_torch_wrappers(model):
        wrapper.adabn_mode = False
    for m, mean, var, nbt, mom in state.get("torch", []):
        m.running_mean.copy_(mean.to(m.running_mean.device))
        m.running_var.copy_(var.to(m.running_var.device))
        m.num_batches_tracked.copy_(nbt.to(m.num_batches_tracked.device))
        m.momentum = mom
        m.eval()

    for bn, weights, mom in state.get("keras", []):
        bn.set_weights(weights)
        bn.momentum = mom


def adapt_batchnorm_on_loader(model, loader, device) -> bool:
    """
    Transductive AdaBN: updates ONLY BatchNorm running mean/variance on unlabeled target images
    (Dropout & data augmentations remain strictly OFF). Returns True if any BN layer was adapted.
    """
    wrappers = list(_iter_torch_wrappers(model))
    if wrappers:
        # PyTorch wrapped backbones (vggface2, resnext, antialiased CNNs)
        for wrapper in wrappers:
            wrapper.adabn_mode = True
            for m in wrapper.module.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.reset_running_stats()
                    m.momentum = None  # Exact cumulative moving average over target domain
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(device, non_blocking=True)
                _ = model(x, training=False)
        for wrapper in wrappers:
            wrapper.adabn_mode = False
            wrapper.module.eval()
        return True

    # Native Keras backbones (ResNet50, ResNet152, DenseNet121) — adapt inner backbone BN only
    nested_base = None
    for layer in model.layers:
        if isinstance(layer, keras.Model) and any(
            isinstance(sub, keras.layers.BatchNormalization) for sub in layer.layers
        ):
            nested_base = layer
            break

    if nested_base is None:
        # ConvNeXt (LayerNorm only) or simple_cnn without nested base
        return False

    # Build a clean preprocessing sub-model up to nested_base input (with training=False)
    pre_input = model.input
    pre_tensor = nested_base.input if hasattr(nested_base, "input") else None
    pre_model = None
    try:
        # Locate the inbound tensor feeding nested_base inside the Functional graph
        inbound = nested_base._inbound_nodes[0].input_tensors[0]
        pre_model = keras.Model(pre_input, inbound)
    except Exception:
        pre_model = None

    if pre_model is None:
        return False

    for bn in _iter_keras_bn_layers(nested_base):
        bn.momentum = 0.80

    with torch.no_grad():
        for _ in range(2):
            for x, _ in loader:
                x = x.to(device, non_blocking=True)
                pre_x = pre_model(x, training=False)
                _ = nested_base(pre_x, training=True)

    return True


# ---------------------------------------------------------------------------
# Native Keras 3 Anti-Aliased BlurPool2D Layer (for simple_cnn)
# ---------------------------------------------------------------------------
@keras.saving.register_keras_serializable(package="Custom")
class BlurPool2D(layers.Layer):
    def __init__(self, filt_size: int = 4, stride: int = 2, **kwargs):
        super().__init__(**kwargs)
        self.filt_size = int(filt_size)
        self.stride = int(stride)
        self._kernel = None

    def build(self, input_shape):
        channels = int(input_shape[-1])
        if self.filt_size == 2:
            a = np.array([1.0, 1.0], dtype=np.float32)
        elif self.filt_size == 3:
            a = np.array([1.0, 2.0, 1.0], dtype=np.float32)
        elif self.filt_size == 4:
            a = np.array([1.0, 3.0, 3.0, 1.0], dtype=np.float32)
        else:
            a = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32)

        filt_2d = np.outer(a, a)
        filt_2d = filt_2d / np.sum(filt_2d)
        kernel_np = np.repeat(filt_2d[:, :, None, None], channels, axis=2)
        self._kernel = self.add_weight(
            name="blur_kernel",
            shape=kernel_np.shape,
            dtype="float32",
            initializer=keras.initializers.Constant(kernel_np),
            trainable=False,
        )
        super().build(input_shape)

    def call(self, inputs):
        kernel = ops.cast(self._kernel, inputs.dtype)
        return ops.depthwise_conv(
            inputs,
            kernel,
            strides=(self.stride, self.stride),
            padding="same",
        )

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"filt_size": self.filt_size, "stride": self.stride})
        return cfg


# ---------------------------------------------------------------------------
# PyTorch Backbone Factory (ResNeXt, Adobe Antialiased-CNNs, VGGFace2)
# ---------------------------------------------------------------------------
def _build_torch_feature_extractor(arch_name: str, antialiased: bool, pretrained: bool):
    if arch_name == "vggface2":
        if not HAS_FACENET:
            raise ImportError(
                "facenet-pytorch is not installed. Run: pip install facenet-pytorch --no-deps"
            )
        raw = InceptionResnetV1(pretrained="vggface2" if pretrained else None, classify=False)
        trunk_layers = []
        for name, module in raw.named_children():
            if name == "avgpool_1a":
                break
            trunk_layers.append(module)
        out_ch = int(raw.last_linear.in_features)  # 1792
        return nn.Sequential(*trunk_layers), out_ch

    if antialiased:
        if not HAS_ANTIALIASED:
            raise ImportError(
                "Adobe 'antialiased-cnns' is not installed. Run: pip install antialiased-cnns"
            )

        def _load_aa(aa_fn, tv_fn, tv_weights):
            if not pretrained:
                return aa_fn(pretrained=False)
            try:
                return aa_fn(pretrained=True)
            except Exception:
                aa_m = aa_fn(pretrained=False)
                tv_m = tv_fn(weights=tv_weights)
                antialiased_cnns.copy_params_buffers(tv_m, aa_m)
                return aa_m

        if arch_name == "resnet50":
            raw = _load_aa(
                antialiased_cnns.resnet50,
                tv_models.resnet50,
                tv_models.ResNet50_Weights.IMAGENET1K_V1,
            )
            return nn.Sequential(*list(raw.children())[:-2]), 2048

        if arch_name == "resnet152":
            raw = _load_aa(
                antialiased_cnns.resnet152,
                tv_models.resnet152,
                tv_models.ResNet152_Weights.IMAGENET1K_V1,
            )
            return nn.Sequential(*list(raw.children())[:-2]), 2048

        if arch_name == "resnext":
            raw = _load_aa(
                antialiased_cnns.resnext50_32x4d,
                tv_models.resnext50_32x4d,
                tv_models.ResNeXt50_32X4D_Weights.IMAGENET1K_V1,
            )
            return nn.Sequential(*list(raw.children())[:-2]), 2048

        if arch_name == "densenet":
            raw = _load_aa(
                antialiased_cnns.densenet121,
                tv_models.densenet121,
                tv_models.DenseNet121_Weights.IMAGENET1K_V1,
            )
            return nn.Sequential(raw.features, nn.ReLU(inplace=False)), 1024

    if arch_name == "resnext":
        weights = tv_models.ResNeXt50_32X4D_Weights.IMAGENET1K_V1 if pretrained else None
        raw = tv_models.resnext50_32x4d(weights=weights)
        return nn.Sequential(*list(raw.children())[:-2]), 2048

    raise ValueError(f"Unsupported PyTorch backbone combination: {arch_name} (antialiased={antialiased})")


@keras.saving.register_keras_serializable(package="Custom")
class TorchBackboneWrapper(layers.TorchModuleWrapper):
    def __init__(
        self,
        module=None,
        arch_name: str = "resnext",
        antialiased: bool = False,
        out_channels: int = 2048,
        **kwargs,
    ):
        self.arch_name = arch_name
        self.antialiased = bool(antialiased)
        self.out_channels = int(out_channels)
        self.adabn_mode = False
        if module is None:
            module, self.out_channels = _build_torch_feature_extractor(
                arch_name=self.arch_name,
                antialiased=self.antialiased,
                pretrained=False,
            )
        super().__init__(module, **kwargs)

    def compute_output_shape(self, input_shape=None, *args, **kwargs):
        batch = input_shape[0] if input_shape is not None else None
        return (batch, self.out_channels, None, None)

    def call(self, inputs, training=None, **kwargs):
        if self.adabn_mode:
            self.module.eval()
            for m in self.module.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.train()
        elif training is False or not self.trainable:
            self.module.eval()
        else:
            self.module.train()
            for m in self.module.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()

        x = inputs
        orig_dtype = x.dtype

        if x.is_cuda:
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                if x.dtype != torch.float32:
                    x = x.to(torch.float32)
                out = super().call(x, training=training, **kwargs)
                if isinstance(out, torch.Tensor) and out.dtype != orig_dtype:
                    out = out.to(orig_dtype)
                return out
        else:
            if x.dtype != torch.float32:
                x = x.to(torch.float32)
            out = super().call(x, training=training, **kwargs)
            if isinstance(out, torch.Tensor) and out.dtype != orig_dtype:
                out = out.to(orig_dtype)
            return out

    def get_config(self):
        cfg = layers.Layer.get_config(self)
        cfg.update({
            "arch_name": self.arch_name,
            "antialiased": self.antialiased,
            "out_channels": self.out_channels,
        })
        return cfg

    @classmethod
    def from_config(cls, config):
        return cls(**config)


ResNeXtWrapper = TorchBackboneWrapper


# ---------------------------------------------------------------------------
# Freeze / Unfreeze Helpers
# ---------------------------------------------------------------------------
def freeze_backbone(base_model):
    if base_model is None:
        return
    base_model.trainable = False
    if hasattr(base_model, "module"):
        for param in base_model.module.parameters():
            param.requires_grad = False


def unfreeze_backbone(model_name: str, base_model):
    if base_model is None:
        return

    base_model.trainable = True
    if hasattr(base_model, "module"):
        bn_param_ids = set()
        for mod in base_model.module.modules():
            if isinstance(mod, nn.BatchNorm2d):
                for p in mod.parameters():
                    bn_param_ids.add(id(p))
        for param in base_model.module.parameters():
            param.requires_grad = id(param) not in bn_param_ids
    else:
        for layer in base_model.layers:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False


# ---------------------------------------------------------------------------
# Model Builders
# ---------------------------------------------------------------------------
def _classification_head(x, num_classes: int, drop1: float = 0.5, drop2: float = 0.3, use_layer_norm: bool = False):
    avg_pool = layers.GlobalAveragePooling2D()(x)
    max_pool = layers.GlobalMaxPooling2D()(x)
    x = layers.Concatenate()([avg_pool, max_pool])
    x = layers.LayerNormalization()(x) if use_layer_norm else layers.BatchNormalization()(x)
    if drop1 > 0.0:
        x = layers.Dropout(drop1)(x)
    x = layers.Dense(256, activation="relu")(x)
    if drop2 > 0.0:
        x = layers.Dropout(drop2)(x)
    return layers.Dense(num_classes, activation="softmax", dtype="float32")(x)


def build_simple_cnn(num_classes=7, img_size=(224, 224), antialiased=False, drop1=0.5, drop2=0.3):
    inputs = layers.Input(shape=(img_size[0], img_size[1], 3))
    x = layers.RandomTranslation(height_factor=0.08, width_factor=0.08)(inputs)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.06)(x)
    x = layers.RandomZoom(0.08)(x)
    x = layers.Rescaling(1.0 / 255.0)(x)

    conv_drops = [min(0.4, drop2 * 0.67), min(0.45, drop2 * 0.83), min(0.5, drop2)]
    for filters, c_drop in zip([32, 64, 128], conv_drops):
        x = layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        if antialiased:
            x = layers.MaxPooling2D(pool_size=2, strides=1, padding="same")(x)
            x = BlurPool2D(filt_size=4, stride=2)(x)
        else:
            x = layers.MaxPooling2D(2, 2)(x)
        if c_drop > 0.0:
            x = layers.Dropout(c_drop)(x)

    avg_pool = layers.GlobalAveragePooling2D()(x)
    max_pool = layers.GlobalMaxPooling2D()(x)
    x = layers.Concatenate()([avg_pool, max_pool])

    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    if drop1 > 0.0:
        x = layers.Dropout(drop1)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

    suffix = "_aa" if antialiased else ""
    model = models.Model(inputs, outputs, name=f"simple_cnn{suffix}")
    return model, None


def _build_torch_wrapped_model(
    arch_name: str,
    num_classes=7,
    img_size=(224, 224),
    pretrained=True,
    antialiased=False,
    drop1=0.5,
    drop2=0.3,
):
    inputs = layers.Input(shape=(img_size[0], img_size[1], 3))
    x = layers.RandomTranslation(height_factor=0.08, width_factor=0.08)(inputs)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.08)(x)

    if arch_name == "vggface2":
        x = layers.Rescaling(1.0 / 128.0, offset=-127.5 / 128.0)(x)
    else:
        x = layers.Rescaling(1.0 / 255.0)(x)
        x = layers.Normalization(
            mean=[0.485, 0.456, 0.406],
            variance=[0.229 ** 2, 0.224 ** 2, 0.225 ** 2],
        )(x)

    torch_backbone, out_channels = _build_torch_feature_extractor(
        arch_name=arch_name,
        antialiased=antialiased,
        pretrained=pretrained,
    )

    x = layers.Permute((3, 1, 2))(x)
    base = TorchBackboneWrapper(
        module=torch_backbone,
        arch_name=arch_name,
        antialiased=antialiased,
        out_channels=out_channels,
    )
    x = base(x)
    x = layers.Permute((2, 3, 1))(x)

    outputs = _classification_head(x, num_classes, drop1=drop1, drop2=drop2, use_layer_norm=False)
    suffix = "_aa" if antialiased else ""
    model = models.Model(inputs, outputs, name=f"{arch_name}{suffix}_fer")
    return model, base


def build_resnet(model_name, num_classes=7, img_size=(224, 224), pretrained=True, antialiased=False, drop1=0.5, drop2=0.3):
    if antialiased:
        return _build_torch_wrapped_model(
            arch_name=model_name,
            num_classes=num_classes,
            img_size=img_size,
            pretrained=pretrained,
            antialiased=True,
            drop1=drop1,
            drop2=drop2,
        )

    inputs = layers.Input(shape=(img_size[0], img_size[1], 3))
    x = layers.RandomTranslation(height_factor=0.08, width_factor=0.08)(inputs)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.08)(x)
    x = keras.applications.resnet.preprocess_input(x)

    weights = "imagenet" if pretrained else None
    if model_name == "resnet50":
        base = keras.applications.ResNet50(
            weights=weights, include_top=False, input_shape=(img_size[0], img_size[1], 3)
        )
    elif model_name == "resnet152":
        base = keras.applications.ResNet152(
            weights=weights, include_top=False, input_shape=(img_size[0], img_size[1], 3)
        )
    else:
        raise ValueError(f"Unsupported ResNet variant: {model_name}")

    x = base(x)
    outputs = _classification_head(x, num_classes, drop1=drop1, drop2=drop2, use_layer_norm=False)
    model = models.Model(inputs, outputs, name=f"{model_name}_fer")
    return model, base


def build_densenet(num_classes=7, img_size=(224, 224), pretrained=True, antialiased=False, drop1=0.5, drop2=0.3):
    if antialiased:
        return _build_torch_wrapped_model(
            arch_name="densenet",
            num_classes=num_classes,
            img_size=img_size,
            pretrained=pretrained,
            antialiased=True,
            drop1=drop1,
            drop2=drop2,
        )

    inputs = layers.Input(shape=(img_size[0], img_size[1], 3))
    x = layers.RandomTranslation(height_factor=0.08, width_factor=0.08)(inputs)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.08)(x)
    x = keras.applications.densenet.preprocess_input(x)

    weights = "imagenet" if pretrained else None
    base = keras.applications.DenseNet121(
        weights=weights, include_top=False, input_shape=(img_size[0], img_size[1], 3)
    )

    x = base(x)
    outputs = _classification_head(x, num_classes, drop1=drop1, drop2=drop2, use_layer_norm=False)
    model = models.Model(inputs, outputs, name="densenet_fer")
    return model, base


def build_resnext(num_classes=7, img_size=(224, 224), pretrained=True, antialiased=False, drop1=0.5, drop2=0.3):
    return _build_torch_wrapped_model(
        arch_name="resnext",
        num_classes=num_classes,
        img_size=img_size,
        pretrained=pretrained,
        antialiased=antialiased,
        drop1=drop1,
        drop2=drop2,
    )


def build_vggface2(num_classes=7, img_size=(224, 224), pretrained=True, drop1=0.5, drop2=0.3):
    return _build_torch_wrapped_model(
        arch_name="vggface2",
        num_classes=num_classes,
        img_size=img_size,
        pretrained=pretrained,
        antialiased=False,
        drop1=drop1,
        drop2=drop2,
    )


def build_convnext(num_classes=7, img_size=(224, 224), pretrained=True, drop1=0.5, drop2=0.3):
    inputs = layers.Input(shape=(img_size[0], img_size[1], 3))
    x = layers.RandomTranslation(height_factor=0.08, width_factor=0.08)(inputs)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.05)(x)
    x = layers.RandomZoom(0.08)(x)

    weights = "imagenet" if pretrained else None
    base = keras.applications.ConvNeXtTiny(
        weights=weights,
        include_top=False,
        input_shape=(img_size[0], img_size[1], 3),
    )

    x = base(x)
    outputs = _classification_head(x, num_classes, drop1=drop1, drop2=drop2, use_layer_norm=True)
    model = models.Model(inputs, outputs, name="convnext_fer")
    return model, base


def build_model(
    model_name: str,
    num_classes=7,
    img_size=(224, 224),
    pretrained=True,
    antialiased=False,
    drop1=0.5,
    drop2=0.3,
):
    if model_name == "simple_cnn":
        return build_simple_cnn(
            num_classes=num_classes,
            img_size=img_size,
            antialiased=antialiased,
            drop1=drop1,
            drop2=drop2,
        )
    if model_name in ("resnet50", "resnet152"):
        return build_resnet(
            model_name,
            num_classes=num_classes,
            img_size=img_size,
            pretrained=pretrained,
            antialiased=antialiased,
            drop1=drop1,
            drop2=drop2,
        )
    if model_name == "densenet":
        return build_densenet(
            num_classes=num_classes,
            img_size=img_size,
            pretrained=pretrained,
            antialiased=antialiased,
            drop1=drop1,
            drop2=drop2,
        )
    if model_name == "resnext":
        return build_resnext(
            num_classes=num_classes,
            img_size=img_size,
            pretrained=pretrained,
            antialiased=antialiased,
            drop1=drop1,
            drop2=drop2,
        )
    if model_name == "vggface2":
        return build_vggface2(
            num_classes=num_classes,
            img_size=img_size,
            pretrained=pretrained,
            drop1=drop1,
            drop2=drop2,
        )
    if model_name == "convnext":
        return build_convnext(
            num_classes=num_classes,
            img_size=img_size,
            pretrained=pretrained,
            drop1=drop1,
            drop2=drop2,
        )
    raise ValueError(f"Unknown model architecture: {model_name}")