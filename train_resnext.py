import os
import gc
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

import torch
import torch.nn as nn
import torchvision.models as tv_models
import kagglehub
import keras
from keras import layers, models
import pandas as pd

keras.mixed_precision.set_global_policy("mixed_float16")
IMG_SIZE = (112, 112)

@keras.saving.register_keras_serializable(package="Custom")
class ResNeXtWrapper(layers.TorchModuleWrapper):
    def __init__(self, module=None, **kwargs):
        if module is None:
            torch_resnext = tv_models.resnext50_32x4d(weights=None)
            torch_resnext.fc = nn.Identity()
            module = torch_resnext
        super().__init__(module, **kwargs)

    def compute_output_shape(self, input_shape=None, *args, **kwargs):
        batch_size = input_shape[0] if input_shape is not None else None
        return (batch_size, 2048)

    def call(self, inputs, training=False):
        # Prevent PyTorch BatchNorm drift while backbone is frozen
        if not self.trainable:
            self.module.eval()
        else:
            self.module.train(training)

        # Align input dtype with PyTorch module weights (FP32)
        target_dtype = next(self.module.parameters()).dtype
        if isinstance(inputs, torch.Tensor) and inputs.dtype != target_dtype:
            inputs = inputs.to(target_dtype)

        out = self.module(inputs)

        # Return FP16 output to align with Keras mixed_float16 downstream layers
        if isinstance(out, torch.Tensor) and out.dtype != torch.float16:
            out = out.to(torch.float16)
        return out

    def get_config(self):
        return layers.Layer.get_config(self)

    @classmethod
    def from_config(cls, config):
        return cls(**config)

def main():
    print("Preparing data for ResNeXt...")
    raw_path = kagglehub.dataset_download("shuvoalok/raf-db-dataset")
    base = Path(raw_path)
    train_dir = str(list(base.rglob("train"))[0])
    test_dir = str(list(base.rglob("test"))[0])

    train_ds = keras.utils.image_dataset_from_directory(
        train_dir, image_size=IMG_SIZE, batch_size=64, label_mode="categorical", shuffle=True
    )
    test_ds = keras.utils.image_dataset_from_directory(
        test_dir, image_size=IMG_SIZE, batch_size=64, label_mode="categorical", shuffle=False
    )
    num_classes = len(train_ds.class_names)


    torch_resnext = tv_models.resnext50_32x4d(weights=tv_models.ResNeXt50_32X4D_Weights.IMAGENET1K_V1)
    torch_resnext.fc = nn.Identity()
    if torch.cuda.is_available():
        torch_resnext = torch_resnext.cuda()


    inputs = layers.Input(shape=(112, 112, 3))
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.08)(x)
    x = layers.Rescaling(1.0 / 255.0)(x)
    x = layers.Normalization(mean=[0.485, 0.456, 0.406], variance=[0.229**2, 0.224**2, 0.225**2])(x)
    x = layers.Permute((3, 1, 2))(x)


    base_module = ResNeXtWrapper(torch_resnext)
    x = base_module(x)

    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

    model = models.Model(inputs, outputs, name="resnext_fer")


    base_module.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    print("\n[Phase 1] Training ResNeXt Head (5 epochs)...")
    model.fit(train_ds, validation_data=test_ds, epochs=5)


    base_module.trainable = True
    model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7)
    ]
    print("\n[Phase 2] Fine-tuning ResNeXt Backbone...")
    model.fit(train_ds, validation_data=test_ds, epochs=12, callbacks=callbacks)


    print("\n--> Evaluating live model on test set...")
    test_loss, test_acc = model.evaluate(test_ds, verbose=1)
    acc_percent = round(test_acc * 100, 2)
    loss_val = round(float(test_loss), 4)
    print(f"\n[+] Verified In-Memory Test Accuracy: {acc_percent}% | Loss: {loss_val}")


    os.makedirs("saved_models", exist_ok=True)
    save_path = "saved_models/resnext.keras"
    model.save(save_path)
    print(f"[+] Saved checkpoint to {save_path}")


    csv_path = "results/model_comparison.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if "resnext" in df["Model"].values:
            df.loc[df["Model"] == "resnext", ["Test Accuracy (%)", "Test Loss"]] = [acc_percent, loss_val]
        else:
            new_row = pd.DataFrame([{"Model": "resnext", "Test Accuracy (%)": acc_percent, "Test Loss": loss_val}])
            df = pd.concat([df, new_row], ignore_index=True)
        df = df.sort_values(by="Test Accuracy (%)", ascending=False)
        df.to_csv(csv_path, index=False)
        print("\nUpdated Benchmark Summary:")
        print(df.to_string(index=False))

if __name__ == "__main__":
    main()