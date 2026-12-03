from dataset import get_datasets

train_ds, test_ds, classes, num_classes = get_datasets()
print(f"Emotion Classes ({num_classes}): {classes}")
for images, labels in train_ds.take(1):
    print(f"Batch image shape: {images.shape}")
    print(f"Batch label shape: {labels.shape}")