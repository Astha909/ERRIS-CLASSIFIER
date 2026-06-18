import sys
import os

ROOT_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        ".."
    )
)

sys.path.append(ROOT_PATH)

import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from torch.optim import AdamW

from classifier.classifier_heads import (
    HierarchicalClassifier
)

from tokenizer.tokenizer import (
    SimpleTokenizer
)

# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Using Device:",
    device
)

# =========================================================
# LOAD TOKENIZER
# =========================================================

tokenizer = SimpleTokenizer()

vocab_size = len(
    tokenizer.vocab
)

# =========================================================
# LOAD ENCODED DATASETS
# =========================================================

train_data = torch.load(
    "dataset/encoded/encoded_train.pt"
)

validation_data = torch.load(
    "dataset/encoded/encoded_validation.pt"
)

# =========================================================
# CREATE DATASETS
# =========================================================

train_dataset = TensorDataset(

    train_data["input_ids"],

    train_data["attention_mask"],

    train_data["level1_labels"],

    train_data["level2_labels"],

    train_data["level3_labels"]
)

validation_dataset = TensorDataset(

    validation_data["input_ids"],

    validation_data["attention_mask"],

    validation_data["level1_labels"],

    validation_data["level2_labels"],

    validation_data["level3_labels"]
)

# =========================================================
# CREATE DATALOADERS
# =========================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    pin_memory=True
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=64,
    shuffle=False,
    pin_memory=True
)

# =========================================================
# LOAD MODEL
# =========================================================

model = HierarchicalClassifier(
    vocab_size=vocab_size,
    embedding_dim=256,
    num_heads=8,
    ff_dim=1024,
    num_layers=4,
    max_length=64,
    dropout=0.2
).to(device)

# =========================================================
# LOSS FUNCTION
# =========================================================

criterion = nn.CrossEntropyLoss()

# =========================================================
# OPTIMIZER
# =========================================================

optimizer = AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=0.01
)

# =========================================================
# TRAINING CONFIG
# =========================================================

epochs = 15

best_validation_loss = float(
    "inf"
)

# =========================================================
# CHECKPOINT DIRECTORY
# =========================================================

os.makedirs(
    "checkpoints",
    exist_ok=True
)

# =========================================================
# TRAINING LOOP
# =========================================================

for epoch in range(epochs):

    print(
        f"\nEpoch {epoch + 1}/{epochs}\n"
    )

    model.train()

    total_train_loss = 0

    for batch in train_loader:

        input_ids = batch[0].to(
            device,
            non_blocking=True
        )

        attention_mask = batch[1].to(
            device,
            non_blocking=True
        )

        level1_labels = batch[2].to(
            device,
            non_blocking=True
        )

        level2_labels = batch[3].to(
            device,
            non_blocking=True
        )

        level3_labels = batch[4].to(
            device,
            non_blocking=True
        )

        outputs = model(
            input_ids,
            attention_mask
        )

        level1_loss = criterion(
            outputs["level1_logits"],
            level1_labels
        )

        level2_loss = criterion(
            outputs["level2_logits"],
            level2_labels
        )

        level3_loss = criterion(
            outputs["level3_logits"],
            level3_labels
        )

        total_loss = (
            0.1 * level1_loss +
            0.2 * level2_loss +
            0.7 * level3_loss
        )

        optimizer.zero_grad()

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_train_loss += (
            total_loss.item()
        )

    avg_train_loss = (
        total_train_loss /
        len(train_loader)
    )

    print(
        "Average Train Loss:",
        avg_train_loss
    )

    # =====================================================
    # VALIDATION
    # =====================================================

    model.eval()

    total_validation_loss = 0

    with torch.no_grad():

        for batch in validation_loader:

            input_ids = batch[0].to(
                device,
                non_blocking=True
            )

            attention_mask = batch[1].to(
                device,
                non_blocking=True
            )

            level1_labels = batch[2].to(
                device,
                non_blocking=True
            )

            level2_labels = batch[3].to(
                device,
                non_blocking=True
            )

            level3_labels = batch[4].to(
                device,
                non_blocking=True
            )

            outputs = model(
                input_ids,
                attention_mask
            )

            level1_loss = criterion(
                outputs["level1_logits"],
                level1_labels
            )

            level2_loss = criterion(
                outputs["level2_logits"],
                level2_labels
            )

            level3_loss = criterion(
                outputs["level3_logits"],
                level3_labels
            )

            total_loss = (
                level1_loss +
                level2_loss +
                level3_loss
            )

            total_validation_loss += (
                total_loss.item()
            )

    avg_validation_loss = (
        total_validation_loss /
        len(validation_loader)
    )

    print(
        "Average Validation Loss:",
        avg_validation_loss
    )

    # =====================================================
    # SAVE BEST MODEL
    # =====================================================

    if avg_validation_loss < best_validation_loss:

        best_validation_loss = (
            avg_validation_loss
        )

        torch.save(
            model.state_dict(),
            "checkpoints/best_model.pth"
        )

        print(
            "Best model saved."
        )

    # =====================================================
    # SAVE EPOCH MODEL
    # =====================================================

    checkpoint_path = (
        f"checkpoints/epoch_{epoch + 1}.pth"
    )

    torch.save(
        model.state_dict(),
        checkpoint_path
    )

    print(
        f"Checkpoint Saved: {checkpoint_path}"
    )

# =========================================================
# SAVE FINAL MODEL
# =========================================================

torch.save(
    model.state_dict(),
    "checkpoints/final_model.pth"
)

print(
    "\nTraining Completed Successfully.\n"
)

