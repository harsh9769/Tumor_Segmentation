import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from model import UNet
from dataset import MRIDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
EPOCHS = 20
LR = 1e-4

def dice_loss(pred, target, smooth=1):
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    return 1 - ((2. * intersection + smooth) /
                (pred.sum() + target.sum() + smooth))

dataset = MRIDataset("DATASET/Segmentation")
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_ds, val_ds = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

model = UNet().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
bce = nn.BCELoss()

best_loss = float("inf")

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0

    for imgs, masks in train_loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        preds = model(imgs)

        loss = bce(preds, masks) + dice_loss(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for imgs, masks in val_loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            preds = model(imgs)
            loss = bce(preds, masks) + dice_loss(preds, masks)
            val_loss += loss.item()

    print(f"Epoch {epoch+1}")
    print("Train Loss:", train_loss/len(train_loader))
    print("Val Loss:", val_loss/len(val_loader))

    if val_loss < best_loss:
        best_loss = val_loss
        torch.save(model.state_dict(), "brain_segmentation_model.pth")
        print("Model Saved!")

print("Training Complete")
