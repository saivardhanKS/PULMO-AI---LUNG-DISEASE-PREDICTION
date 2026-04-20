import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
import os
import time
import copy
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

# ==========================================
# 1. SETUP DATASET AND HYPERPARAMETERS
# ==========================================
# The path to your exact dataset folder
data_dir = r"D:\pulmoAI dataset"

# Image size for DenseNet is 224x224
input_size = 224
batch_size = 32
num_epochs = 20 # Increased to 20 for better accuracy
learning_rate = 0.001

# Detect if we have a GPU (CUDA) or just CPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Data augmentation for training to prevent overfitting
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(input_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(30), # Tougher rotation to break memorization
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)), # Tougher shifting
        transforms.ColorJitter(brightness=0.3, contrast=0.3), # Tougher contrast changes
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

def main():
    print(f"Training on device: {device}")
    print("Loading Data...")
    
    try:
        image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x]) for x in ['train', 'val']}
    except Exception as e:
        print(f"Error loading dataset from {data_dir}: {e}")
        return

    # num_workers=0 is safer on Windows to prevent frozen processes
    dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=batch_size, shuffle=True, num_workers=0) for x in ['train', 'val']}
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes

    print(f"Classes found exactly as in folder: {class_names}")

    # ==========================================
    # 2. SETUP MODEL
    # ==========================================
    print("Loading Pretrained DenseNet121...")
    model = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT)

    # We have 4 classes based on the dataset
    num_ftrs = model.classifier.in_features
    # Added Dropout to randomly kill 50% of neurons during training, heavily preventing overfitting!
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(num_ftrs, len(class_names))
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    # Added weight_decay (L2 Regularization) to mathematically penalize the model from memorizing exact pixels
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    # ==========================================
    # 3. TRAINING LOOP
    # ==========================================
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    # Track metrics for the Training Graph
    train_loss_history = []
    val_loss_history = []
    train_acc_history = []
    val_acc_history = []

    print("Starting Training Loop...")
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()   # Set model to evaluate mode

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data.
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            # Append to history for graphing later
            if phase == 'train':
                train_loss_history.append(epoch_loss)
                train_acc_history.append(epoch_acc.item())
            else:
                val_loss_history.append(epoch_loss)
                val_acc_history.append(epoch_acc.item())

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # deep copy the model
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')

    # load best model weights
    model.load_state_dict(best_model_wts)
    
    # Save the custom model inside the backend folder for FastAPI to use
    save_path = os.path.join(os.path.dirname(__file__), 'pulmoai_densenet121.pth')
    torch.save(model.state_dict(), save_path)
    print(f"Model saved successfully to {save_path}!")

    # ==========================================
    # 4. GENERATE METRICS AND CONFUSION MATRIX
    # ==========================================
    print("Generating Academic Proof Metrics (F1, Recall, Confusion Matrix)...")
    val_loader = dataloaders['val']
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Generate classification report (Precision, Recall, F1-Score)
    report = classification_report(all_labels, all_preds, target_names=class_names, zero_division=0)
    report_path = os.path.join(os.path.dirname(__file__), 'metrics.txt')
    with open(report_path, "w") as f:
        f.write("PULMOAI Classification Metrics\n")
        f.write("="*30 + "\n\n")
        f.write(report)
    
    print(f"Metrics (F1, Recall) saved to: {report_path}")
    print("\n" + report)

    # Generate Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=14, fontweight='bold')
    plt.title('DenseNet121 Confusion Matrix on Validation Data', fontsize=16, fontweight='bold')
    
    cm_path = os.path.join(os.path.dirname(__file__), 'confusion_matrix.png')
    plt.savefig(cm_path, bbox_inches='tight')
    plt.close()
    print(f"Confusion Matrix graphic saved to: {cm_path}")

    # ==========================================
    # 5. GENERATE TRAINING CURVES GRAPH
    # ==========================================
    print("Generating Training Curves (Loss & Accuracy vs Epoch)...")
    epochs_range = range(1, num_epochs + 1)
    
    plt.figure(figsize=(14, 6))
    
    # Subplot 1: Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, train_loss_history, label='Train Loss', marker='o', linewidth=2, color='tab:blue')
    plt.plot(epochs_range, val_loss_history, label='Val Loss', marker='s', linewidth=2, color='tab:red')
    plt.title('Training & Validation Loss', fontsize=16, fontweight='bold')
    plt.xlabel('Epochs', fontsize=14)
    plt.ylabel('Loss', fontsize=14)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Subplot 2: Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, train_acc_history, label='Train Accuracy', marker='o', linewidth=2, color='tab:green')
    plt.plot(epochs_range, val_acc_history, label='Val Accuracy', marker='s', linewidth=2, color='tab:orange')
    plt.title('Training & Validation Accuracy', fontsize=16, fontweight='bold')
    plt.xlabel('Epochs', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    curves_path = os.path.join(os.path.dirname(__file__), 'training_curves.png')
    plt.savefig(curves_path, bbox_inches='tight')
    plt.close()
    print(f"Training Curves graph saved to: {curves_path}")

    print("\nTraining completely finished!")
    print("Restart your FastAPI backend, and it will automatically load these trained weights!")

if __name__ == '__main__':
    main()
