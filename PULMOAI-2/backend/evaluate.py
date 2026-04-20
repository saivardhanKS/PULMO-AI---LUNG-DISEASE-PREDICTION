import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

print("Initializing Confusion Matrix generator...")
data_dir = r"D:\pulmoAI dataset\val"

input_size = 224
batch_size = 32
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

val_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(input_size),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

print("Detecting Dataset...")
val_dataset = datasets.ImageFolder(data_dir, val_transforms)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
class_names = val_dataset.classes

print("Loading DenseNet121 and optimal 87% Weights...")
model = models.densenet121(weights=None)
num_ftrs = model.classifier.in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.5),
    nn.Linear(num_ftrs, len(class_names))
)

# Load the weights
weights_path = os.path.join(os.path.dirname(__file__), 'pulmoai_densenet121.pth')
model.load_state_dict(torch.load(weights_path, map_location=device))
model = model.to(device)
model.eval()

all_preds = []
all_labels = []

print(f"Running inference on {len(val_dataset)} validation images to generate matrix. This will take ~2 minutes...")
with torch.no_grad():
    for inputs, labels in val_loader:
        inputs = inputs.to(device)
        labels = labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print("Drawing graphic...")
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
plt.ylabel('True Label', fontsize=14, fontweight='bold')
plt.title('DenseNet121 Confusion Matrix on Validation Data', fontsize=16, fontweight='bold')

cm_path = os.path.join(os.path.dirname(__file__), 'confusion_matrix.png')
plt.savefig(cm_path, bbox_inches='tight')
plt.close()

print(f"Confusion Matrix successfully restored and saved to: {cm_path}")
