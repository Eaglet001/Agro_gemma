import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import json
import sys
print("Python version:", sys.version)


# Set parameters
num_classes = 31  # CHANGE THIS to match your actual classes
batch_size = 8
num_epochs = 10
learning_rate = 0.001
# Load dataset
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
train_dataset = ImageFolder(root='data/train', transform=transform)
val_dataset = ImageFolder(root='data/val', transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# Load pre-trained MobileNetV2 and modify the classifier
weights = MobileNet_V2_Weights.DEFAULT
model = mobilenet_v2(weights=weights)
model.classifier[1] = nn.Linear(model.last_channel, num_classes)

# Set up training
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Training loop
for epoch in range(num_epochs):
    model.train()
    running_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {running_loss/len(train_loader):.4f}")

# Save model weights
torch.save(model.state_dict(), "fine_tuned_mobilenet.pth")

# Save full model
torch.save(model, "fine_tuned_mobilenet_full.pth")

# Save class names
class_names = train_dataset.classes
with open("class_names.json", "w") as f:
    json.dump(class_names, f)

print("✅ Model and class names saved successfully!")
