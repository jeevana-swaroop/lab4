import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import random_split, DataLoader
from torchvision import datasets, transforms
from PIL import Image
import tarfile
import matplotlib.pyplot as plt

seed_str = "jeevan"
seed = sum([ord(c) for c in seed_str])
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

input_size = 28
hidden_size = 128
cell_type = "MGU"  # "GRU" or "MGU"
epochs = 15
layers = 3


class GRUCell(nn.Module):
    def __init__(self, input_size, hidden_size=128):
        super().__init__()
        self.W_z = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_r = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_s = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x_t, h_prev):
        concat = torch.cat([h_prev, x_t], dim=-1)

        z_t = torch.sigmoid(self.W_z(concat))
        r_t = torch.sigmoid(self.W_r(concat))

        concat_candidate = torch.cat([r_t * h_prev, x_t], dim=-1)
        s_tilde = torch.tanh(self.W_s(concat_candidate))

        h_t = (1 - z_t) * h_prev + z_t * s_tilde
        return h_t


class MGUCell(nn.Module):
    def __init__(self, input_size, hidden_size=128):
        super().__init__()
        self.W_f = nn.Linear(input_size + hidden_size, hidden_size)
        self.W_s = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x_t, h_prev):
        concat = torch.cat([h_prev, x_t], dim=-1)

        f_t = torch.sigmoid(self.W_f(concat))
        concat_candidate = torch.cat([f_t * h_prev, x_t], dim=-1)
        s_tilde = torch.tanh(self.W_s(concat_candidate))

        h_t = (1 - f_t) * h_prev + f_t * s_tilde
        return h_t


class RNN(nn.Module):
    def __init__(self, input_size, hidden_size=128, cell_type='GRU', num_layers=2, num_classes=10):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.layers = nn.ModuleList()

        for layer_idx in range(num_layers):
            in_size = input_size if layer_idx == 0 else hidden_size

            if cell_type == 'GRU':
                self.layers.append(GRUCell(in_size, hidden_size))
            elif cell_type == 'MGU':
                self.layers.append(MGUCell(in_size, hidden_size))
            else:
                raise ValueError("Unsupported cell type. Use 'GRU' or 'MGU'.")


        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        batch_size = x.size(0)

        h_states = [
            torch.zeros(batch_size, self.hidden_size, device=x.device)
            for _ in range(self.num_layers)
        ]

        for t in range(x.size(1)):   # seq_len
            x_t = x[:, t, :]         # (batch, input_size)

            for layer_idx, cell in enumerate(self.layers):
                h_states[layer_idx] = cell(x_t, h_states[layer_idx])
                x_t = h_states[layer_idx]   

        logits = self.fc(h_states[-1])
        return logits



tar_path = "notMNIST_small.tar"
extract_path = "./"

with tarfile.open(tar_path, "r") as tar:
    tar.extractall(path=extract_path)

print("Extraction complete!")

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),  
    transforms.Resize((28, 28)),                  
    transforms.ToTensor(),                        
    transforms.Lambda(lambda x: x.squeeze(0))    
])

dataset = datasets.ImageFolder(
    root="./notMNIST_small",
    transform=transform
)
valid_samples = []
for path, class_idx in dataset.samples:
    try:
        with Image.open(path) as img:
            img.verify()
        valid_samples.append((path, class_idx))
    except Exception:
        continue

removed = len(dataset.samples) - len(valid_samples)
if removed > 0:
    print(f"Filtered out {removed} unreadable files from dataset.")

dataset.samples = valid_samples
dataset.targets = [s[1] for s in valid_samples]
dataset.imgs = dataset.samples

total_size = len(dataset)
train_size = int(0.8 * total_size)
test_size = total_size - train_size

train_data, test_data = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

num_classes = len(dataset.classes)
model = RNN(input_size=input_size, hidden_size=hidden_size, cell_type=cell_type, num_layers=layers, num_classes=num_classes)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


train_acc_list = []
test_acc_list = []

for epoch in range(epochs):
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        x = images.view(images.size(0), 28, 28)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)
        total += labels.size(0)

        _, predicted = torch.max(logits, dim=1)
        correct += (predicted == labels).sum().item()

    avg_train_loss = train_loss / total
    train_acc = 100 * correct / total
    train_acc_list.append(train_acc)


    model.eval()
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            x = images.view(images.size(0), 28, 28)
            logits = model(x)

            _, predicted = torch.max(logits, dim=1)
            test_correct += (predicted == labels).sum().item()
            test_total += labels.size(0)

    test_acc = 100 * test_correct / test_total
    test_acc_list.append(test_acc)

    print(f"Epoch {epoch+1}/{epochs} | "
          f"Train Loss: {avg_train_loss:.4f} | "
          f"Train Acc: {train_acc:.2f}% | "
          f"Test Acc: {test_acc:.2f}%")


plt.figure(figsize=(8,5))
plt.plot(range(1, epochs+1), train_acc_list, marker='o', label='Train Accuracy')
plt.plot(range(1, epochs+1), test_acc_list, marker='o', linestyle='--', label='Test Accuracy')

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title(f"Train vs Test Accuracy ({cell_type}, Layers={layers})")
plt.grid(True)
plt.legend()

filename = f"{cell_type}_{layers}.png"
plt.savefig(filename, dpi=300)
plt.show()

print(f"\nSaved plot as: {filename}")