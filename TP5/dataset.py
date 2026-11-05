
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

# 1. Transformations attendues par ResNet50
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 2. Dataset Flickr30k
dataset = datasets.Flickr30k(
    root="/mnt/ssd/flickr30k/flickr30k-images",
    ann_file="/mnt/ssd/flickr30k/results_20130124.token",
    transform=transform
)

# 3. Séparation Train 80% / Test 20%
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_dataset, test_dataset = random_split(
    dataset,
    [train_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

# 4. DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=4
)

if __name__ == "__main__":
    print("Nombre total d'images :", len(dataset))
    print("Train :", len(train_dataset))
    print("Test :", len(test_dataset))

    images, captions = next(iter(train_loader))

    print("Dimensions des images :", images.shape)
    print("Nombre de légendes par image :", len(captions))
    print("Première légende :", captions[0][0])
