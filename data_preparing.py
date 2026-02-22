import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class ImageDataset(Dataset):
    def __init__(self, folder):
        self.paths = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith((".jpg"))
        ]
        
        self.transform = transforms.Compose([
            transforms.Resize((178, 218)),
            transforms.ToTensor(),  # [0, 1] տիրույթ
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
            return self.transform(img)
        except Exception as e:
            print(f"Error loading {self.paths[idx]}: {e}")
            return self.__getitem__(0)

def get_loader(path, batch_size=32):
    ds = ImageDataset(path)
    return DataLoader(
        ds, 
        batch_size=batch_size, 
        shuffle=True,
        pin_memory=True, 
        num_workers=4 if os.name != 'nt' else 0 
    )