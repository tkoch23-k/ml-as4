import torch
from torch.utils.data import Dataset
import numpy as np

class FERDataset(Dataset):
    def __init__(self, df, transform=None, has_labels=True):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.has_labels = has_labels

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        pixel_string = self.df.iloc[idx]['pixels']
        img = np.array(pixel_string.split(), dtype='uint8').reshape(48, 48)
        img = img.astype('float32') / 255.0
        img = torch.tensor(img).unsqueeze(0)

        if self.transform:
            img = self.transform(img)

        if self.has_labels:
            label = int(self.df.iloc[idx]['emotion'])
            return img, label
        else:
            return img
