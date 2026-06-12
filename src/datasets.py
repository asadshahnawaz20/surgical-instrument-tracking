import os
import cv2
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class EndoVisDataset(Dataset):
    """PyTorch Dataset for EndoVis 2017 binary segmentation."""

    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img  = cv2.cvtColor(cv2.imread(row['frame_path']), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(row['mask_path'], cv2.IMREAD_GRAYSCALE)
        mask = (mask > 0).astype(np.uint8)

        if self.transform:
            out  = self.transform(image=img, mask=mask)
            img  = out['image']
            mask = out['mask'].unsqueeze(0)
        return img.float(), mask.float()