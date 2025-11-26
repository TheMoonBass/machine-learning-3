import torch
from torch import nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision import transforms as T
from math import degrees

LR = 0.001
BATCH_SIZE = 1
EPOCHS = 5 

TRAIN_IMG_FOLDER_PATH = "dataset/test"
TEST_IMG_FOLDER_PATH = "dataset/train"

class MLP(nn.Module):

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layers = nn.Sequential(
            
        )

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_args = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=(-20,+20)),
    T.ToTensor()
])
test_args = T.Compose([
    T.ToTensor()
])

trainset = ImageFolder(TRAIN_IMG_FOLDER_PATH, transform=train_args)
testset = ImageFolder(TEST_IMG_FOLDER_PATH, transform=test_args)

trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True)
testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=True)