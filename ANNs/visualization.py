import gymnasium as gym
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets, transforms
import random
import numpy as np
from collections import deque

from models import *

model = SmallConvolutionalQNetwork()

model.load_state_dict(torch.load("./ann_smallconvolutionqmodel.pth"))

state_dict = model.state_dict

print(state_dict)