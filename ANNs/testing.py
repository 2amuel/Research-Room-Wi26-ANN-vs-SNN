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

transform = transforms.ToTensor()
MNIST_train_dataset = datasets.MNIST(root="./data", train=True, download=True,transform=transform)
MNIST_test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

env = gym.make("CartPole-v1", render_mode="human")

model = SmallConvolutionalQNetwork()
model.load_state_dict(torch.load("./ann_smallconvolutionqmodel.pth"))

image = random.choice(MNIST_train_dataset)[0] * 0

print(image)

# choice = random.choice(MNIST_train_dataset)
# label = choice[1]

# while label != 9:
#     choice = random.choice(MNIST_train_dataset)
#     label = choice[1]

# image = choice[0]

# plt.imshow(image.reshape((28,28)), cmap="plasma", interpolation="nearest")
# plt.colorbar()
# plt.show()

observation, info = env.reset()

print(f"Starting observation: {observation}")
# [cart_position, cart_velocity, pole_angle, pole_angular_velocity]

episode_over = False
total_reward = 0

classifications = []

while not episode_over:

    # image, label = random.choice(MNIST_test_dataset)

    # Choose an action: 0 = push cart left, 1 = push cart right
    logits, q_values = model(image.unsqueeze(0), torch.FloatTensor(observation).unsqueeze(0))

    action = q_values.argmax().item()
    classification = logits.argmax().item()

    classifications.append(classification)

    # Take the action and see what happens
    observation, reward, terminated, truncated, info = env.step(action)

    # reward: +1 for each step the pole stays upright
    # terminated: True if pole falls too far (agent failed)
    # truncated: True if we hit the time limit (500 steps)

    total_reward += reward
    episode_over = terminated or truncated

print(classifications)