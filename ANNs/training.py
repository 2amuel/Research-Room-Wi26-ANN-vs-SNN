import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets, transforms
from models import *
import random
import numpy as np
from collections import deque

transform = transforms.ToTensor()
MNIST_train_dataset = datasets.MNIST(root="./data", train=True, download=True,transform=transform)
MNIST_test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

MNIST_train_loader = DataLoader(MNIST_train_dataset, batch_size=32, shuffle=True)
MNIST_test_loader = DataLoader(MNIST_test_dataset, batch_size=32)

env = gym.make("CartPole-v1")

lr = 1e-3
gamma = 0.99
epsilon_start = 1.0
epsilon_end = 0.01
epsilon_decay = 100
batch_size = 32
memory_size = 10000
target_update = 10
num_episodes = 500

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

policy_network = SmallConvolutionalQNetwork().to(device)
target_network = SmallConvolutionalQNetwork().to(device)

target_network.load_state_dict(policy_network.state_dict())
target_network.eval()

classification_loss_fn = nn.CrossEntropyLoss()
q_loss_fn = nn.MSELoss()


optimizer = optim.Adam(policy_network.parameters(), lr=lr)

class ReplayBuffer:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.memory)

memory = ReplayBuffer(memory_size)

def get_epsilon(episode):
    return epsilon_end + (epsilon_start - epsilon_end) * np.exp(-1.0 * episode / epsilon_decay)

for episode in range(5000):
    state, _ = env.reset()
    state = np.array(state, dtype=np.float32)
    done = False
    total_reward = 0
    
    while not done:
        epsilon = get_epsilon(episode)
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                image = random.choice(MNIST_train_dataset)[0].unsqueeze(0)
                q_values = policy_network(image, state_tensor)[1]
                action = q_values.argmax().item()
        
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        next_state = np.array(next_state, dtype=np.float32)
        total_reward += reward
        
        memory.push(state, action, reward, next_state, done)
        state = next_state
        
        if len(memory) >= batch_size:
            states_b, actions_b, rewards_b, next_states_b, dones_b = memory.sample(batch_size)
            
            states_b = torch.FloatTensor(states_b).to(device)
            actions_b = torch.LongTensor(actions_b).unsqueeze(1).to(device)
            rewards_b = torch.FloatTensor(rewards_b).unsqueeze(1).to(device)
            next_states_b = torch.FloatTensor(next_states_b).to(device)
            dones_b = torch.FloatTensor(dones_b).unsqueeze(1).to(device)
            
            images, labels = next(iter(MNIST_train_loader))

            classification, policy_output = policy_network(images, states_b)
            q_values = policy_output.gather(1, actions_b)

            with torch.no_grad():
                q_next = target_network(images, next_states_b)[1].max(1)[0].unsqueeze(1)
                q_target = rewards_b + gamma * q_next * (1 - dones_b)
            
            classifcation_loss = classification_loss_fn(classification, labels)
            q_loss = q_loss_fn(q_values, q_target)

            loss = classifcation_loss + q_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
    if (episode + 1) % target_update == 0:
        target_network.load_state_dict(policy_network.state_dict())
    
    if (episode + 1) % 20 == 0:
        print(f"Episode {episode+1}, Reward: {total_reward:.2f}, Epsilon: {epsilon:.3f}")

    if (episode + 1) % 150 == 0:
        torch.save(policy_network.state_dict(), "ann_smallconvolutionqmodel.pth")