import torch
import torch.nn as nn

class SmallConvolutionalQNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.convolutions = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.layer_1 = nn.Linear(1572, 128)
        self.layer_2 = nn.Linear(128, 128)

        self.classification = nn.Linear(128, 10)
        self.action = nn.Linear(128, 2)
    
    def forward(self, image, game_state):

        features = torch.flatten(self.convolutions(image),start_dim=1)

        x = torch.cat((features, game_state), dim=1)

        x = torch.relu(self.layer_1(x))
        x = torch.relu(self.layer_2(x))
        return (self.classification(x), self.action(x))