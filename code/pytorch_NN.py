
""" LLM-assisted
    ------------
    Tool: Claude (November 2026)
    Role: Skeleton for initialising and training the NN, getting the prediction on the test set code. 
    I have made some modifications and additions.
"""

import torch
import torch.nn as nn
import torch.optim as optim


# Define the Neural Network
class SurfaceEnergyNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SurfaceEnergyNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.act = nn.Tanh()
        self.fc2 = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


# Main Training Loop: returns the model and the loss history
def train_network(model, inputs, targets, test_inputs=None, test_targets=None,
                  epochs=100, learning_rate=0.01, lam=0.0, norm="l2",batch_size=1024,seed=2026):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    gen = torch.Generator().manual_seed(seed)
    n = len(inputs)
    weights = [model.fc1.weight, model.fc2.weight]
    train_losses, test_losses = [], []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)              # new shuffle every epoch
        xs, ys = inputs[perm], targets[perm]                 # one gather per epoch, batches are then cheap slices
        for start in range(0, n, batch_size):
            xb, yb = xs[start:start + batch_size], ys[start:start + batch_size]
            mse_loss = criterion(model(xb), yb)
            # Apply L1 or L2 regularization if specified
            if lam > 0:
                if norm == "l1":
                    loss = mse_loss + lam * sum(w.abs().sum() for w in weights)
                else:
                    loss = mse_loss + lam * sum(w.pow(2).sum() for w in weights)
            else:
                loss = mse_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        # Both losses are evaluated on the full sets with the weights at the END of the epoch,
        # so the curves are comparable (the same "snapshot" for train and test)
        model.eval()
        with torch.no_grad():
            train_losses.append(criterion(model(inputs), targets).item())
            if test_inputs is not None:
                test_losses.append(criterion(model(test_inputs), test_targets).item())

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], train MSE: {train_losses[-1]:.4f}"
                  + (f", test MSE: {test_losses[-1]:.4f}" if test_losses else ""))

        
       
    print("Training complete.")
    return model, train_losses, test_losses

