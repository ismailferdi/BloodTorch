"""Minimal linear regression with SGD and no hidden layers."""
import bloodtorch as bt
import bloodtorch.nn as nn
import bloodtorch.optim as optim

bt.manual_seed(0)
x = bt.tensor([[1.0, 2.0], [3.0, 4.0]])
y = bt.tensor([[1.0], [2.0]])
model = nn.Linear(2, 1)
opt = optim.SGD(model.parameters(), lr=0.05)
for _ in range(200):
    opt.zero_grad()
    loss = nn.functional.mse_loss(model(x), y)
    loss.backward()
    opt.step()
print("loss", loss.item())
