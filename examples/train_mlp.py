"""Small end-to-end training example: two-layer MLP trained with Adam."""
import bloodtorch as bt
import bloodtorch.nn as nn
import bloodtorch.optim as optim

bt.manual_seed(42)
x = bt.randn(64, 4)
y = (x[:, 0] * x[:, 1] > 0).long()  # XOR-like label from first two features

model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))
opt = optim.Adam(model.parameters(), lr=0.05)
loss_fn = nn.CrossEntropyLoss()

for step in range(150):
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step()
    if step % 25 == 0:
        print(f"step {step:3d} loss {loss.item():.4f}")

print("final loss", loss.item())
