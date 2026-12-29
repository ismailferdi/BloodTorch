"""Vertical slice from the project brief, running on the Blood engine via the Python frontend."""
import bloodtorch as bt

x = bt.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x * x).sum()
y.backward()
print("y =", y.item())
print("x.grad =", x.grad.tolist())
assert x.grad.tolist() == [2.0, 4.0, 6.0]
