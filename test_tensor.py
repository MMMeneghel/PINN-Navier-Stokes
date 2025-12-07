import torch

# Create a tensor
x = torch.tensor([[1, 2], [3, 4]])
print("Original tensor:\n", x)

# Indexing and slicing
print("Element at (0, 1):", x[0, 1])
print("First row:", x[0, :])

# Reshaping
y = x.reshape(1, 4) # Reshape to 1 row and 4 columns
print("Reshaped tensor:\n", y)

# Unsqueeze and squeeze
z = x.unsqueeze(0) # Add a dimension at the start
print("Unsqueeze tensor shape:", z)
w = z.squeeze(0)   # Remove the dimension
print("Squeezed tensor shape:", w.shape)

# Concatenation
a = torch.tensor([[5], [6]])
b = torch.cat((x, a), dim=1) # Concatenate along rows dim=0 tensors must have same number of columns, columns dim=1, 
print("Concatenated tensor:\n", b)

# Element-wise operation
c = x + 10
print("Element-wise addition:\n", c)