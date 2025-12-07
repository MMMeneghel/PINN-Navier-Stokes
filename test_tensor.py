# import torch

# # Create a tensor
# x = torch.tensor([[1, 2], [3, 4]])
# print("Original tensor:\n", x)

# # Indexing and slicing
# print("Element at (0, 1):", x[0, 1])
# print("First row:", x[0, :])

# # Reshaping
# y = x.reshape(1, 4) # Reshape to 1 row and 4 columns
# print("Reshaped tensor:\n", y)

# # Unsqueeze and squeeze
# z = x.unsqueeze(0) # Add a dimension at the start
# print("Unsqueeze tensor shape:", z)
# w = z.squeeze(0)   # Remove the dimension
# print("Squeezed tensor shape:", w.shape)

# # Concatenation
# a = torch.tensor([[5], [6]])
# b = torch.cat((x, a), dim=1) # Concatenate along rows dim=0 tensors must have same number of columns, columns dim=1, 
# print("Concatenated tensor:\n", b)

# # Element-wise operation
# c = x + 10
# print("Element-wise addition:\n", c)

import matplotlib.pyplot as plt
import numpy as np

# Dados de exemplo
x = np.linspace(0, 2 * np.pi, 400)
y1 = np.sin(x)
y2 = np.cos(x)
y3 = np.sin(x * 2)

# Cria a figura e um conjunto de subplots (1 linha, 3 colunas)
fig, ax = plt.subplots(1, 3, figsize=(12, 4)) # figsize ajusta o tamanho total da figura

# Plota no primeiro subplot (índice 0)
ax[0].plot(x, y1, 'tab:blue')
ax[0].set_title('Seno')
ax[0].set_xlabel('X')
ax[0].set_ylabel('Y')

# Plota no segundo subplot (índice 1)
ax[1].plot(x, y2, 'tab:orange')
ax[1].set_title('Cosseno')
ax[1].set_xlabel('X')

# Plota no terceiro subplot (índice 2)
ax[2].plot(x, y3, 'tab:green')
ax[2].set_title('Seno (dobro freq)')
ax[2].set_xlabel('X')

# Ajusta automaticamente os parâmetros de subplot para que fiquem bem dispostos
plt.tight_layout()

# Exibe a figura com os três plots
plt.show()