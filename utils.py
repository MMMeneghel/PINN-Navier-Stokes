import sys
import json
import os

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from scipy.interpolate import griddata
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.gridspec as gridspec

# import traceback
from collections import OrderedDict
# from tqdm import tqdm

# For reproducibility
torch.manual_seed(0)
np.random.seed(0)

############################################# Helper Functions #######################################################
# Numpy array to Torch tensor
def np_to_th(x):
  n_samples = len(x)
  return torch.from_numpy(x).to(torch.float).reshape(n_samples,-1)

# Derivative of outputs w.r.t inputs
def grad(outputs, inputs):
    """
    returns gradients d(outputs)/d(inputs) with shape like inputs.
    If grad is None (unused) returns zeros_like(inputs).
    """
    if not (isinstance(outputs, torch.Tensor) and isinstance(inputs, torch.Tensor)):
        raise ValueError("safe_grad expects torch.Tensor for outputs and inputs")
    grads = torch.autograd.grad(outputs, inputs, grad_outputs=torch.ones_like(outputs),
                                retain_graph=True, create_graph=True, allow_unused=True)
    g = grads[0]
    if g is None:
        return torch.zeros_like(inputs)
    return g

def to_float(obj):
  if isinstance(obj, list):
    return [to_float(x) for x in obj]
  else:
    return float(obj)
  
def is_numeric(s):
    try:
        float(s)  # Try converting to a float 
        return True # Return True
    except Exception:
        return False # Return False otherwise

def plot_loss(losses, title='Training Total Loss'):
  plt.figure(figsize=(8,4))
  plt.plot(losses, color='tab:blue')
  plt.xlabel('Epoch')
  plt.ylabel('Loss')
  plt.title(title)
  plt.grid(True)
  #dirpath = "C:\\Users\\itopo\\Documents\\Marina\\NeuralNetwork-Project\\PINN\\PINN-NS\\Plots\\Losses"
  dirpath = os.path.join(os.path.dirname(__file__), "Plots", "Losses")
  os.makedirs(dirpath, exist_ok=True)
  fname = os.path.join(dirpath, f"loss.png")
  #plt.savefig(fname, bbox_inches='tight')
  plt.show()

# Plot real solution
def plot_solution(pts:np.ndarray, U:np.ndarray, title='Navier Stokes Solution'):
  x = pts.T[0]
  y = pts.T[1]
  #t = pts.T[2]
  u = U[0]
  v = U[1]
  p = U[2]
  u = u.ravel()
  v = v.ravel()
  p = p.ravel()

  xi = np.linspace(x.min(), x.max(), 500)
  yi = np.linspace(y.min(), y.max(), 500)
  XI, YI = np.meshgrid(xi, yi)
  UI = griddata(pts, u, (XI, YI), method='cubic')
  VI = griddata(pts, v, (XI, YI), method='cubic')
  PI = griddata(pts, p, (XI, YI), method='cubic')
  fig = plt.figure()
  ax = fig.add_subplot(111, projection='3d')
  ax.plot_surface(XI, YI, UI, label='Navier Stokes', color='blue')
  ax.plot_surface(XI, YI, VI, label='Navier Stokes', color='blue')
  ax.plot_surface(XI, YI, PI, label='Navier Stokes', color='blue')
  ax.set_xlabel('x')
  ax.set_ylabel('y')
  ax.set_zlabel('u(x,y)')
  ax.set_title(title)
  #dirpath = "C:\\Users\\itopo\\Documents\\Marina\\NeuralNetwork-Project\\PINN\\PINN-NS\\Plots\\Solutions"
  dirpath = os.path.join(os.path.dirname(__file__), "Plots", "Solutions")
  os.makedirs(dirpath, exist_ok=True)
  fname = os.path.join(dirpath, f"solution_plot.png")
  #plt.savefig(fname, bbox_inches='tight')
  plt.show()

# Plot PINN predictions
def plot_predictions(pts:np.ndarray, U_pred:np.ndarray, title='PINN Predictions'):
  # Predicting displacement using the trained model
  #predicted_disp = net.predict(pts)

  x = pts.T[0]
  y = pts.T[1]
  #t = pts.T[2]
  u_pred = U_pred[:,0]
  v_pred = U_pred[:,1]
  p_pred = U_pred[:,2]
  u_pred = u_pred.ravel()
  v_pred = v_pred.ravel()
  p_pred = p_pred.ravel()

  # Create a regular grid
  xi = np.linspace(x.min(), x.max(), 1000)
  yi = np.linspace(y.min(), y.max(), 1000)
  XI, YI = np.meshgrid(xi, yi)

  UI = griddata(pts, u_pred, (XI, YI), method='cubic')

  fig = plt.figure()
  ax = fig.add_subplot(111, projection='3d')
  ax.plot_surface(XI, YI, UI, label='PINN Prediction', color='green')
  ax.set_xlabel('x')
  ax.set_ylabel('y')
  ax.set_zlabel('u pred')
  plt.legend()
  #dirpath = "C:\\Users\\itopo\\Documents\\Marina\\NeuralNetwork-Project\\PINN\\PINN-NS\\Plots\\Predictions"
  dirpath = os.path.join(os.path.dirname(__file__), "Plots", "Predictions")
  os.makedirs(dirpath, exist_ok=True)
  fname = os.path.join(dirpath, f"prediction.png")
  #plt.savefig(fname, bbox_inches='tight')
  plt.show()


def density_plot(pts, U, pts_train, title='Solution Density Plot'): 
  x = pts.T[0]
  y = pts.T[1]
  #t = pts.T[2]
  # u = U[0]
  # v = U[1]
  # p = U[2]
  u = U[:,0]
  v = U[:,1]
  p = U[:,2]
  u = u.ravel()
  v = v.ravel()
  p = p.ravel()

  xi = np.linspace(x.min(), x.max(), 1000)
  yi = np.linspace(y.min(), y.max(), 1000)
  XI, YI = np.meshgrid(xi, yi)
  UI = griddata(pts, u, (XI, YI), method='cubic')
  VI = griddata(pts, v, (XI, YI), method='cubic')
  PI = griddata(pts, p, (XI, YI), method='cubic')

  # fig = plt.figure(figsize=(9, 9)) # Creates a new empty figure (the canvas)
  # ax = fig.add_subplot(113) # Adds a single subplot (an Axes object) to the figure, 1 row, 1 column, 1 subplot

  fig, ax = plt.subplots(1, 3, figsize=(7, 7)) # figsize ajusta o tamanho total da figura
  # Displays a 2D array as a colored image
  hp = ax[0].imshow(UI.T, interpolation='nearest', cmap='rainbow', 
              extent=[x.min(), x.max(), y.min(), y.max()],
              origin='lower', aspect='auto')

  hv = ax[1].imshow(VI.T, interpolation='nearest', cmap='rainbow', 
              extent=[x.min(), x.max(), y.min(), y.max()],
              origin='lower', aspect='auto')
  
  hp = ax[2].imshow(PI.T, interpolation='nearest', cmap='rainbow', 
              extent=[x.min(), x.max(), y.min(), y.max()],
              origin='lower', aspect='auto')


  # Colorbar axes configs
  # divider = make_axes_locatable(ax) # “attach” new axes next to an existing one (used for colorbars).
  # cax = divider.append_axes("right", size="5%", pad=0.10) # Creates a new vertical axis to the right side, with spacing pad
  # cbar = fig.colorbar(hp, cax=cax) # Creates a colorbar showing the mapping between colors and values.
  # cbar.ax.tick_params(labelsize=15)
  # Plot training data points
  if pts_train is not None:
    ax[0].plot(pts_train[:,0], pts_train[:,1], 'kx', label = f'Data ({len(pts_train)} points)',
            markersize = 4, clip_on = False, alpha=.5)
    ax[1].plot(pts_train[:,0], pts_train[:,1], 'kx', label = f'Data ({len(pts_train)} points)',
            markersize = 4, clip_on = False, alpha=.5)
    ax[2].plot(pts_train[:,0], pts_train[:,1], 'kx', label = f'Data ({len(pts_train)} points)',
            markersize = 4, clip_on = False, alpha=.5)

  #Plot vertical white lines at selected times
  for i, (data, title) in enumerate([(UI, 'u'), (VI, 'v'), (PI, 'p')]):
    divider = make_axes_locatable(ax[i])
    cax = divider.append_axes("right", size="5%", pad=0.10)
    fig.colorbar(ax[i].images[0], cax=cax)
  # line = np.linspace(x.min(), x.max(), 2)[:,None]
  # ax.plot(t[25]*np.ones((2,1)), line, 'w-', linewidth = 1)
  # ax.plot(t[50]*np.ones((2,1)), line, 'w-', linewidth = 1)
  # ax.plot(t[75]*np.ones((2,1)), line, 'w-', linewidth = 1)

  ax[0].set_xlabel('$x$', size=20)
  ax[0].set_ylabel('$y$', size=20)
  ax[0].legend(loc='upper center', bbox_to_anchor=(0.9, -0.05), ncol=5, frameon=False, prop={'size': 15})
  ax[0].set_title('$u(x,y)$', fontsize = 20)
  ax[0].tick_params(labelsize=15)

  ax[1].set_xlabel('$x$', size=20)
  ax[1].set_ylabel('$y$', size=20)
  ax[1].legend(loc='upper center', bbox_to_anchor=(0.9, -0.05), ncol=5, frameon=False, prop={'size': 15})
  ax[1].set_title('$v(x,y)$', fontsize = 20)
  ax[1].tick_params(labelsize=15)

  ax[2].set_xlabel('$x$', size=20)
  ax[2].set_ylabel('$y$', size=20)
  ax[2].legend(loc='upper center', bbox_to_anchor=(0.9, -0.05), ncol=5, frameon=False, prop={'size': 15})
  ax[2].set_title('$p(x,y)$', fontsize = 20)
  ax[2].tick_params(labelsize=15)
  plt.suptitle(title, fontsize=24)
  #dirpath = "C:\\Users\\itopo\\Documents\\Marina\\NeuralNetwork-Project\\PINN\\PINN-NS\\Plots\\Solutions"
  dirpath = os.path.join(os.path.dirname(__file__), "Plots", "Solutions")
  os.makedirs(dirpath, exist_ok=True)
  fname = os.path.join(dirpath, f"solution_density.png")
  #plt.savefig(fname, bbox_inches='tight')
  plt.show()

# CUDA support
if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')