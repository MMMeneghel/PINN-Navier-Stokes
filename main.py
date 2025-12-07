from NNClasses import *
import time
import os


############################################# Impoting Data #######################################################
#input_path = "C:\\Users\\itopo\\Documents\\Marina\\NeuralNetwork-Project\\PINN\\PINN-NS\\InputData"
input_path = os.path.join(os.path.dirname(__file__), "InputData")
input_file = "test.json"
input_data = os.path.join(input_path, input_file)

with open(input_data) as myFile:
    mathematica_data = json.load(myFile)

# physics informed neural network f(x, t)
Interval = to_float(mathematica_data["Properties"]["Interval"])
rho = to_float(mathematica_data["Properties"]["density"])
mu = to_float(mathematica_data["Properties"]["viscosity"])
#f_type = mathematica_data["Properties"]["f"]

if("u_x0") in mathematica_data["BCs_ICs"]: u_x0 = to_float(mathematica_data["BCs_ICs"]["u_x0"])
else: u_x0 = None
if("u_xL") in mathematica_data["BCs_ICs"]: u_xL = to_float(mathematica_data["BCs_ICs"]["u_xL"])
else: u_xL = None
if("u_t0") in mathematica_data["BCs_ICs"]: u_t0 = to_float(mathematica_data["BCs_ICs"]["u_t0"])
else: u_t0 = None
if("du_dx0") in mathematica_data["BCs_ICs"]: du_dx0 = to_float(mathematica_data["BCs_ICs"]["du_dx0"])
else: du_dx0 = None

def f(x:torch.Tensor, y:torch.Tensor):
    term1 = -9.09495e-16 * torch.exp(-0.0394769 * x) * torch.cos(2 * np.pi * y)
    term2 = -5.69206e-18 * torch.exp(-0.0394769 * x) * torch.sin(2 * np.pi * y)
    f_val = torch.cat((term1, term2), dim=0)
    return f_val

def f_numpy(x:np.ndarray):
    x_t = torch.tensor(x, dtype=torch.float32).reshape(-1, 1)
    return f(x_t).detach().cpu().numpy().flatten()

############################################# Initial Configurations #######################################################
# Dynamic-Bar PDE Parameters
def physics_infos(): 
  return rho, mu, f

#Boundary/Initial Conditions
def net_bc(model:PINN_NavierStokes):
    bc_res_list = []
    n_bc = 300

    t0 = torch.linspace(0, Interval, n_bc, device=device).view(-1, 1).requires_grad_(True) # time points for BCs

    # left boundary u_x0
    if u_x0 is not None:
        x0 = torch.zeros_like(t0).requires_grad_(True)
        u_x0_pred_scaled = model.net_u(x0, t0)
        u_x0_scaled = torch.tensor(model.scales.u_phys_to_scaled(u_x0), dtype=torch.float32, device=device).unsqueeze(-1)
        bc_res_list.append(u_x0_pred_scaled - u_x0_scaled)

    # right boundary u_xL
    if u_xL is not None:
        xL = L * torch.ones_like(t0).requires_grad_(True)
        u_xL_pred_scaled = model.net_u(xL, t0)
        u_xL_scaled = torch.tensor(model.scales.u_phys_to_scaled(u_xL), dtype=torch.float32, device=device).unsqueeze(-1)
        bc_res_list.append(u_xL_pred_scaled - u_xL_scaled)

    # initial condition u_t0 
    if u_t0 is not None:
        x_init = torch.linspace(0, L, n_bc, device=device).view(-1, 1).requires_grad_(True) # spatial points for ICs
        t_init = torch.zeros_like(x_init)
        u_t0_pred = model.net_u(x_init, t_init)
        u_t0_scaled = torch.tensor(model.scales.u_phys_to_scaled(u_t0), dtype=torch.float32, device=device).unsqueeze(-1)
        bc_res_list.append(u_t0_pred - u_t0_scaled)

    if len(bc_res_list) == 0:
        # No BCs provided: return zero residual (so BC loss = 0)
        return torch.zeros((1,1), device=device)
    else:
        return torch.cat(bc_res_list, dim=0)
    
# Exact solution data set
x = np.array(to_float(mathematica_data["x"])).flatten()[:,None]
y = np.array(to_float(mathematica_data["y"])).flatten()[:,None]
t = np.array(to_float(mathematica_data["t"])).flatten()[:,None]
U = np.array(to_float(mathematica_data["u"]))
u = U[:,:,0]
v = U[:,:,1]
p = U[:,:,2]

X, Y = np.meshgrid(x,y)
# Given two one-dimensional arrays, x and y, np.meshgrid(x, y) returns two 2-D arrays, X and Y.
# The array X contains the x-coordinates of all points on the grid, with x values repeated row-wise.
# The array Y contains the y-coordinates of all points on the grid, with y values repeated column-wise.

X_star = np.hstack((X.flatten()[:,None], Y.flatten()[:,None])) # stack arrays horizontally (into columns)
U_star = np.hstack((u.flatten()[:,None], v.flatten()[:,None], p.flatten()[:,None])) #U.flatten()[:,None]

# Domain bounds
Xmin = X_star.min(0) 
Xmax = X_star.max(0)

############################################# Training on Noisy Data #######################################################

#plot_solution(X_star, [u, v, p])
# Training data set
nSamples = 2000
noise = 0.0002 # noise level 
sample = np.random.choice(X_star.shape[0], nSamples, replace=False) # generating nSamples random samples from the input data set X
X_train = X_star[sample,:]
U_train = U_star[sample,:] #+ np.random.uniform(-noise,noise,nSamples) # Adding some noise
# u_train = u_train + noise*np.std(u_train)*np.random.randn(u_train.shape[0], u_train.shape[1])
density_plot(X_star, U_star, X_train) # Plotting the training data points #! Transform to plot each solution

# Neural Network Architecture
nLayers = 1
nNeurons = 100
nEpochs = 2000
nCollocations = 20000
learning_rate = 0.001
NN_infos = [2, nNeurons, 3, nLayers, nEpochs, learning_rate] # input_size, hidden_size, output_size, depth, epochs, learning_rate
#layers = [2, 30, 30, 30, 30, 1]

print(f"Neural Network Info: \n\t Number of Neurons: {nNeurons} \n\t Number of Layers: {nLayers} \n\t Epochs: {nEpochs} \n\t Learning Rate: {learning_rate}")

# Training
model = PINN_NavierStokes(X_train, U_train, NN_infos, Xmin, Xmax, pde=physics_infos, weight_pde=2.0)
initial_time = time.time()
losses, losses_Data, losses_PDE, losses_BC = model.train(nCollocations)
end_time = time.time()
total_time = end_time - initial_time

print(f"Training Time: {total_time:.3f} s")

plot_loss(losses)
# plot_loss(losses_PDE, title="PDE Loss")
# plot_loss(losses_Data, title="Data Loss")
# plot_loss(losses_BC, title="BC Loss")

# Prediction (physical)
U_pred = model.predict(X_star)
u_pred = U_pred[:,0]
v_pred = U_pred[:,1]
p_pred = U_pred[:,2]
u_pred = griddata(X_star, u_pred.flatten(), (X, Y), method='cubic')
v_pred = griddata(X_star, v_pred.flatten(), (X, Y), method='cubic')
p_pred = griddata(X_star, p_pred.flatten(), (X, Y), method='cubic')
error_u = np.linalg.norm(u.flatten()-u_pred.flatten(),2)/np.linalg.norm(u.flatten(),2) #!  change to each solution
print(f"Relative L2 error (u): {error_u:.3e}")

# Estimate rho and mu
rho_est = model.rho.item()
mu_est = model.mu.item()
print(f"Estimated rho: {rho_est:.3f}, true rho: {rho:.3f}")
print(f"Estimated mu: {mu_est:.3f}, true mu: {mu:.3f}")
error_rho = abs(rho_est - rho) / abs(rho)
error_mu = abs(mu_est - mu) / abs(mu)
print(f"Relative error in rho: {error_rho:.3e}")
print(f"Relative error in mu: {error_mu:.3e}")

plot_predictions(X_star, U_pred)
density_plot(X_star, U_pred, X_train)
############################################# Plotting Results #######################################################
# fig = plt.figure(figsize=(9, 10)) # Creates a new empty figure (the canvas)
# ax = fig.add_subplot(111) # Adds a single subplot (an Axes object) to the figure, 1 row, 1 column, 1 subplot

# # Displays a 2D array (U_pred.T) as a colored image
# h = ax.imshow(U_pred, interpolation='nearest', cmap='rainbow', 
#               extent=[x.min(), x.max(), t.min(), t.max()],
#               origin='lower', aspect='auto')

# # Colorbar axes configs
# divider = make_axes_locatable(ax) # “attach” new axes next to an existing one (used for colorbars).
# cax = divider.append_axes("right", size="5%", pad=0.10) # Creates a new vertical axis to the right side, with spacing pad
# cbar = fig.colorbar(h, cax=cax) # Creates a colorbar showing the mapping between colors and values.
# cbar.ax.tick_params(labelsize=15)

# # Plot training data points
# ax.plot(X_train[:,0], X_train[:,1], 'kx', label = f'Data ({nSamples} points)',
#         markersize = 4, clip_on = False, alpha=.5)

# ax.set_xlabel('$x$', size=20)
# ax.set_ylabel('$t$', size=20)
# ax.legend(loc='upper center', bbox_to_anchor=(0.9, -0.05), ncol=5, frameon=False, prop={'size': 15})
# ax.set_title('$u(x,t)$', fontsize = 20)
# ax.tick_params(labelsize=15)

# plt.show()