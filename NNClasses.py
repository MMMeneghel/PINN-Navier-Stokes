from utils import *
from ScalesClass import Scales

############################################# Neural Network Classe #######################################################
# Deep Neural Network
class NN(nn.Module):
  def __init__(
      self,
      input_size,
      hidden_size,
      output_size,
      depth,
      layer_list = None,
      act=torch.nn.Tanh):
      super(NN, self).__init__()

      if layer_list:
        self.depth = len(layer_list) - 1
      else:
        self.depth = depth  
      self.activation = act  

      if layer_list:
        layers = list()
        for i in range(self.depth - 1):
          layers.append(('layer_%d' % i, torch.nn.Linear(layer_list[i], layer_list[i+1])))
          layers.append(('activation_%d' % i, self.activation()))
        layers.append(('layer_%d' % (self.depth - 1), torch.nn.Linear(layer_list[-2], layer_list[-1])))

      else:
        layers = [('input', torch.nn.Linear(input_size, hidden_size))]
        layers.append(('input_activation', act()))
        for i in range(self.depth):
            layers.append(('hidden_%d' % i, torch.nn.Linear(hidden_size, hidden_size)))
            layers.append(('activation_%d' % i, act()))
        layers.append(('output', torch.nn.Linear(hidden_size, output_size)))  
      
      layerDict = OrderedDict(layers) # built-in dictionary dict that remembers the order in which keys are inserted.
      self.layers = torch.nn.Sequential(layerDict) # sequential composition of other nn.Module objects. Modules are added to nn.Sequential in the order they are passed in the constructor, either as separate arguments or within an OrderedDict.  
  
  def forward(self, x):
      out = self.layers(x)
      return out
  

############################################# PINN Classe #######################################################
# Data-driven Solutions
# Data-driven Discovery

class PINN_NavierStokes():
  def __init__(self, X:np.ndarray, U:np.ndarray, 
               NN_infos:list, 
               Xmin, Xmax, layers=None, 
               loss_f=nn.MSELoss(), pde=None, weight_pde=1.0, bc=None, weight_bc=0.0):
      
      # Boundaries
      self.Xmin = np_to_th(Xmin).to(device)
      self.Xmax = np_to_th(Xmax).to(device)  
      self.x_min, self.y_min = self.Xmin[0], self.Xmin[1]
      self.x_max, self.y_max = self.Xmax[0], self.Xmax[1]
      # self.x_min, self.y_min, self.t_min = self.Xmin[0], self.Xmin[1], self.Xmin[2]
      # self.x_max, self.y_max, self.t_max = self.Xmax[0], self.Xmax[1], self.Xmax[2]

      # Data
      self.x = np_to_th(X[:, 0:1]).requires_grad_(True).to(device)
      self.y = np_to_th(X[:, 1:2]).requires_grad_(True).to(device)
      # self.t = np_to_th(X[:, 2:3]).requires_grad_(True).to(device)
      self.t = torch.zeros_like(self.x).requires_grad_(True).to(device)  #! assuming steady-state for Navier-Stokes
  
      self.u = np_to_th(U[:, 0:1]).to(device)
      self.v = np_to_th(U[:, 1:2]).to(device)
      self.p = np_to_th(U[:, 2:3]).to(device)

      # Deep neural networks for u_scaled
      self.model = NN(NN_infos[0], NN_infos[1], NN_infos[2], NN_infos[3], layers)
      self.pde = pde
      if self.pde is not None:
        self.rho, self.mu, self.f_func = self.pde()
      self.bc = bc
      self.loss_f = loss_f
      self.weight_pde = weight_pde
      self.weight_bc = weight_bc

      # Defining learnable parameters
      self.rho = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32, device=device, requires_grad=True)) # density parameter
      self.mu = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32, device=device, requires_grad=True)) # viscosity parameter
      self.model.register_parameter("rho", self.rho) 
      self.model.register_parameter("mu", self.mu)
      #self.net_params = list(self.model.parameters()) + [self.rho, self.mu]

      # Optimizers
      self.epochs = NN_infos[4]
      self.optim_Adam = torch.optim.Adam(self.model.parameters(), lr = NN_infos[5])
      self.optim_LBFGS = torch.optim.LBFGS(
          self.model.parameters(),
          lr=1.0,
          max_iter=5000,
          max_eval=50000,
          history_size=50,
          tolerance_grad=1e-9,
          tolerance_change=1e-12, 
          line_search_fn="strong_wolfe") 
  
  # def build_p(self):
  #   return nn.Sequential(
  #          nn.Linear(1, 32),
  #          nn.Tanh(),
  #          nn.Linear(32, 32),
  #          nn.Tanh(),
  #          nn.Linear(32, 1))
     

  def net_u(self, x, y):
    U = self.model(torch.cat([x, y], dim=1)) # concatenate into model inputs
    return U
  
  # PDE residual in adimensional variables
  def net_physics(self, x, y, t): 
    """
    Compute PDE residual 
    """
    rho = self.rho
    mu = self.mu
    U = self.net_u(x, y)
    u = U[:, 0:1]
    v = U[:, 1:2] 
    p = U[:, 2:3]
     
    dudt = 0 #grad(u, t)
    dvdt = 0 #grad(v, t)
    dudx = grad(u, x)
    dudy = grad(u, y)
    dvdx = grad(v, x)
    dvdy = grad(v, y)
    d2udx2 = grad(dudx, x) 
    d2udy2 = grad(dudy, x)
    d2vdx2 = grad(dvdx, x)
    d2vdy2 = grad(dvdy, x)

    dpdx = grad(p, x)
    dpdy = grad(p, y)

    pde_res_u = rho*(dudt + (u*dudx + v*dudy)) + dpdx - mu*(d2udx2 + d2udy2) - self.f_func(x, y)[0]
    pde_res_v = rho*(dvdt + (u*dvdx + v*dvdy)) + dpdy - mu*(d2vdx2 + d2vdy2) - self.f_func(x, y)[1]
    return pde_res_u, pde_res_v
     
  
  def compute_losses(self, nCollocation): 
      """
      Compute data loss, PDE loss and BC loss with consistent collocation sampling.
      """

      # Pre-generate uniform collocation points
      x_min_f = float(self.x_min.detach().cpu().item())
      x_max_f = float(self.x_max.detach().cpu().item())
      y_min_f = float(self.y_min.detach().cpu().item())
      y_max_f = float(self.y_max.detach().cpu().item())
      #t_min_f = float(self.t_min.detach().cpu().item())
      #t_max_f = float(self.t_max.detach().cpu().item())
      x_colloc_np = np.random.uniform(x_min_f, x_max_f, size=(nCollocation, 1))
      y_colloc_np = np.random.uniform(y_min_f, y_max_f, size=(nCollocation, 1))
      #t_colloc_np = np.random.uniform(t_min_f, t_max_f, size=(nCollocation, 1))
      x_colloc = np_to_th(x_colloc_np).requires_grad_(True).to(device)
      y_colloc = np_to_th(y_colloc_np).requires_grad_(True).to(device)
      #t_colloc = np_to_th(t_colloc_np).requires_grad_(True).to(device)

      # Data loss (observations)
      U_pred = self.net_u(self.x, self.y)
      u_pred = U_pred[:, 0:1]
      v_pred = U_pred[:, 1:2]
      loss_data = torch.mean((u_pred - self.u)**2 + (v_pred - self.v)**2)
      #loss_data = self.loss_f(U, self.u)

      # PDE loss
      loss_pde = torch.tensor(0.0).to(device)
      if self.pde is not None:
        t_colloc = torch.zeros_like(x_colloc).to(device)  #! assuming steady-state for Navier-Stokes
        pde_res_u, pde_res_v = self.net_physics(x_colloc, y_colloc, t_colloc)  
        loss_pde = torch.mean(pde_res_u**2 + pde_res_v**2)

      # BC loss
      loss_bc = torch.tensor(0.0).to(device)
      if self.bc is not None:
        bc_res = self.bc(self)
        loss_bc = torch.mean(bc_res**2)

      total = loss_data + self.weight_pde * loss_pde + self.weight_bc * loss_bc

      return total, loss_data, loss_pde, loss_bc
     
  
  def train(self, nCollocation):
      self.model.train() # Set model to training mode

      losses = []  
      losses_Data = []
      losses_PDE = []
      losses_BC = []
      
      for epoch in range(self.epochs):
          
        # Compute Losses
        total_loss, lossData, lossPDE, lossBC = self.compute_losses(nCollocation)

        # Optimizer and Backward
        self.optim_Adam.zero_grad()
        total_loss.backward()
        self.optim_Adam.step()

        losses.append(total_loss.item()) 
        losses_Data.append(lossData.item())
        losses_BC.append(lossBC.item())
        losses_PDE.append(lossPDE.item())

        if epoch % 100 == 0:
          rho = self.rho.item()
          mu = self.mu.item()
          print(f"Epoch {epoch}/{self.epochs}:")
          print(f"Loss Data {lossData.item():.3e} | Loss PDE: {lossPDE.item():.3e} | Loss BC: {lossBC:.5f}")
          print(f"Total Loss: {total_loss.item():.3e} | rho: {rho:.5f} | mu: {mu:.5f}")
              
      # captures collocation points
      def loss_func():
        self.optim_LBFGS.zero_grad()
        total_loss, *_ = self.compute_losses(nCollocation)
        total_loss.backward()
        return total_loss
      
      print("Refinament with L-BFGS...")
      self.optim_LBFGS.step(loss_func) 

      return losses, losses_Data, losses_PDE, losses_BC 
  
  def predict(self, X):
      x = np_to_th(X[:, 0:1]).requires_grad_(True).to(device)
      y = np_to_th(X[:, 1:2]).requires_grad_(True).to(device)
      #t = np_to_th(X[:, 2:3]).requires_grad_(True).to(device)  

      self.model.eval() # Set to Evaluation mode

      with torch.no_grad():
        u = self.net_u(x, y)
      u = u.detach().cpu().numpy()
      return u