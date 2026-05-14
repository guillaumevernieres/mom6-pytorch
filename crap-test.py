import torch

from torchzcore import CGridOceanCore, integrate_cgrid_ocean, regular_spherical_cgrid

lon = torch.linspace(0.0, 360.0 - 30.0, 12, dtype=torch.float64)
lat = torch.linspace(-75.0, 75.0, 6, dtype=torch.float64)
cgrid = regular_spherical_cgrid(lon, lat, periodic_x=True)
coriolis = 1.0e-4 * torch.ones_like(cgrid.area_t)
model = CGridOceanCore(cgrid, coriolis)

h = torch.ones((3, lat.numel(), lon.numel()), dtype=torch.float64)
u_face = torch.zeros_like(h)
v_face = torch.zeros((3, lat.numel() + 1, lon.numel()), dtype=torch.float64)
T = torch.full_like(h, 10.0)
S = torch.full_like(h, 35.0)
eta = torch.zeros((lat.numel(), lon.numel()), dtype=torch.float64)
state = tuple(tensor.requires_grad_(True) for tensor in (u_face, v_face, h, T, S, eta))
params = tuple(torch.tensor(value, dtype=torch.float64) for value in (
    0.03, 8.0e-4, 4.0e-4, 1.0e-4, 2.0e-4, 8.0e-4, 9.81
))

out = integrate_cgrid_ocean(model, state, params, steps=3)
loss = sum(tensor.square().mean() for tensor in out)
loss.backward()