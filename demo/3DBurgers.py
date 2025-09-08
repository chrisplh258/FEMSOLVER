from mpi4py import MPI
from petsc4py.PETSc import ScalarType

import numpy as np

import ufl
from dolfinx import fem, mesh, io
from dolfinx.mesh import CellType, GhostMode
from ufl import dx, grad, inner

import sys
from pathlib import Path

# -----------------------------------------------------------------------------
# Local project modules (expects src/ next to this file's parent)
# -----------------------------------------------------------------------------
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from Pdesolver import AdvectionPDE          # problem wrapper (assembly, dt, viscosity, BDF)
from Visualizer import Visualizer            # lightweight plotting helper (may be 2D-only)
from RungeKutta import RungeKutta            # SSPRK(5,4) time-stepping

rank = MPI.COMM_WORLD.rank  # for rank-0 logging

# Ensure output directory exists
out_dir = Path("results_burgers3D")
out_dir.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Mesh and function space (3D box)
# -----------------------------------------------------------------------------
# 3D hexahedral mesh on the box [-0.25, 1.75]^3
msh = mesh.create_box(
    comm=MPI.COMM_WORLD,
    points=((-0.25, -0.25, -0.25), (1.75, 1.75, 1.75)),
    n=(64, 64, 64),
    cell_type=CellType.hexahedron,
    ghost_mode=GhostMode.none,
)

# Continuous Lagrange elements of degree 1
degree = 1
V = fem.functionspace(msh, ("Lagrange", degree))

# -----------------------------------------------------------------------------
# Boundary conditions: homogeneous Dirichlet on the outer cube
# -----------------------------------------------------------------------------
tdim = msh.topology.dim
fdim = tdim - 1  # facet dimension

def on_cube_boundary(x, tol=1e-14):
    return np.logical_or.reduce((
        np.isclose(x[0], -0.25, atol=tol),
        np.isclose(x[0],  1.75, atol=tol),
        np.isclose(x[1], -0.25, atol=tol),
        np.isclose(x[1],  1.75, atol=tol),
        np.isclose(x[2], -0.25, atol=tol),
        np.isclose(x[2],  1.75, atol=tol),
    ))

facets = mesh.locate_entities_boundary(msh, fdim, on_cube_boundary)
dofs   = fem.locate_dofs_topological(V, fdim, facets)
bc     = fem.dirichletbc(ScalarType(0), dofs, V)

# -----------------------------------------------------------------------------
# Unknowns, auxiliaries, and initial condition
# -----------------------------------------------------------------------------
uh  = fem.Function(V)  # current solution u^n
udt = fem.Function(V)  # time-derivative estimate (for BDF bootstrap/viscosity)
u1  = fem.Function(V)  # previous solution u^{n-1}
u2  = fem.Function(V)  # solution two steps back u^{n-2}
mu  = fem.Function(V)  # artificial viscosity field

# Give fields explicit names so ParaView sees them
uh.name = "u"
mu.name = "mu"

# Initial condition: piecewise constant cube centered at (1,1,1)
uh.interpolate(
    lambda x: np.where(
        (np.abs(x[0] - 1.0) <= 0.5) &
        (np.abs(x[1] - 1.0) <= 0.5) &
        (np.abs(x[2] - 1.0) <= 0.5),
        1.0, -0.75
    )
)
uh.x.scatter_forward()  # ensure ghost values are updated

# Final time and CFL target for adaptive time step selection
T   = 0.6
CFL = 0.2

# -----------------------------------------------------------------------------
# Variational forms
# -----------------------------------------------------------------------------
# Trial/Test symbols
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)

# Mass matrix: ∫ u v dx
a = u * v * dx

# Nonlinear advection-diffusion (Burgers-type) semi-discrete RHS:
#   u_t + u u_x + u u_y + u u_z = ∇·(mu ∇u)
# Weak form: ∫ [ -u u_x v - u u_y v - u u_z v - mu ∇u·∇v ] dx
L = (-uh * uh.dx(0) * v * dx
     - uh * uh.dx(1) * v * dx
     - uh * uh.dx(2) * v * dx
     - mu * inner(grad(uh), grad(v)) * dx)

# Residual magnitude used by viscosity/step control:
#   |u_t + u u_x + u u_y + u u_z| tested against v
Lres = abs(udt + uh * uh.dx(0) + uh * uh.dx(1) + uh * uh.dx(2)) * v * dx

# Start with zero artificial viscosity (it will be recomputed adaptively)
mu.x.array[:] = 0.0
mu.x.scatter_forward()

# -----------------------------------------------------------------------------
# PDE wrapper and time integrator
# -----------------------------------------------------------------------------
PDE = AdvectionPDE(a, L, Lres, uh, bcs=[bc], correction=1)
RK = RungeKutta(PDE)  # SSPRK(5,4)

# -----------------------------------------------------------------------------
# Time loop bookkeeping
# -----------------------------------------------------------------------------
t   = 0.0
N   = 0          # number of completed steps
dt  = 0.0        # initial guess (will be overwritten)
dt1 = 0.0        # previous dt
dt2 = 0.0        # dt from two steps back

# -----------------------------------------------------------------------------
# Output (ParaView): write u and mu over time
# -----------------------------------------------------------------------------
with io.VTKFile(msh.comm, str(out_dir / "fields.pvd"), "w") as vtk:
    vtk.write_mesh(msh)
    vtk.write_function(uh, t=t)   # write u at t=0
    vtk.write_function(mu, t=t)

    # Main time-integration loop
    while t < T - 1.0e-7:

        # Compute stable dt from current field (flux_prime ~ wave speeds)
        dt = PDE.compute_dt(flux_prime=[uh, uh, uh], currenttime=t, finaltime=T, cfl=CFL)

        # After two steps, estimate time derivative and recompute viscosity
        if N >= 2:
            PDE.compute_BDF(udt, uh, u1, u2, dt1, dt2)
            PDE.compute_viscosity(uh, mu, flux_prime=[uh, uh, uh])

        N += 1

        # Shift solution history: u2 <- u1 <- uh
        u2.x.array[:] = u1.x.array[:]
        u1.x.array[:] = uh.x.array[:]
        u1.x.scatter_forward()
        u2.x.scatter_forward()

        # Slide stored time steps
        dt2 = dt1
        dt1 = dt

        # Advance one SSPRK(5,4) step
        uh = RK.SSPRK54(uh, dt)

        # Advance physical time, write viscosity snapshot, log progress
        t += dt
        vtk.write_function(uh, t=t)   # write u each step
        vtk.write_function(mu, t=t)
        if rank == 0:
            print(f"current time: {t:.6f}, time step: {dt:.6e}")

# -----------------------------------------------------------------------------
# Quick visualization
# -----------------------------------------------------------------------------
# Here we take a horizontal slice of the 3D solution at z ≈ 0.75 and plot u(x,y)
# on that plane using a filled contour plot. This gives a 2D view of the 3D
# field so we can inspect the interior values without ParaView.
# -----------------------------------------------------------------------------

import matplotlib.pyplot as plt

# Choose a plane: here z ~ 0.75
Zslice = 0.75

# Extract all coordinates and values
coords = V.tabulate_dof_coordinates().reshape((-1, 3))
values = uh.x.array

# Filter to nodes close to Zslice
mask = np.isclose(coords[:, 2], Zslice, atol=1e-6)
x = coords[mask, 0]
y = coords[mask, 1]
uvals = values[mask]

plt.tricontourf(x, y, uvals, levels=50, cmap="coolwarm")
plt.colorbar(label="u")
plt.xlabel("x")
plt.ylabel("y")
plt.title(f"Slice at z={Zslice}")
plt.savefig("slice_z0.75.png", dpi=150)
plt.show()