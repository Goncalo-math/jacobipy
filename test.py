import matplotlib.pyplot as plt
from jacobipy.examples import *
import sympy as sp
import numpy as np
from jacobipy.phi_integrator import PHIntegrator


"""
Two dimensional Jacobi
"""
j = jacobi_two_dimensional()

p = j.poissonization()

coords = p.coords

mom_coords  = sp.symbols(f'p0:{len(coords)}')

delta = mom_coords[2] + (coords[0]*mom_coords[0] + coords[1]*mom_coords[1])/(2*coords[2])
lamb = sp.sqrt(1+ (coords[1]*mom_coords[0]-coords[0]*mom_coords[1])/coords[2])

alpha = sp.Matrix([lamb*(coords[0]*sp.cos(delta)- coords[1]*sp.sin(delta)),
                lamb*(coords[0]*sp.sin(delta)+coords[1]*sp.cos(delta)),
                 coords[2]-coords[0]*mom_coords[1] + coords[1]*mom_coords[0]])

beta = alpha.xreplace({m: -m for m in mom_coords})

# alpha, beta, mom_coords = p.bi_realization(4)

H = coords[-1]*sp.cos(coords[0])*sp.sin(coords[1])

S = p.compute_S_coefficients(H, alpha, mom_coords, 5)

x0 = [1, 1, 1]
epsilon = 1

solver_2d = PHIntegrator(coords, mom_coords, S, alpha, beta)

time, solution = solver_2d.integrate(x0, (0, np.pi), 0.01, epsilon)

fig= plt.figure()
plt.plot(solution[:,0], solution[:,1])
plt.title("Jacobi Lotka-Volterra")
plt.xlabel("$x$")
plt.ylabel("$y$")

plt.show()



"""
Three dimensional Jacobi
"""
# j = jacobi_three_dimensional()

# p = j.poissonization()

# coords = p.coords

# mom_coords = sp.symbols(f'p0:{len(coords)}')

# c2 = coords[-1]**2 * coords[1]
# c3 = coords[-1]**2 * coords[2]
# alpha_t = coords[-1] - mom_coords[0]/2

# alpha = sp.Matrix([coords[0] + mom_coords[-1]/2 - (coords[1]*mom_coords[1]+coords[2]*mom_coords[2])/coords[-1] ,
#                    c2/alpha_t**2 , c3/alpha_t**2 , alpha_t ])

# beta = alpha.xreplace({m: -m for m in mom_coords})

# #alpha, beta, mom_coords = p.bi_realization(4)

# H = coords[-1]*(sum(xi**2 for xi in coords[0:-1]))

# S = p.compute_S_coefficients(H,alpha, mom_coords, 6)

# solver_3d = PHIntegrator(coords, mom_coords, S, alpha, beta)

# x0 = [-1, 1, 1, 1]
# epsilon = 0.1

# time, solution = solver_3d.integrate(x0, (0,3), 0.1, epsilon)

# fig_sol = plt.figure(figsize=(7, 7))
# ax_sol = fig_sol.add_subplot(111, projection='3d')

# ax_sol.plot(solution[:, 0], solution[:, 1], solution[:, 2])
# ax_sol.set_title("Numerical trajectory")
# ax_sol.grid()
# ax_sol.set_xlabel("$x_1$")
# ax_sol.set_ylabel("$x_2$")
# ax_sol.set_zlabel("$x_3$")

# plt.show()


"""
Four dimensional Jacobi
"""
# j = jacobi_four_dimensional()

# p = j.poissonization()

# coords = p.coords

# alpha, beta, mom_coords = p.bi_realization(3)

# H = coords[-1]*(sp.cos(coords[0]) + sp.sin(coords[2]) + coords[1] + coords[3])

# S = p.compute_S_coefficients(H, alpha, mom_coords,4)

# x0 = [1, np.pi/4, 1, -0.2, 1]
# epsilon = 0.1

# solver_4d = PHIntegrator(coords, mom_coords, S, alpha, beta)

# time, solution = solver_4d.integrate(x0, (0,4*np.pi), 0.001, epsilon)

# fig= plt.figure()
# plt.plot(solution[:,0], solution[:,2])
# plt.title("Jacobi 4D")
# plt.xlabel("$x_1$")
# plt.ylabel("$y_1$")

# plt.show()


"""
Damped harmonic oscillator
"""
# j = contact(1)

# p = j.poissonization()

# coords = p.coords

# mom_coords = sp.symbols(f'p0:{len(coords)}')

# alpha = sp.Matrix([coords[0] - mom_coords[1]/(2*coords[-1]), (coords[-1]*coords[1] + mom_coords[0]/2)/(coords[-1]-mom_coords[2]/2),
#                   coords[2] + mom_coords[-1]/2 - coords[1]*mom_coords[1]/(2*coords[-1]), coords[-1] - mom_coords[2]/2])

# beta = alpha.xreplace({m: -m for m in mom_coords})


# #alpha, beta, mom_coords = p.bi_realization(4)


# gamma = -0.05
# H = 0.5*coords[-1]*(coords[0]**2 + coords[1]**2 + gamma*coords[2])

# S = p.compute_S_coefficients(H, alpha, mom_coords, 5)
# print(S)

# x0 = [1, 0, 0, 1]
# epsilon = 0.1

# solver_dhp = PHIntegrator(coords, mom_coords, S, alpha, beta)

# time, solution = solver_dhp.integrate(x0, (0,10), 0.2, epsilon)

# fig, axi = plt.subplots(1,3)

# axi[0].plot(time, solution[:,0])
# axi[1].plot(time, solution[:,1])
# axi[2].plot(time, solution[:,2])

# long_time, long_sol = solver_dhp.integrate(x0, (0,100), 0.2, epsilon)

# error_H = np.zeros([len(long_time),1])

# H_f = sp.lambdify([coords], H, modules="numpy", cse=True)

# def H_num(x):
#     return float(H_f(x))

# H_0 = H_num(x0)

# for k in range(1,len(long_time)):
#     error_H[k] = (H_0 - H_num(long_sol[k,:]))/long_time[k]

# fig, (ax1) = plt.subplots(1)
# ax1.plot(long_time, error_H)
# ax1.set_title('Hamiltnian difference')
# ax1.set_xlabel("Time")


# plt.show()



"""
Jacobi Lotka-Volterra
"""
# a = 1
# d = -2
# f = 1
# j = jacobi_Lotka_Volterra(a, d, f)

# p = j.poissonization()

# coords = p.coords

# alpha, beta, mom_coords = p.bi_realization(3)

# H = coords[-1]*(coords[0]-3*sp.log(coords[0]) + coords[1] -4*sp.log(coords[1]))

# S = p.compute_S_coefficients(H,alpha, mom_coords,3)

# x0 = [4, 11.5, 1]
# epsilon = 0.1

# solver_jlv = PHIntegrator(coords, mom_coords, S, alpha, beta)

# time, solution = solver_jlv.integrate(x0, (0, 2.2), 0.02, epsilon)

# fig= plt.figure()
# plt.plot(solution[:,0], solution[:,1])
# plt.title("Jacobi Lotka-Volterra")
# plt.xlabel("$x_1$")
# plt.ylabel("$x_2$")

# long_time, long_solution = solver_jlv.integrate(x0=[4,5,1], tspan=(0,200), h= 0.02, epsilon_value=epsilon)

# C = (coords[-1]**a)*(coords[0]**f)*(coords[1]**(-d))

# error_C = np.zeros([len(long_time),1])
# error_H = np.zeros([len(long_time),1])

# H_f = sp.lambdify([coords], H, modules="numpy", cse=True)
# C_f = sp.lambdify([coords], C, modules="numpy", cse=True)

# def H_num(x):
#     return float(H_f(x))

# def C_num(x):
#     return float(C_f(x))


# C_0 = C_num(x0)
# H_0 = H_num(x0)

# for k in range(len(long_time)):
#     error_C[k] = C_0 - C_num(long_solution[k,:])
#     error_H[k] = H_0 - H_num(long_solution[k,:])

# fig, (ax1, ax2) = plt.subplots(1,2)
# ax1.plot(long_time, error_H)
# ax1.set_title('Hamiltnian difference')
# ax2.plot(long_time, error_C)
# ax2.set_title('C difference')

# ax1.set_xlabel("Time")
# ax2.set_xlabel("Time")


# plt.show()


"""
Rigid Body rotation
"""
# j = jacobi_Rigid_Body(a=(0.2, 0.2, -0.4), d=(0.1, 0.1, 0.1))


# p = j.poissonization()


# coords = p.coords

# alpha, beta, mom_coords = p.bi_realization(1)


# I1, I2, I3 = 5, 10, 10

# H = 0.5*coords[-1]*((I2+I3)*coords[0]**2 + (I1+I3) *
#                     coords[1]**2 + (I1+I2)*coords[2]**2)

# S = p.compute_S_coefficients(H, alpha, mom_coords, 3)

# x0 = [1, 1, 1, 1]
# epsilon = 0.1

# solver = PHIntegrator(coords, mom_coords, S, alpha, beta)

# time, solution = solver.integrate(x0=x0, tspan=(0, 2), h=0.4, epsilon_value=epsilon )


# fig_sol = plt.figure(figsize=(7, 7))
# ax_sol = fig_sol.add_subplot(111, projection='3d')

# ax_sol.plot(solution[:, 0], solution[:, 1], solution[:, 2])
# ax_sol.set_title("Numerical trajectory")
# ax_sol.grid()
# ax_sol.set_xlabel("$x_1$")
# ax_sol.set_ylabel("$x_2$")
# ax_sol.set_zlabel("$x_3$")


# ## Long time preservation
# long_time, long_solution = solver.integrate(x0=x0, tspan=(0, 100), h=5e-3, epsilon_value=epsilon )

# C1 = coords[0]**2 + coords[1]**2 + coords[2]**2
# C2 = sp.log(coords[3]) -0.4*0.5*coords[1]**2 - 0.2*0.5*coords[2]**2 + 0.1*coords[0] - 0.1*coords[1] + 0.1*coords[2]

# error_C1 = np.zeros([len(long_time),1])
# error_C2 = np.zeros([len(long_time),1])
# error_H = np.zeros([len(long_time),1])

# H_f = sp.lambdify([coords], H, modules="numpy", cse=True)
# C1_f = sp.lambdify([coords], C1, modules="numpy", cse=True)
# C2_f = sp.lambdify([coords], C2, modules="numpy", cse=True)

# def H_num(x):
#     return float(H_f(x))

# def C1_num(x):
#     return float(C1_f(x))

# def C2_num(x):
#     return float(C2_f(x))

# C1_0 = C1_num(x0)
# C2_0 = C2_num(x0)
# H_0 = H_num(x0)

# for k in range(len(long_time)):
#     error_C1[k] = C1_0 - C1_num(long_solution[k,:])
#     error_C2[k] = C2_0 - C2_num(long_solution[k,:])
#     error_H[k] = H_0 - H_num(long_solution[k,:])

# fig, (ax1, ax2, ax3) = plt.subplots(1,3)
# ax1.plot(long_time, error_H)
# ax1.set_title('Hamiltnian difference')
# ax2.plot(long_time, error_C1)
# ax2.set_title('C1 difference')
# ax3.plot(long_time, error_C2)
# ax3.set_title('C2 difference')

# ax2.set_xlabel("Time")

# plt.show()


