# Exudyn control benchmark report

Runs: `roihu-base-Qwen2.5-Coder-3B-Instruct`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-base-Qwen2.5-Coder-3B-Instruct | overall | 0.003 | 0.000 | 0.000 | 0.000 | 0.702 | 0.213 |
| roihu-base-Qwen2.5-Coder-3B-Instruct | test | 0.002 | 0.000 | 0.000 | 0.000 | 0.696 | 0.286 |
| roihu-base-Qwen2.5-Coder-3B-Instruct | test_ood | 0.001 | 0.000 | 0.000 | 0.000 | 0.625 | 0.219 |
| roihu-base-Qwen2.5-Coder-3B-Instruct | train | 0.003 | 0.000 | 0.000 | 0.000 | 0.708 | 0.204 |

## Mean reward per family

| family | roihu-base-Qwen2.5-Coder-3B-Instruct |
|---|---|
| balance | 0.002 |
| double_balance | 0.000 |
| robust_balance | 0.004 |
| swing_up | 0.001 |
| track | 0.002 |
| triple_balance | 0.002 |

## Failure analysis (`roihu-base-Qwen2.5-Coder-3B-Instruct`)

Submission status:

| status | share |
|---|---|
| runtime_error | 38.7% |
| violation | 21.3% |
| init_error | 16.9% |
| fail | 13.2% |
| load_error | 6.7% |
| no_code | 1.8% |
| invalid_action | 1.4% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| runtime_error | 55.1% |
| init_error | 24.1% |
| angle_limit | 18.3% |
| invalid_action | 2.0% |
| cart_limit | 0.5% |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (121)

| rule | count |
|---|---|
| `missing:make_controller` | 106 |
| `import:scipy.optimize` | 10 |
| `private_attr:_construct_system_matrices` | 9 |
| `private_attr:_build_matrices` | 9 |
| `private_attr:_build_A` | 6 |
| `private_attr:_build_B` | 6 |
| `private_attr:_calculate_system_matrices` | 4 |
| `import:scipy.integrate` | 4 |
| `private_attr:_compute_feedback_gain` | 3 |
| `private_attr:_compute_feedforward` | 3 |
| `private_attr:_define_system_matrices` | 2 |
| `private_attr:_compute_dynamics_matrices` | 2 |
| `import:time` | 2 |
| `import:matplotlib.pyplot` | 2 |
| `private_attr:_compute_control` | 2 |
| `private_attr:_estimate_state` | 2 |
| `private_attr:_calculate_matrices` | 2 |
| `private_attr:_calculate_total_mass_matrix` | 1 |
| `private_attr:_calculate_coriolis_matrix` | 1 |
| `private_attr:_calculate_gravity_vector` | 1 |
| `private_attr:_calculate_jacobian` | 1 |
| `private_attr:_calculate_forces` | 1 |
| `syntax_error:line 75` | 1 |
| `private_attr:_update_state` | 1 |
| `private_attr:_compute_control_input` | 1 |
| `private_attr:_kalman_gain` | 1 |
| `private_attr:_state_matrix` | 1 |
| `private_attr:_input_matrix` | 1 |
| `private_attr:_output_matrix` | 1 |
| `private_attr:_observation` | 1 |
| `private_attr:_link_angles` | 1 |
| `private_attr:_state_transition_matrix` | 1 |
| `private_attr:_control_matrix` | 1 |
| `private_attr:_compute_S` | 1 |
| `private_attr:_compute_controller` | 1 |
| `syntax_error:line 69` | 1 |
| `syntax_error:line 61` | 1 |
| `private_attr:_compute_K` | 1 |
| `import:exudyn` | 1 |
| `private_attr:_compute_feedback` | 1 |
| `private_attr:_update_state_estimate` | 1 |
| `private_attr:_control` | 1 |
| `private_attr:_compute_system_matrices` | 1 |
| `syntax_error:line 38` | 1 |
| `private_attr:_compute_state_matrices` | 1 |
| `private_attr:_compute_A` | 1 |
| `private_attr:_compute_B` | 1 |
| `private_attr:_apply_controller` | 1 |

**balance/t0** #0: missing:make_controller

```python
import numpy as np
from scipy.linalg import solve

# Parameters
n_links = 1
cart_mass = 3.0
link_mass = 0.6
link_length = 0.8
gravity = 9.81
max_force = 40.0
dt = 0.02
cart_limit = 1.8
target_x = 0.0
latency_steps = 0

# Constants
g = gravity
L = link_length
m = cart_mass + link_mass
M = link_mass
I = M * L**2 / 12
k = max_force / g

# State space matrices
A = np.array([
    [0, 0, 1, 0],
    [0, 0, 0, 1],
    [-g / M, 0, 0, 0],
    [k / I, 0, 0, 0]
])

B = np.array([[0], [0], [0], [1]])

# Initial state
x0 = np.array([0.0, np.pi / 2, 0.0, 0.0])

# Desired final state
xf = np.array([target_x, np.pi / 2, 0.0, 0.0])

# Controller gains
K = np.linalg.inv(A) @ B

def feedback_control(obs, t):
    # Process noisy observations
    x = obs[:2] + np.random.normal(0, 0.01, size=2)
    x_dot = obs[2] + np.random.normal(0, 0.01, size=2)
    
    # Compute control input
    u = K @ (xf - x)
    
    # Clip the control input
    u = np.clip(u, -max_force, max_force)
    
    return u[0]

# Example 
```

**balance/t0** #1: missing:make_controller

```python
import numpy as np
from scipy.linalg import solve_continuous_are as care

# Nominal parameters
n_links = 1
cart_mass = 3
link_masses = [0.6]
link_lengths = [0.8]
gravity = 9.81
max_force = 40
dt = 0.02
cart_limit = 1.8
target_x = 0
latency_steps = 0

# Pre-compute some constants
g = gravity
m_cart = cart_mass
m_link = link_masses[0]
l = link_lengths[0]

# Calculate the inertia matrix for the system
I_cart = m_cart * l**2 / 12
I_link = 1/3 * m_link * l**2
J = np.array([[I_cart + I_link, 0], [0, I_link]])

# Compute the transfer function from control torque to cart acceleration
# K_p and K_d are gain matrices for the PID controller
K_p = np.array([[0.5], [0.1]])
K_d = np.array([[-0.01], [-0.001]])

# Compute the state-space matrices for the system
A = np.array([[0, 0, 1, 0],
              [0, 0, 0, 1],
              [0, 0, -g/l, 0],
              [0, 0, 0, -g/l]])

B = np.array([[0],
              [0],
              [0],
              [1/l]])

C = np.array([[1, 0, 0, 0],
              [0
```

**balance/t0** #4: private_attr:_calculate_total_mass_matrix, private_attr:_calculate_coriolis_matrix, private_attr:_calculate_gravity_vector, private_attr:_calculate_jacobian, private_attr:_calculate_forces, missing:make_controller

```python
import numpy as np
from scipy.linalg import solve

class InvertedPendulumController:
    def __init__(self, p):
        self.n_links = p['n_links']
        self.cart_mass = p['cart_mass']
        self.link_masses = p['link_masses']
        self.link_lengths = p['link_lengths']
        self.gravity = p['gravity']
        self.max_force = p['max_force']
        self.dt = p['dt']
        self.cart_limit = p['cart_limit']
        self.target_x = p['target_x']
        self.latency_steps = p['latency_steps']

        # Initialize state matrices
        self.M = self._calculate_total_mass_matrix()
        self.C = self._calculate_coriolis_matrix()
        self.G = self._calculate_gravity_vector()

    def _calculate_total_mass_matrix(self):
        total_mass = self.cart_mass + sum(self.link_masses)
        M_cart = self.cart_mass * np.eye(2)
        M_link = np.diag(self.link_masses)
        M = np.block([[M_cart, np.zeros((2, self.n_links))],
                       [np.zeros((self.n_links, 
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**robust_balance/g14** #7 reward 0.113

```python
import numpy as np

def make_controller(p):
    n_links = p['n_links']
    cart_mass = p['cart_mass']
    link_masses = p['link_masses']
    link_lengths = p['link_lengths']
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    cart_limit = p['cart_limit']
    target_x = p['target_x']
    latency_steps = p['latency_steps']

    # Constants
    g = gravity
    link_lengths = np.array(link_lengths)
    link_masses = np.array(link_masses)

    def control(obs, t):
        # Extract observations
        x, th_1, x_dot, th_dot_1 = obs

        # Normalize angles to [-pi, pi]
        th_1 = np.arctan2(np.sin(th_1), np.cos(th_1))

        # Calculate the desired state
        desired_x = target_x
        desired_th_1 = 0

        # Calculate the error
        x_error = desired_x - x
        th_1_error = desired_th_1 - th_1

        # Calculate the control input
        u = max(-max_force, min(max_force, -g * np.sin(th_1)))

        # Apply latency
        if latency_steps > 0:
            u_prev = u
            u = 0
            for _ in range(latency_steps):
                u = u_prev

        return u

    return control

```

**robust_balance/g2** #2 reward 0.049

```python
import numpy as np

def make_controller(p):
    # Load parameters
    n_links = p['n_links']
    cart_mass = p['cart_mass']
    link_masses = p['link_masses']
    link_lengths = p['link_lengths']
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    cart_limit = p['cart_limit']
    target_x = p['target_x']
    latency_steps = p['latency_steps']
    
    # Constants
    g = gravity
    
    # Calculate the moment of inertia of the links
    link_inertia = [0.5 * m * l**2 for m, l in zip(link_masses, link_lengths)]
    
    # Define the differential equations of motion
    def dynamics(x, u):
        x_dot = np.array([x[2], x[3], u])
        
        # Calculate the forces
        F_cart = u
        F_link = np.zeros(n_links)
        
        # Calculate the angular momentum
        L = np.zeros(n_links + 1)
        L[0] = x[2]
        for i in range(n_links):
            L[i + 1] = L[i] + link_inertia[i] * x[2 + 2 * i + 1]
        
        # Calculate the net torque
        net_torque = np.sum(F_link - link_inertia * L[:-1])
        
        # Calculate the accelerations
        x_ddot = np.zeros(4)
        x_ddot[0] = x_dot[2] / cart_mass
        x_ddot[1] 
```

**robust_balance/g0** #7 reward 0.040

```python
import numpy as np

def make_controller(p):
    n_links = p['n_links']
    cart_mass = p['cart_mass']
    link_masses = p['link_masses']
    link_lengths = p['link_lengths']
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    cart_limit = p['cart_limit']
    target_x = p['target_x']
    latency_steps = p['latency_steps']

    # Constants
    g = gravity
    link_lengths = np.array(link_lengths)
    link_masses = np.array(link_masses)

    def control(obs, t):
        # Extract observations
        x, th_1, x_dot, th_dot_1 = obs

        # Normalize angles to [-pi, pi]
        th_1 = np.arctan2(np.sin(th_1), np.cos(th_1))

        # Calculate the desired state
        desired_x = target_x
        desired_th_1 = 0

        # Calculate the error
        x_error = desired_x - x
        th_1_error = desired_th_1 - th_1

        # Calculate the control input
        u = max(-max_force, min(max_force, -g * np.sin(th_1)))

        # Apply latency
        if latency_steps > 0:
            u_prev = u
            u = 0
            for _ in range(latency_steps):
                u = u_prev

        return u

    return control

```
