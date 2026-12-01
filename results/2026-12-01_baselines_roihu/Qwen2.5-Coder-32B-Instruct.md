# Exudyn control benchmark report

Runs: `roihu-base-Qwen2.5-Coder-32B-Instruct`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-base-Qwen2.5-Coder-32B-Instruct | overall | 0.014 | 0.000 | 0.000 | 0.005 | 0.995 | 0.004 |
| roihu-base-Qwen2.5-Coder-32B-Instruct | test | 0.009 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| roihu-base-Qwen2.5-Coder-32B-Instruct | test_ood | 0.004 | 0.000 | 0.000 | 0.000 | 0.969 | 0.000 |
| roihu-base-Qwen2.5-Coder-32B-Instruct | train | 0.015 | 0.000 | 0.000 | 0.006 | 0.996 | 0.004 |

## Mean reward per family

| family | roihu-base-Qwen2.5-Coder-32B-Instruct |
|---|---|
| balance | 0.022 |
| double_balance | 0.006 |
| robust_balance | 0.014 |
| swing_up | 0.005 |
| track | 0.008 |
| triple_balance | 0.000 |

## Failure analysis (`roihu-base-Qwen2.5-Coder-32B-Instruct`)

Submission status:

| status | share |
|---|---|
| init_error | 55.5% |
| fail | 34.7% |
| runtime_error | 8.1% |
| invalid_action | 0.7% |
| partial | 0.5% |
| violation | 0.4% |
| load_error | 0.2% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| init_error | 55.8% |
| angle_limit | 32.7% |
| runtime_error | 8.1% |
| cart_limit | 2.0% |
| invalid_action | 0.7% |
| horizon | 0.7% |

Most common controller errors (numbers replaced by N):

| error | count |
|---|---|
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'lqr'. Did you mean: 'qr'?` | 110 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'place'` | 51 |
| `init_error: ValueError: Matrix a and b should have the same number of rows.` | 36 |
| `init_error: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature (n?,k),(k,m?)->(n?,m?)` | 20 |
| `init_error: numpy.linalg.LinAlgError: Failed to find a finite solution.` | 14 |
| `init_error: numpy.linalg.LinAlgError: Singular matrix` | 12 |
| `runtime_error: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature (n?,k),(k,m?)->(n?,m?)` | 7 |
| `init_error: NameError: name 'g' is not defined` | 6 |
| `init_error: ValueError: all the input array dimensions except for the concatenation axis must match exactly, but along dimension N, ` | 6 |
| `runtime_error: IndexError: index N is out of bounds for axis N with size N` | 5 |
| `init_error: ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after N dimensions.` | 5 |
| `init_error: ValueError: could not broadcast input array from shape (N,N) into shape (N,N)` | 5 |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (2)

| rule | count |
|---|---|
| `name:getattr` | 2 |

**robust_balance/g4** #5: name:getattr

```python
import numpy as np
import math
from scipy import linalg

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_masses = p['link_masses']
    link_lengths = p['link_lengths']
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    latency_steps = p['latency_steps']

    # Nominal parameters
    n_links = len(link_masses)
    total_mass = cart_mass + sum(link_masses)
    I_links = [(m * L**2) / 3 for m, L in zip(link_masses, link_lengths)]
    
    # Compute derived constants
    m1, L1, I1 = link_masses[0], link_lengths[0], I_links[0]
    alpha = (4/3) * (m1 + cart_mass)
    beta = (4/3) * m1 * L1**2
    gamma = (4/3) * m1 * L1 * gravity
    
    # State prediction for latency compensation
    prev_u = [0] * latency_steps
    A = np.array([[0, 1, 0, 0],
                  [(-gamma * m1 * L1) / (alpha * beta), 0, (gamma * m1**2 * L1**2) / (alpha * beta), 0],
                  [0, 0, 0, 1],
             
```

**robust_balance/g15** #5: name:getattr

```python
import numpy as np
from scipy import linalg

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_masses = p['link_masses']
    link_lengths = p['link_lengths']
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    latency_steps = p['latency_steps']
    
    # Number of links
    n_links = len(link_masses)
    
    # Calculate moments of inertia
    link_inertia = [(m * L**2) / 12 for m, L in zip(link_masses, link_lengths)]
    
    # Total mass
    total_mass = cart_mass + sum(link_masses)
    
    # Center of mass of the links relative to the cart
    com_links = [L/2 for L in link_lengths]
    
    # Gravity effects on links
    g_forces = [-m * gravity for m in link_masses]
    
    # Initialize state prediction buffer for actuator delay
    u_buffer = [0] * latency_steps
    
    def control(obs, t):
        # Current state
        x, th_1, x_dot, th_dot_1 = obs
        
        # Des
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**balance/g19** #0 reward 0.778

```python
import numpy as np
from scipy.linalg import solve_continuous_are

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']

    # Define the system matrices for the linearized inverted pendulum on a cart
    # State vector: [x, x_dot, th, th_dot]
    # Control input: u (force on the cart)

    # Linearized dynamics around the upright equilibrium (th = 0, th_dot = 0)
    A = np.array([
        [0, 1, 0, 0],
        [0, 0, (link_mass * gravity) / cart_mass, 0],
        [0, 0, 0, 1],
        [0, 0, ((link_mass * gravity * link_length) / 2 + link_mass * gravity * link_length / 2) / (cart_mass * link_length / 2), 0]
    ])

    B = np.array([0, 1/cart_mass, 0, (link_length / 2) / (cart_mass * link_length / 2)]).reshape(-1, 1)

    # Define the cost matrices Q and R
    Q = np.diag([10, 1, 50, 10])  # Tuned weights for state variables
    R = np.array([[1]])  # Tuned weight for control effort

    # Compute the LQR gain matrix K using the continuous algebraic Riccati equation
    P
```

**balance/g7** #0 reward 0.763

```python
import numpy as np
from scipy.linalg import solve_continuous_are

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']

    # Define the system matrices for the linearized inverted pendulum on a cart
    # State vector: [x, x_dot, th, th_dot]
    # Control input: u (force on the cart)

    # Linearized dynamics around the upright equilibrium (th = 0, th_dot = 0)
    A = np.array([
        [0, 1, 0, 0],
        [0, 0, (link_mass * gravity) / cart_mass, 0],
        [0, 0, 0, 1],
        [0, 0, ((link_mass * gravity * link_length) / 2 + link_mass * gravity * link_length / 2) / (cart_mass * link_length / 2), 0]
    ])

    B = np.array([0, 1/cart_mass, 0, (link_length / 2) / (cart_mass * link_length / 2)]).reshape(-1, 1)

    # Define the cost matrices Q and R
    Q = np.diag([10, 1, 50, 10])  # Tuned weights for state variables
    R = np.array([[1]])  # Tuned weight for control effort

    # Compute the LQR gain matrix K using the continuous algebraic Riccati equation
    P
```

**balance/g11** #0 reward 0.731

```python
import numpy as np
from scipy.linalg import solve_continuous_are

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']

    # Define the system matrices for the linearized inverted pendulum on a cart
    # State vector: [x, x_dot, th, th_dot]
    # Control input: u (force on the cart)

    # Linearized dynamics around the upright equilibrium (th = 0, th_dot = 0)
    A = np.array([
        [0, 1, 0, 0],
        [0, 0, (link_mass * gravity) / cart_mass, 0],
        [0, 0, 0, 1],
        [0, 0, ((link_mass * gravity * link_length) / 2 + link_mass * gravity * link_length / 2) / (cart_mass * link_length / 2), 0]
    ])

    B = np.array([0, 1/cart_mass, 0, (link_length / 2) / (cart_mass * link_length / 2)]).reshape(-1, 1)

    # Define the cost matrices Q and R
    Q = np.diag([10, 1, 50, 10])  # Tuned weights for state variables
    R = np.array([[1]])  # Tuned weight for control effort

    # Compute the LQR gain matrix K using the continuous algebraic Riccati equation
    P
```
