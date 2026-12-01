# Exudyn control benchmark report

Runs: `roihu-base-Qwen2.5-Coder-14B-Instruct`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-base-Qwen2.5-Coder-14B-Instruct | overall | 0.047 | 0.009 | 0.035 | 0.050 | 0.960 | 0.009 |
| roihu-base-Qwen2.5-Coder-14B-Instruct | test | 0.006 | 0.000 | 0.000 | 0.000 | 0.929 | 0.000 |
| roihu-base-Qwen2.5-Coder-14B-Instruct | test_ood | 0.001 | 0.000 | 0.000 | 0.000 | 0.969 | 0.000 |
| roihu-base-Qwen2.5-Coder-14B-Instruct | train | 0.055 | 0.010 | 0.042 | 0.058 | 0.963 | 0.010 |

## Mean reward per family

| family | roihu-base-Qwen2.5-Coder-14B-Instruct |
|---|---|
| balance | 0.046 |
| double_balance | 0.001 |
| robust_balance | 0.030 |
| swing_up | 0.002 |
| track | 0.075 |
| triple_balance | 0.002 |

## Failure analysis (`roihu-base-Qwen2.5-Coder-14B-Instruct`)

Submission status:

| status | share |
|---|---|
| init_error | 49.3% |
| fail | 37.3% |
| runtime_error | 5.1% |
| partial | 3.3% |
| load_error | 3.0% |
| violation | 0.9% |
| pass | 0.9% |
| no_code | 0.2% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| init_error | 51.4% |
| angle_limit | 35.2% |
| runtime_error | 5.3% |
| horizon | 5.0% |
| cart_limit | 3.1% |

Most common controller errors (numbers replaced by N):

| error | count |
|---|---|
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'lqr'. Did you mean: 'qr'?` | 63 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'place_poles'` | 45 |
| `init_error: ValueError: Matrix a and q should have the same shape.` | 43 |
| `init_error: IndexError: index N is out of bounds for axis N with size N` | 38 |
| `init_error: numpy.linalg.LinAlgError: Failed to find a finite solution.` | 30 |
| `load_error: ImportError: cannot import name 'lqr' from 'scipy.linalg' (/usr/local/libN/pythonN/site-packages/scipy/linalg/__init__.p` | 17 |
| `init_error: AttributeError: module 'numpy.linalg' has no attribute 'solve_discrete_are'` | 9 |
| `runtime_error: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature (n?,k),(k,m?)->(n?,m?)` | 6 |
| `init_error: numpy.linalg.LinAlgError: Singular matrix` | 6 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'place'` | 5 |
| `runtime_error: IndexError: invalid index to scalar variable.` | 4 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'abcdNzpk'` | 4 |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (5)

| rule | count |
|---|---|
| `syntax_error:line 30` | 5 |

**robust_balance/g3** #2: syntax_error:line 30

```python
import numpy as np
from scipy import linalg

def make_controller(p):
    # Extract parameters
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

    # Define the state vector: [x, th_1, x_dot, th_dot_1]
    # State space representation of the inverted pendulum system
    A = np.zeros((2*n_links+2, 2*n_links+2))
    B = np.zeros((2*n_links+2, 1))

    # Dynamics matrix A and input matrix B
    A[0, 2] = 1
    A[1, 3] = 1
    A[3, 0] = -(link_masses[0] + cart_mass) * gravity / (cart_mass * link_lengths[0])
    A[3, 1] = link_masses[0] * gravity / (cart_mass * link_lengths[0])
    B[3, 0] = 1 / (cart_mass * link_lengths[0])

    # Discretize the continuous-time system
    Ad, Bd, _, _ = linalg.expm(A * dt), B * dt, _, _ = linalg.expm(A *
```

**robust_balance/g3** #5: syntax_error:line 30

```python
import numpy as np
from scipy import linalg

def make_controller(p):
    # Extract nominal parameters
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
    
    # Inverted Pendulum Controller using LQR
    # State vector: [x, theta, x_dot, theta_dot]
    # Control input: u (force on the cart)
    
    # System matrices
    A = np.array([[0, 0, 1, 0],
                  [0, 0, 0, 1],
                  [0, -gravity/cart_mass, 0, 0],
                  [0, 0, 0, 0]])
    
    B = np.array([[0],
                  [0],
                  1/cart_mass,
                  0]])
    
    # Define Q and R matrices for LQR
    Q = np.diag([1, 10, 0.1, 0.1])  # Penalize position, angle, and their rates
    R = np.array([[0.1]])  # Penalize control eff
```

**robust_balance/g4** #5: syntax_error:line 30

```python
import numpy as np
from scipy import linalg

def make_controller(p):
    # Extract nominal parameters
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
    
    # Inverted Pendulum Controller using LQR
    # State vector: [x, theta, x_dot, theta_dot]
    # Control input: u (force on the cart)
    
    # System matrices
    A = np.array([[0, 0, 1, 0],
                  [0, 0, 0, 1],
                  [0, -gravity/cart_mass, 0, 0],
                  [0, 0, 0, 0]])
    
    B = np.array([[0],
                  [0],
                  1/cart_mass,
                  0]])
    
    # Define Q and R matrices for LQR
    Q = np.diag([1, 10, 0.1, 0.1])  # Penalize position, angle, and their rates
    R = np.array([[0.1]])  # Penalize control eff
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**track/g18** #5 reward 0.953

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

    # Linearized model parameters around the upright position
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -gravity / link_length, 0, 0],
        [0, (cart_mass + link_mass) * gravity / (cart_mass * link_length**2), 0, 0]
    ])
    
    B = np.array([
        [0],
        [0],
        [0],
        [1 / (cart_mass * link_length)]
    ])
    
    C = np.eye(4)  # Full state observation
    D = np.zeros((4, 1))  # No direct feedthrough

    # Solve the Algebraic Riccati Equation (ARE) for the LQR controller
    Q = np.diag([1, 1, 0.1, 0.1])  # State cost matrix
    R = np.array([[1]])  # Control cost matrix
    
    P = solve_continuous_are(A, B, Q, R)
    
    # Compute the optimal gain matrix K
    K = np.dot(np.linalg.inv(R), np.dot(B.T, P))
    
    # Define the control function
    def control(obs, t):
        # Extract o
```

**track/g15** #5 reward 0.888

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

    # Linearized model parameters around the upright position
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -gravity / link_length, 0, 0],
        [0, (cart_mass + link_mass) * gravity / (cart_mass * link_length**2), 0, 0]
    ])
    
    B = np.array([
        [0],
        [0],
        [0],
        [1 / (cart_mass * link_length)]
    ])
    
    C = np.eye(4)  # Full state observation
    D = np.zeros((4, 1))  # No direct feedthrough

    # Solve the Algebraic Riccati Equation (ARE) for the LQR controller
    Q = np.diag([1, 1, 0.1, 0.1])  # State cost matrix
    R = np.array([[1]])  # Control cost matrix
    
    P = solve_continuous_are(A, B, Q, R)
    
    # Compute the optimal gain matrix K
    K = np.dot(np.linalg.inv(R), np.dot(B.T, P))
    
    # Define the control function
    def control(obs, t):
        # Extract o
```

**track/g2** #5 reward 0.884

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

    # Linearized model parameters around the upright position
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -gravity / link_length, 0, 0],
        [0, (cart_mass + link_mass) * gravity / (cart_mass * link_length**2), 0, 0]
    ])
    
    B = np.array([
        [0],
        [0],
        [0],
        [1 / (cart_mass * link_length)]
    ])
    
    C = np.eye(4)  # Full state observation
    D = np.zeros((4, 1))  # No direct feedthrough

    # Solve the Algebraic Riccati Equation (ARE) for the LQR controller
    Q = np.diag([1, 1, 0.1, 0.1])  # State cost matrix
    R = np.array([[1]])  # Control cost matrix
    
    P = solve_continuous_are(A, B, Q, R)
    
    # Compute the optimal gain matrix K
    K = np.dot(np.linalg.inv(R), np.dot(B.T, P))
    
    # Define the control function
    def control(obs, t):
        # Extract o
```
