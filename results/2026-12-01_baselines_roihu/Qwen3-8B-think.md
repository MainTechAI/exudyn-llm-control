# Exudyn control benchmark report

Runs: `roihu-base-Qwen3-8B-think`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-base-Qwen3-8B-think | overall | 0.015 | 0.009 | 0.035 | 0.032 | 0.380 | 0.000 |
| roihu-base-Qwen3-8B-think | test | 0.017 | 0.000 | 0.000 | 0.045 | 0.393 | 0.000 |
| roihu-base-Qwen3-8B-think | test_ood | 0.012 | 0.000 | 0.000 | 0.000 | 0.812 | 0.000 |
| roihu-base-Qwen3-8B-think | train | 0.015 | 0.010 | 0.042 | 0.035 | 0.350 | 0.000 |

## Mean reward per family

| family | roihu-base-Qwen3-8B-think |
|---|---|
| balance | 0.016 |
| double_balance | 0.017 |
| robust_balance | 0.025 |
| swing_up | 0.001 |
| track | 0.004 |
| triple_balance | 0.011 |

## Failure analysis (`roihu-base-Qwen3-8B-think`)

Submission status:

| status | share |
|---|---|
| no_code | 57.2% |
| fail | 22.7% |
| init_error | 10.9% |
| load_error | 4.8% |
| runtime_error | 2.3% |
| invalid_action | 1.1% |
| pass | 0.9% |
| partial | 0.2% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| angle_limit | 56.8% |
| init_error | 28.7% |
| runtime_error | 6.0% |
| horizon | 3.2% |
| invalid_action | 2.8% |
| cart_limit | 2.5% |

Most common controller errors (numbers replaced by N):

| error | count |
|---|---|
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'lqr'. Did you mean: 'qr'?` | 34 |
| `load_error: ImportError: cannot import name 'lqr' from 'scipy.linalg' (/usr/local/libN/pythonN/site-packages/scipy/linalg/__init__.p` | 17 |
| `init_error: numpy.linalg.LinAlgError: N-dimensional array given. Array must be at least two-dimensional` | 12 |
| `runtime_error: TypeError: only length-N arrays can be converted to Python scalars` | 9 |
| `init_error: numpy.linalg.LinAlgError: Failed to find a finite solution.` | 8 |
| `load_error: ImportError: cannot import name 'lqr' from 'scipy.signal' (/usr/local/libN/pythonN/site-packages/scipy/signal/__init__.p` | 7 |
| `invalid_action: control() must return one finite number` | 6 |
| `init_error: AttributeError: module 'scipy.signal' has no attribute 'lqr'` | 5 |
| `load_error: ImportError: cannot import name 'linalg' from 'scipy.linalg' (/usr/local/libN/pythonN/site-packages/scipy/linalg/__init_` | 3 |
| `init_error: ValueError: Reordering of (A, B) failed because the transformed matrix pair (A, B) would be too far from generalized Sch` | 2 |
| `runtime_error: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature (n?,k),(k,m?)->(n?,m?)` | 2 |
| `init_error: ImportError: cannot import name 'lqr' from 'scipy.signal' (/usr/local/libN/pythonN/site-packages/scipy/signal/__init__.p` | 1 |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (0)

None.

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**robust_balance/g2** #4 reward 0.948

```python
import numpy as np
from scipy import linalg

def make_controller(p):
    # Extract parameters
    m_cart = p['cart_mass']
    m_pend = p['link_masses'][0]
    l = p['link_lengths'][0]
    g = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    
    # Compute system matrices A and B
    A = np.array([
        [0, 1, 0, 0],
        [0, 0, -g/l, 0],
        [0, 0, 0, 1],
        [0, 0, ((m_cart + m_pend) * g) / (m_pend * l**2), 0]
    ])
    B = np.array([
        [0],
        [0],
        [0],
        [1/(m_pend * l)]
    ])
    
    # Choose Q and R matrices
    Q = np.diag([1, 0, 100, 10])  # weights on x, x_dot, theta, theta_dot
    R = np.diag([0.1])  # control effort penalty
    
    # Solve Riccati equation
    S = linalg.solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ S
    
    # Define control function
    def control(obs, t):
        # Extract state from observation
        x = obs[0]
        theta = obs[1]
        x_dot = obs[2]
        theta_dot = obs[3]
        state = np.array([x, x_dot, theta, theta_dot])
        
        # Compute control input
        u = -K @ state
        
        # Clip control input to m
```

**robust_balance/g17** #0 reward 0.946

```python
import numpy as np
from scipy.linalg import solve_continuous_are

def make_controller(p):
    M = p['cart_mass']
    m = p['link_masses'][0]
    l = p['link_lengths'][0]
    g = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    
    # Compute linearized system matrices
    coeff_x_theta = -((M + m) * g) / (m * l)
    coeff_theta_xddot = 1.0 / (M + m)
    coeff_theta = ((M + m) ** 2 * g) / (m ** 2 * l ** 2)
    coeff_F_theta = 1.0 / (m * l)
    
    A = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, coeff_x_theta, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, coeff_theta, 0.0]
    ])
    
    B = np.array([
        [0.0],
        [coeff_theta_xddot],
        [0.0],
        [coeff_F_theta]
    ])
    
    # LQR cost matrices
    Q = np.diag([100.0, 1.0, 100.0, 1.0])  # Penalize position and angle
    R = np.array([[1.0]])  # Penalize control effort
    
    try:
        P = solve_continuous_are(A, B, Q, R)
        K = np.linalg.inv(R) @ B.T @ P
    except:
        K = np.zeros((1, 4))  # Fallback to zero control if LQR fails
    
    def control(obs, t):
        x, theta, x_dot, theta_dot = obs
        s = np.array([x,
```

**robust_balance/g14** #7 reward 0.919

```python
import numpy as np
from scipy.linalg import solve_continuous_are

def make_controller(p):
    # Extract parameters
    m1 = p['cart_mass']
    m2 = p['link_masses'][0]
    L = p['link_lengths'][0]
    g = p['gravity']
    max_force = p['max_force']
    target_x = p['target_x']
    
    # System matrices for linearized dynamics
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -g/L, 0, 0],
        [0, ((m1 + m2) * g) / (m2 * L**2), 0, 0]
    ])
    B = np.array([[0], [0], [0], [1/(m2 * L)]])
    
    # LQR cost matrices
    Q = np.diag([1.0, 100.0, 1.0, 100.0])  # Penalize position and angle error
    R = np.array([[0.1]])  # Penalize control effort
    
    # Solve Riccati equation and compute LQR gain
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    
    def control(obs, t):
        # Compute error state relative to target
        error_x = obs[0] - target_x
        error_theta = obs[1]
        error_x_dot = obs[2]
        error_theta_dot = obs[3]
        x_error = np.array([error_x, error_theta, error_x_dot, error_theta_dot])
        u = -K @ x_error
        u = np.clip(u, -max_force, max_force)
        return u
    
    ret
```
