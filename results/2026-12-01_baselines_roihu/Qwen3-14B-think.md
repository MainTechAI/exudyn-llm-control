# Exudyn control benchmark report

Runs: `roihu-base-Qwen3-14B-think`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-base-Qwen3-14B-think | overall | 0.038 | 0.018 | 0.067 | 0.022 | 0.947 | 0.000 |
| roihu-base-Qwen3-14B-think | test | 0.055 | 0.036 | 0.143 | 0.041 | 0.982 | 0.000 |
| roihu-base-Qwen3-14B-think | test_ood | 0.015 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| roihu-base-Qwen3-14B-think | train | 0.038 | 0.017 | 0.063 | 0.021 | 0.940 | 0.000 |

## Mean reward per family

| family | roihu-base-Qwen3-14B-think |
|---|---|
| balance | 0.043 |
| double_balance | 0.018 |
| robust_balance | 0.035 |
| swing_up | 0.012 |
| track | 0.039 |
| triple_balance | 0.012 |

## Failure analysis (`roihu-base-Qwen3-14B-think`)

Submission status:

| status | share |
|---|---|
| fail | 73.2% |
| init_error | 18.7% |
| no_code | 4.9% |
| pass | 1.8% |
| runtime_error | 0.9% |
| load_error | 0.4% |
| partial | 0.2% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| angle_limit | 70.1% |
| init_error | 19.7% |
| cart_limit | 6.9% |
| horizon | 2.4% |
| runtime_error | 0.9% |

Most common controller errors (numbers replaced by N):

| error | count |
|---|---|
| `init_error: numpy.linalg.LinAlgError: N-dimensional array given. Array must be at least two-dimensional` | 89 |
| `init_error: ValueError: Matrix a and b should have the same number of rows.` | 10 |
| `runtime_error: IndexError: invalid index to scalar variable.` | 2 |
| `init_error: numpy.linalg.LinAlgError: Failed to find a finite solution.` | 2 |
| `init_error: ImportError: cannot import name 'lqr' from 'scipy.linalg' (/usr/local/libN/pythonN/site-packages/scipy/linalg/__init__.p` | 1 |
| `runtime_error: ValueError: selected axis is out of range` | 1 |
| `runtime_error: TypeError: only length-N arrays can be converted to Python scalars` | 1 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'lqr'. Did you mean: 'qr'?` | 1 |
| `init_error: ValueError: Expected at least ndim=N, got aN.ndim=N` | 1 |
| `runtime_error: IndexError: index N is out of bounds for axis N with size N` | 1 |
| `load_error: ImportError: cannot import name 'lqr' from 'scipy.linalg' (/usr/local/libN/pythonN/site-packages/scipy/linalg/__init__.p` | 1 |
| `init_error: ValueError: too many values to unpack (expected N)` | 1 |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (0)

None.

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**balance/g5** #4 reward 0.970

```python
import numpy as np
from scipy.linalg import solve_continuous_are

def make_controller(p):
    M = p['cart_mass']
    m = p['link_masses'][0]
    l = p['link_lengths'][0]
    g = p['gravity']
    max_force = p['max_force']
    
    A = np.array([
        [0, 1, 0, 0],
        [0, 0, (m * g) / M, 0],
        [0, 0, 0, 1],
        [0, 0, ((M + m) * g) / (M * l), 0]
    ])
    B = np.array([
        [0],
        [1 / M],
        [0],
        [1 / (M * l)]
    ])
    
    Q = np.diag([1.0, 0.1, 10.0, 0.1])
    R = 0.1
    
    try:
        P = solve_continuous_are(A, B, Q, R)
    except:
        P = np.eye(4)
    
    K = (1 / R) * B.T @ P
    
    def control(obs, t):
        x = obs[0]
        x_dot = obs[2]
        theta = obs[1]
        theta_dot = obs[3]
        state = np.array([x, x_dot, theta, theta_dot])
        u = -K @ state
        u = np.clip(u, -max_force, max_force)
        return u[0]
    
    return control

```

**balance/t0** #7 reward 0.952

```python
import numpy as np
from scipy.linalg import solve_continuous_are

def make_controller(p):
    # Extract nominal parameters
    m_cart = p['cart_mass']
    m_pendulum = p['link_masses'][0]
    l = p['link_lengths'][0]
    g = p['gravity']
    
    # Compute A matrix for linearized dynamics
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -m_pendulum * g / (m_cart + m_pendulum), 0, 0],
        [0, (g / l) * (m_cart / (m_cart + m_pendulum)), 0, 0]
    ])
    
    # Compute B matrix for linearized dynamics
    B = np.array([
        [0],
        [0],
        [1 / (m_cart + m_pendulum)],
        [1 / (l * (m_cart + m_pendulum))]
    ])
    
    # Define state and control cost matrices
    Q = np.diag([1.0, 100.0, 1.0, 10.0])  # Penalize angle more than position
    R = np.array([[0.1]])  # Control effort penalty
    
    # Solve for optimal gain matrix K
    try:
        P = solve_continuous_are(A, B, Q, R)
        K = np.linalg.inv(R) @ B.T @ P
    except:
        # Fallback to PD control if LQR fails
        K = np.array([0.0, 100.0, 0.0, 20.0])
    
    # Controller function
    def control(obs, t):
        state = np.array(obs)
        u = -K @ state
      
```

**track/g1** #3 reward 0.946

```python
import numpy as np
from scipy.linalg import solve_continuous_are

def make_controller(p):
    # Compute A and B matrices using nominal parameters
    M = p['cart_mass']
    m = p['link_masses'][0]
    l = p['link_lengths'][0]
    g = p['gravity']

    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, (m * g)/M, 0, 0],
        [0, ((M + m) * g) / (M * l), 0, 0]
    ])

    B = np.array([
        [0],
        [0],
        [1 / M],
        [1 / (M * l)]
    ])

    # Choose Q and R for LQR
    Q = np.diag([1.0, 100.0, 0.1, 10.0])
    R = 0.1

    try:
        P = solve_continuous_are(A, B, Q, R)
    except:
        # Fallback if ARE solution fails
        P = np.eye(4)

    K = (1.0 / R) * B.T @ P

    def control(obs, t):
        x = obs[0]
        theta = obs[1]
        x_dot = obs[2]
        theta_dot = obs[3]
        target_x = p['target_x']
        e_x = x - target_x
        state = np.array([e_x, theta, x_dot, theta_dot])
        u = -K @ state
        u_clipped = np.clip(u, -p['max_force'], p['max_force'])
        return u_clipped.item()

    return control

```
