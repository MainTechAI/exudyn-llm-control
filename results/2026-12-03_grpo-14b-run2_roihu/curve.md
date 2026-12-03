# Exudyn control benchmark report

Runs: `roihu-base-14b-r2`, `roihu-14b-r2-step50`, `roihu-14b-r2-step100`, `roihu-14b-r2-step150`, `roihu-after-14b-r2`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-base-14b-r2 | overall | 0.504 | 0.017 | 0.057 | 0.648 | 0.999 | 0.001 |
| roihu-base-14b-r2 | test | 0.438 | 0.000 | 0.000 | 0.558 | 1.000 | 0.000 |
| roihu-base-14b-r2 | test_ood | 0.008 | 0.000 | 0.000 | 0.000 | 0.984 | 0.016 |
| roihu-base-14b-r2 | train | 0.518 | 0.013 | 0.047 | 0.667 | 1.000 | 0.000 |
| roihu-base-14b-r2 | train_heldout | 0.531 | 0.024 | 0.077 | 0.682 | 0.999 | 0.001 |
| roihu-14b-r2-step50 | overall | 0.316 | 0.010 | 0.040 | 0.374 | 1.000 | 0.000 |
| roihu-14b-r2-step50 | test | 0.252 | 0.000 | 0.000 | 0.286 | 0.991 | 0.009 |
| roihu-14b-r2-step50 | test_ood | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| roihu-14b-r2-step50 | train | 0.314 | 0.010 | 0.041 | 0.374 | 1.000 | 0.000 |
| roihu-14b-r2-step50 | train_heldout | 0.345 | 0.013 | 0.047 | 0.409 | 1.000 | 0.000 |
| roihu-14b-r2-step100 | overall | 0.375 | 0.009 | 0.035 | 0.462 | 0.996 | 0.003 |
| roihu-14b-r2-step100 | test | 0.384 | 0.000 | 0.000 | 0.467 | 1.000 | 0.000 |
| roihu-14b-r2-step100 | test_ood | 0.007 | 0.000 | 0.000 | 0.000 | 0.984 | 0.016 |
| roihu-14b-r2-step100 | train | 0.371 | 0.006 | 0.024 | 0.457 | 0.996 | 0.003 |
| roihu-14b-r2-step100 | train_heldout | 0.403 | 0.014 | 0.052 | 0.497 | 0.997 | 0.002 |
| roihu-14b-r2-step150 | overall | 0.414 | 0.018 | 0.063 | 0.509 | 1.000 | 0.000 |
| roihu-14b-r2-step150 | test | 0.335 | 0.000 | 0.000 | 0.386 | 1.000 | 0.000 |
| roihu-14b-r2-step150 | test_ood | 0.009 | 0.000 | 0.000 | 0.000 | 0.984 | 0.016 |
| roihu-14b-r2-step150 | train | 0.424 | 0.013 | 0.049 | 0.524 | 1.000 | 0.000 |
| roihu-14b-r2-step150 | train_heldout | 0.441 | 0.026 | 0.088 | 0.541 | 1.000 | 0.000 |
| roihu-after-14b-r2 | overall | 0.450 | 0.009 | 0.031 | 0.554 | 1.000 | 0.000 |
| roihu-after-14b-r2 | test | 0.368 | 0.000 | 0.000 | 0.431 | 1.000 | 0.000 |
| roihu-after-14b-r2 | test_ood | 0.008 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| roihu-after-14b-r2 | train | 0.458 | 0.007 | 0.028 | 0.567 | 1.000 | 0.000 |
| roihu-after-14b-r2 | train_heldout | 0.480 | 0.011 | 0.040 | 0.592 | 1.000 | 0.000 |

## Mean reward per family

| family | roihu-base-14b-r2 | roihu-14b-r2-step50 | roihu-14b-r2-step100 | roihu-14b-r2-step150 | roihu-after-14b-r2 |
|---|---|---|---|---|---|
| balance | 0.579 | 0.395 | 0.421 | 0.431 | 0.464 |
| double_balance | 0.008 | 0.008 | 0.008 | 0.009 | 0.009 |
| robust_balance | 0.433 | 0.256 | 0.325 | 0.397 | 0.441 |
| swing_up | 0.005 | 0.005 | 0.005 | 0.008 | 0.006 |
| track | 0.545 | 0.323 | 0.415 | 0.452 | 0.486 |
| triple_balance | 0.010 | 0.008 | 0.008 | 0.008 | 0.007 |

## Failure analysis (`roihu-after-14b-r2`)

Submission status:

| status | share |
|---|---|
| fail | 52.9% |
| partial | 41.5% |
| init_error | 3.1% |
| runtime_error | 1.7% |
| pass | 0.9% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| horizon | 55.4% |
| angle_limit | 29.2% |
| cart_limit | 10.6% |
| init_error | 3.1% |
| runtime_error | 1.7% |

Most common controller errors (numbers replaced by N):

| error | count |
|---|---|
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'lqr'. Did you mean: 'qr'?` | 17 |
| `init_error: numpy.linalg.LinAlgError: Failed to find a finite solution.` | 14 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'place_poles'` | 13 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'abNad'` | 7 |
| `runtime_error: UnboundLocalError: cannot access local variable 'prev_angle_error' where it is not associated with a value` | 7 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'expm_discrete'` | 6 |
| `runtime_error: ValueError: operands could not be broadcast together with shapes (N,) (N,) (N,)` | 4 |
| `init_error: ValueError: Expected at least ndim=N, got aN.ndim=N` | 3 |
| `runtime_error: ValueError: matmul: Input operand N does not have enough dimensions (has N, gufunc core with signature (n?,k),(k,m?)->(n` | 3 |
| `init_error: ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after N dimensions.` | 3 |
| `runtime_error: TypeError: unsupported operand type(s) for -: 'float' and 'NoneType'` | 3 |
| `runtime_error: ValueError: operands could not be broadcast together with shapes (N,N) (N,N)` | 3 |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (0)

None.

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**balance/g18** #1 reward 0.853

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
    
    # Pendulum parameters
    I = link_mass * link_length**2 / 3  # Moment of inertia of the link
    g = gravity
    
    # State-space representation
    A = np.array([[0, 0, 1, 0],
                  [0, 0, 0, 1],
                  [0, -g/link_length, 0, 0],
                  [0, 0, 0, 0]])
    
    B = np.array([[0],
                  [0],
                  [0],
                  [1/(cart_mass + link_mass)]])
    
    C = np.eye(4)
    D = np.zeros((4, 1))
    
    # LQR parameters
    Q = np.diag([1, 100, 1, 100])  # State cost matrix
    R = np.array([[0.01]])  # Control cost matrix
    
    # Solve the continuous-time algebraic Riccati equation (CARE)
    P = solve_continuous_are(A, B, Q, R)
    
    # Compute the optimal gain matrix K
    K = np.dot(np.linalg.inv(R), np.dot(B.T, P))
    
    def control(obs, t):
        # Extract observations

```

**robust_balance/g206** #12 reward 0.835

```python
import numpy as np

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
    
    # Inverted Pendulum Controller Parameters
    Kp = 100.0  # Proportional gain
    Ki = 10.0   # Integral gain
    Kd = 10.0   # Derivative gain
    
    # State variables for integral control
    integral_error = 0.0
    
    def control(obs, t):
        nonlocal integral_error
        
        # Extract observations
        x, th_1, x_dot, th_dot_1 = obs
        
        # Calculate errors
        position_error = x - target_x
        angle_error = th_1
        
        # Update integral error
        integral_error += angle_error * dt
        
        # PID Control Law
        u = -Kp * angle_error - Ki * integral_error - Kd * th_dot_1
        
        # Ensure the control action stays within the maximum force limit
        u = np.clip(u, -max_force, max_force)
        
        return u

    return cont
```

**robust_balance/g210** #5 reward 0.832

```python
import numpy as np

def make_controller(p):
    # Extract parameters from the input dictionary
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
    
    # Calculate total mass and length of the pendulum
    total_mass = cart_mass + sum(link_masses)
    total_length = sum(link_lengths)
    
    # PID gains (tuned for robustness and stability)
    Kp = 100.0
    Ki = 10.0
    Kd = 5.0
    
    # Initialize integral term
    integral = 0.0
    
    def control(obs, t):
        nonlocal integral
        
        # Extract observations
        x, th_1, x_dot, th_dot_1 = obs
        
        # Compute errors
        position_error = x - target_x
        angle_error = th_1
        
        # Update integral term
        integral += angle_error * dt
        
        # Compute derivative term
        derivative = th_dot_1
        
        # PID control law
        force = -Kp * angle_error - Ki * integral - Kd * derivative
        
      
```
