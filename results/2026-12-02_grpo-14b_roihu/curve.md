# Exudyn control benchmark report

Runs: `roihu-base-14b`, `roihu-14b-step100`, `roihu-14b-step150`, `roihu-14b-step200`, `roihu-14b-step250`, `roihu-14b-step50`, `roihu-after-14b`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-base-14b | overall | 0.033 | 0.007 | 0.029 | 0.032 | 0.956 | 0.008 |
| roihu-base-14b | test | 0.013 | 0.000 | 0.000 | 0.008 | 0.964 | 0.000 |
| roihu-base-14b | test_ood | 0.001 | 0.000 | 0.000 | 0.000 | 0.953 | 0.031 |
| roihu-base-14b | train | 0.034 | 0.007 | 0.029 | 0.033 | 0.954 | 0.007 |
| roihu-base-14b | train_heldout | 0.037 | 0.008 | 0.033 | 0.036 | 0.957 | 0.007 |
| roihu-14b-step100 | overall | 0.049 | 0.000 | 0.002 | 0.023 | 0.993 | 0.005 |
| roihu-14b-step100 | test | 0.047 | 0.000 | 0.000 | 0.027 | 0.991 | 0.009 |
| roihu-14b-step100 | test_ood | 0.014 | 0.000 | 0.000 | 0.000 | 0.984 | 0.000 |
| roihu-14b-step100 | train | 0.051 | 0.001 | 0.004 | 0.024 | 0.994 | 0.005 |
| roihu-14b-step100 | train_heldout | 0.049 | 0.000 | 0.000 | 0.022 | 0.994 | 0.004 |
| roihu-14b-step150 | overall | 0.143 | 0.002 | 0.010 | 0.149 | 0.999 | 0.001 |
| roihu-14b-step150 | test | 0.102 | 0.000 | 0.000 | 0.088 | 0.991 | 0.009 |
| roihu-14b-step150 | test_ood | 0.014 | 0.000 | 0.000 | 0.002 | 1.000 | 0.000 |
| roihu-14b-step150 | train | 0.149 | 0.001 | 0.004 | 0.156 | 0.999 | 0.001 |
| roihu-14b-step150 | train_heldout | 0.151 | 0.004 | 0.017 | 0.159 | 0.999 | 0.001 |
| roihu-14b-step200 | overall | 0.360 | 0.011 | 0.041 | 0.452 | 0.999 | 0.001 |
| roihu-14b-step200 | test | 0.313 | 0.000 | 0.000 | 0.377 | 1.000 | 0.000 |
| roihu-14b-step200 | test_ood | 0.008 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| roihu-14b-step200 | train | 0.372 | 0.011 | 0.045 | 0.469 | 1.000 | 0.000 |
| roihu-14b-step200 | train_heldout | 0.377 | 0.013 | 0.045 | 0.473 | 0.997 | 0.003 |
| roihu-14b-step250 | overall | 0.434 | 0.010 | 0.039 | 0.553 | 1.000 | 0.000 |
| roihu-14b-step250 | test | 0.395 | 0.000 | 0.000 | 0.510 | 1.000 | 0.000 |
| roihu-14b-step250 | test_ood | 0.007 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| roihu-14b-step250 | train | 0.446 | 0.008 | 0.033 | 0.569 | 1.000 | 0.000 |
| roihu-14b-step250 | train_heldout | 0.456 | 0.015 | 0.053 | 0.578 | 0.999 | 0.001 |
| roihu-14b-step50 | overall | 0.038 | 0.002 | 0.007 | 0.021 | 0.994 | 0.000 |
| roihu-14b-step50 | test | 0.067 | 0.000 | 0.000 | 0.055 | 1.000 | 0.000 |
| roihu-14b-step50 | test_ood | 0.010 | 0.000 | 0.000 | 0.000 | 0.984 | 0.016 |
| roihu-14b-step50 | train | 0.040 | 0.002 | 0.008 | 0.024 | 0.994 | 0.000 |
| roihu-14b-step50 | train_heldout | 0.035 | 0.002 | 0.007 | 0.017 | 0.994 | 0.000 |
| roihu-after-14b | overall | 0.504 | 0.017 | 0.057 | 0.648 | 0.999 | 0.001 |
| roihu-after-14b | test | 0.438 | 0.000 | 0.000 | 0.558 | 1.000 | 0.000 |
| roihu-after-14b | test_ood | 0.008 | 0.000 | 0.000 | 0.000 | 0.984 | 0.016 |
| roihu-after-14b | train | 0.518 | 0.013 | 0.047 | 0.667 | 1.000 | 0.000 |
| roihu-after-14b | train_heldout | 0.531 | 0.024 | 0.077 | 0.682 | 0.999 | 0.001 |

## Mean reward per family

| family | roihu-base-14b | roihu-14b-step100 | roihu-14b-step150 | roihu-14b-step200 | roihu-14b-step250 | roihu-14b-step50 | roihu-after-14b |
|---|---|---|---|---|---|---|---|
| balance | 0.026 | 0.052 | 0.191 | 0.431 | 0.517 | 0.049 | 0.579 |
| double_balance | 0.001 | 0.012 | 0.019 | 0.010 | 0.007 | 0.008 | 0.008 |
| robust_balance | 0.027 | 0.050 | 0.143 | 0.275 | 0.354 | 0.039 | 0.433 |
| swing_up | 0.002 | 0.020 | 0.005 | 0.006 | 0.006 | 0.019 | 0.005 |
| track | 0.050 | 0.047 | 0.107 | 0.407 | 0.471 | 0.030 | 0.545 |
| triple_balance | 0.000 | 0.012 | 0.012 | 0.006 | 0.007 | 0.007 | 0.010 |

## Failure analysis (`roihu-after-14b`)

Submission status:

| status | share |
|---|---|
| partial | 49.5% |
| fail | 45.0% |
| runtime_error | 3.3% |
| pass | 1.7% |
| init_error | 0.3% |
| violation | 0.1% |
| invalid_action | 0.0% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| horizon | 64.8% |
| angle_limit | 24.1% |
| cart_limit | 7.4% |
| runtime_error | 3.3% |
| init_error | 0.3% |
| invalid_action | 0.0% |

Most common controller errors (numbers replaced by N):

| error | count |
|---|---|
| `runtime_error: UnboundLocalError: cannot access local variable 'last_angle_error' where it is not associated with a value` | 15 |
| `runtime_error: UnboundLocalError: cannot access local variable 'angle_error_prev' where it is not associated with a value` | 11 |
| `runtime_error: UnboundLocalError: cannot access local variable 'dt' where it is not associated with a value` | 9 |
| `runtime_error: UnboundLocalError: cannot access local variable 'prev_angle_error' where it is not associated with a value` | 7 |
| `runtime_error: UnboundLocalError: cannot access local variable 'angle_error_last' where it is not associated with a value` | 7 |
| `runtime_error: UnboundLocalError: cannot access local variable 'previous_angle_error' where it is not associated with a value` | 6 |
| `init_error: IndexError: list index out of range` | 2 |
| `init_error: ValueError: shapes (N,N) and (N,N) not aligned: N (dim N) != N (dim N)` | 2 |
| `init_error: numpy.linalg.LinAlgError: N-dimensional array given. Array must be at least two-dimensional` | 2 |
| `runtime_error: UnboundLocalError: cannot access local variable 'prev_error' where it is not associated with a value` | 2 |
| `runtime_error: TypeError: can't multiply sequence by non-int of type 'float'` | 1 |
| `runtime_error: ValueError: operands could not be broadcast together with shapes (N,) (N,) (N,)` | 1 |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (2)

| rule | count |
|---|---|
| `syntax_error:line 38` | 1 |
| `import:scipy.optimize` | 1 |

**swing_up/t0** #13: syntax_error:line 38

```python
import numpy as np

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    cart_limit = p['cart_limit']
    target_x = p['target_x']
    latency_steps = p['latency_steps']

    # Inverted Pendulum PID Controller Parameters
    Kp = 50.0  # Proportional gain
    Ki = 0.1   # Integral gain
    Kd = 5.0   # Derivative gain

    # Initialize controller states
    integral_error = 0.0
    prev_error = 0.0

    def control(obs, t):
        nonlocal integral_error, prev_error

        # Unpack observations
        x, th_1, x_dot, th_dot_1 = obs

        # Calculate desired angle
        if t < 6.0:
            # Swing-up phase: try to get the pendulum to the upright position
            desired_th_1 = 0.0
        else:
            # Balance phase: keep the pendulum upright and move the cart to the target
    
```

**track/g213** #4: import:scipy.optimize

```python
import numpy as np
from scipy.optimize import minimize

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    
    # Define the system dynamics
    def dynamics(state, force):
        x, theta = state
        x_dot, theta_dot = state[2:]
        
        # Equations of motion for the cart-pole system
        num = force + link_mass * link_length * theta_dot**2 * np.sin(theta)
        den = cart_mass + link_mass
        x_ddot = num / den
        
        theta_ddot = (-force * np.cos(theta) - link_mass * link_length * theta_dot**2 * np.cos(theta) * np.sin(theta) + 
                      (cart_mass + link_mass) * gravity * np.sin(theta)) / (link_length * (cart_mass + link_mass * np.sin(theta)**2))
        
        return np.array([x_dot, theta_dot, x_ddot, theta_ddot])
    
    # D
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**balance/g17** #1 reward 0.859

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
    I = (1/3) * link_mass * link_length**2  # Moment of inertia for a uniform slender rod
    l = link_length / 2  # Distance from pivot to center of mass

    # Linearized system matrices around the upright position (theta = 0)
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -(gravity * l) / I, 0, 0],
        [0, 0, 0, 0]
    ])
    
    B = np.array([
        [0],
        [0],
        [0],
        [1 / I]
    ])
    
    C = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ])
    
    Q = np.diag([1, 100, 1, 100])  # State cost matrix
    R = np.array([[1]])  # Control cost matrix
    
    # Solve the Continuous Algebraic Riccati Equation ( CARE )
    P = solve_continuous_are(A, B, Q, R)
    
    # Compute the optimal gain matrix K
    K = np.dot(np.linalg.inv(R), np.dot(B.T, P))
    
    de
```

**robust_balance/g213** #1 reward 0.852

```python
import numpy as np

def make_controller(p):
    # Extract parameters from the dictionary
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
    
    # PID gains (these can be tuned based on system response)
    Kp = 100.0
    Ki = 10.0
    Kd = 10.0
    
    # Initialize integral term and previous error
    integral = 0.0
    prev_error = 0.0
    
    def control(obs, t):
        nonlocal integral, prev_error
        
        # Extract observations
        x, th_1, x_dot, th_dot_1 = obs
        
        # Calculate errors
        position_error = x - target_x
        angle_error = th_1
        
        # Calculate derivative of error
        derivative = (angle_error - prev_error) / dt
        
        # Update integral term
        integral += angle_error * dt
        
        # Calculate control effort using PID formula
        u = -Kp * angle_error - Ki * integral - Kd * derivative
        
        # Apply saturation to ensure t
```

**robust_balance/g213** #4 reward 0.842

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
    
    # Pendulum parameters
    total_length = sum(link_lengths)
    total_mass = cart_mass + sum(link_masses)
    
    # PID controller gains (tuned for robustness)
    Kp = 100.0
    Ki = 10.0
    Kd = 10.0
    
    # Integral term
    integral = 0.0
    
    def control(obs, t):
        nonlocal integral
        
        # Unpack observations
        x, th_1, x_dot, th_dot_1 = obs
        
        # Calculate errors
        position_error = x - target_x
        angle_error = th_1
        
        # Update integral term
        integral += angle_error * dt
        
        # Derivative term
        derivative = th_dot_1
        
        # PID control law
        u = -Kp * angle_error - Ki * integral - Kd * derivative
        
        # Clamp the force to the maximum allowed value
        u = np.clip(u, -max_f
```
