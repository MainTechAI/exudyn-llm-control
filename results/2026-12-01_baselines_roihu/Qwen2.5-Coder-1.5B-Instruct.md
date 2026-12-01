# Exudyn control benchmark report

Runs: `roihu-base-Qwen2.5-Coder-1.5B-Instruct`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-base-Qwen2.5-Coder-1.5B-Instruct | overall | 0.002 | 0.000 | 0.000 | 0.000 | 0.729 | 0.088 |
| roihu-base-Qwen2.5-Coder-1.5B-Instruct | test | 0.002 | 0.000 | 0.000 | 0.000 | 0.786 | 0.018 |
| roihu-base-Qwen2.5-Coder-1.5B-Instruct | test_ood | 0.001 | 0.000 | 0.000 | 0.000 | 0.812 | 0.031 |
| roihu-base-Qwen2.5-Coder-1.5B-Instruct | train | 0.002 | 0.000 | 0.000 | 0.000 | 0.717 | 0.100 |

## Mean reward per family

| family | roihu-base-Qwen2.5-Coder-1.5B-Instruct |
|---|---|
| balance | 0.001 |
| double_balance | 0.001 |
| robust_balance | 0.004 |
| swing_up | 0.000 |
| track | 0.000 |
| triple_balance | 0.002 |

## Failure analysis (`roihu-base-Qwen2.5-Coder-1.5B-Instruct`)

Submission status:

| status | share |
|---|---|
| runtime_error | 34.2% |
| init_error | 29.2% |
| load_error | 17.1% |
| violation | 8.8% |
| fail | 8.3% |
| invalid_action | 1.2% |
| no_code | 1.2% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| runtime_error | 46.9% |
| init_error | 40.1% |
| angle_limit | 11.4% |
| invalid_action | 1.7% |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (50)

| rule | count |
|---|---|
| `missing:make_controller` | 38 |
| `private_attr:_forward_dynamics` | 8 |
| `private_attr:_backward_dynamics` | 8 |
| `private_attr:_control_action` | 6 |
| `private_attr:_filter_signal` | 3 |
| `private_attr:_define_equations_of_motion` | 2 |
| `syntax_error:line 52` | 2 |
| `syntax_error:line 62` | 2 |
| `private_attr:_compute_control` | 2 |
| `private_attr:_observation_noise` | 2 |
| `name:input` | 1 |
| `syntax_error:line 44` | 1 |
| `syntax_error:line 21` | 1 |
| `syntax_error:line 45` | 1 |
| `syntax_error:line 17` | 1 |
| `syntax_error:line 10` | 1 |
| `private_attr:_filter_input` | 1 |
| `private_attr:_compute_control_input` | 1 |
| `private_attr:_smooth_output` | 1 |
| `private_attr:_smooth_u` | 1 |
| `private_attr:_state_noise` | 1 |
| `private_attr:_smooth_control` | 1 |
| `private_attr:_smoothness_penalty` | 1 |
| `private_attr:_controller` | 1 |
| `private_attr:_filter_observation` | 1 |
| `private_attr:_controller_loop` | 1 |
| `private_attr:_state_feedback` | 1 |
| `private_attr:_pid_control` | 1 |

**balance/g0** #1: missing:make_controller

```python
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

# Define constants
n_links = 2
cart_mass = 1.01
link_masses = [0.46] * n_links
link_lengths = [0.94] * n_links
gravity = 9.81
max_force = 20.4
dt = 0.02
cart_limit = 0.1
target_x = 0.0
latency_steps = 3

# Initialize matrices
Q_cart = np.diag([0.05, 0.05])
R_link = np.eye(n_links)
A = np.zeros((n_links + 1, n_links + 1))
B = np.zeros((n_links + 1, 1))
C = np.ones((1, n_links + 1))

# Set up system dynamics
for i in range(n_links):
    A[i, i] = 1 - np.cos(link_angles[i]) * dt
    A[i, i+1] = np.sin(link_angles[i]) * dt
    B[i] = np.array([-np.sin(link_angles[i])])
    C[i+1] = np.array([np.cos(link_angles[i])])

# Initialize state matrix
x = np.zeros((n_links + 1, 1))

# Initialize control law
K_cart = np.zeros((n_links + 1, 1))

# Function to compute Lyapunov matrix
def lyapunov_matrix(Q, R, A, B):
    P = solve_continuous_lyapunov(A, R)
    QP = np.dot(np.dot(P, Q), P.T)
    return QP

# Compute Lyapunov matrices
```

**balance/g1** #5: private_attr:_define_equations_of_motion

```python
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.signal import find_peaks
import math

class CartPendulumSystem:
    def __init__(self, params):
        self.n_links = params['n_links']
        self.cart_mass = params['cart_mass']
        self.link_masses = params['link_masses']
        self.link_lengths = params['link_lengths']
        self.gravity = params['gravity']
        self.max_force = params['max_force']
        self.dt = params['dt']
        self.cart_limit = params['cart_limit']
        self.target_x = params['target_x']

        # Initialize the state vector
        self.state = np.zeros(6)

        # Initialize the dynamic matrix A
        self.A = np.zeros((6, 6))

        # Initialize the input matrix B
        self.B = np.zeros((6, 1))

        # Initialize the control matrix K
        self.K = np.eye(6)

        # Initialize the cost matrices Q and R
        self.Q = np.diag([1e5 * np.ones(self.n_links + 1), 1e5 * np.ones(self.n_links + 
```

**balance/g2** #0: name:input

```python
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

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

    def calculate_link_angles(th1):
        theta1 = th1 + np.pi / 2  # Convert to standard polar coordinates
        theta2 = np.arccos((link_lengths[0] * np.cos(theta1)) / (link_lengths[0] + link_lengths[1]))
        theta3 = np.arcsin((link_lengths[1] * np.sin(theta1) + link_lengths[0] * np.cos(theta1)) / (np.sqrt(link_lengths[0]**2 + link_lengths[1]**2)))
        return theta2, theta3

    def calculate_state_error(state):
        x, theta1, x_dot, theta_dot_1 = state
        theta2, theta3 = calculate_link_angles(theta1)
        link_positions = np.array([0, link_lengths[0], link_length
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**robust_balance/g0** #3 reward 0.036

```python
import numpy as np
from scipy.linalg import solve
from scipy.signal import butter

def make_controller(p):
    def control(obs, t):
        cart_pos, cart_angle, cart_vel, link_angle_vel = obs
    
        # Calculate errors
        x_err = cart_pos - p['target_x']
        th_err = cart_angle - 0  # upright
        
        # Control law
        force = -p['max_force'] * np.sin(th_err / 180 * np.pi)
        
        # Apply force with delay
        if t >= p['latency_steps']:
            return force
        else:
            return 0
        
    return control

```

**robust_balance/g7** #6 reward 0.032

```python
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

def make_controller(p):
    def control(obs, t):
        cart_pos, theta1, cart_vel, theta1_vel = obs
        target_x = p['target_x']
        
        # Control law: proportional to error in position and velocity
        Kp_position = 10.0
        Kd_position = 0.1
        Kp_velocity = 10.0
        Kd_velocity = 0.1
        
        error_pos = target_x - cart_pos
        error_vel = cart_vel
        
        force = Kp_position * error_pos + Kd_position * error_vel
        
        # Apply force after 2 control periods
        if t >= 2 * p['dt']:
            return force
        else:
            return 0.0
    
    return control

```

**robust_balance/g15** #6 reward 0.031

```python
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

def make_controller(p):
    def control(obs, t):
        cart_pos, cart_angle, cart_vel, link_angle = obs
        
        # Calculate desired control input
        if np.abs(cart_pos - p['target_x']) > 1.8:
            return 0  # Cart out of bounds
        elif np.any(np.abs(link_angle) > 20 * np.pi / 180):
            return 0  # Link out of bounds
        else:
            # Control law: proportional to velocity and angle difference
            control_input = -p['max_force'] * (cart_vel + np.sin(cart_angle))
            
        return control_input
    
    return control

```
