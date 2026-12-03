# Exudyn control benchmark report

Runs: `train_rollouts`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| train_rollouts | overall | 0.105 | 0.004 | 0.014 | 0.118 | 0.975 | 0.016 |
| train_rollouts | train | 0.105 | 0.004 | 0.014 | 0.118 | 0.975 | 0.016 |

## Mean reward per family

| family | train_rollouts |
|---|---|
| balance | 0.135 |
| robust_balance | 0.075 |
| track | 0.103 |

## Failure analysis (`train_rollouts`)

Submission status:

| status | share |
|---|---|
| fail | 61.2% |
| init_error | 18.7% |
| partial | 8.9% |
| runtime_error | 7.7% |
| violation | 1.6% |
| load_error | 0.7% |
| invalid_action | 0.7% |
| pass | 0.3% |
| no_code | 0.2% |
| timeout | 0.0% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| angle_limit | 55.2% |
| init_error | 19.2% |
| horizon | 11.8% |
| runtime_error | 7.8% |
| cart_limit | 5.3% |
| invalid_action | 0.7% |
| timeout | 0.0% |

Most common controller errors (numbers replaced by N):

| error | count |
|---|---|
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'lqr'. Did you mean: 'qr'?` | 193 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'place_poles'` | 134 |
| `init_error: IndexError: index N is out of bounds for axis N with size N` | 101 |
| `init_error: numpy.linalg.LinAlgError: Failed to find a finite solution.` | 89 |
| `init_error: AttributeError: module 'numpy.linalg' has no attribute 'solve_discrete_are'` | 48 |
| `init_error: ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after N dimensions.` | 44 |
| `invalid_action: control() must return one finite number` | 43 |
| `init_error: NameError: name 'scipy' is not defined` | 43 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'place'` | 38 |
| `init_error: IndexError: list index out of range` | 33 |
| `runtime_error: IndexError: index N is out of bounds for axis N with size N` | 29 |
| `runtime_error: UnboundLocalError: cannot access local variable 'integral' where it is not associated with a value` | 27 |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (101)

| rule | count |
|---|---|
| `import:scipy.optimize` | 5 |
| `syntax_error:line 25` | 4 |
| `syntax_error:line 30` | 4 |
| `syntax_error:line 28` | 3 |
| `syntax_error:line 52` | 3 |
| `syntax_error:line 17` | 3 |
| `syntax_error:line 29` | 3 |
| `syntax_error:line 32` | 3 |
| `syntax_error:line 39` | 3 |
| `syntax_error:line 24` | 3 |
| `syntax_error:line 44` | 2 |
| `import:control` | 2 |
| `syntax_error:line 22` | 2 |
| `syntax_error:line 73` | 2 |
| `syntax_error:line 45` | 2 |
| `syntax_error:line 4` | 2 |
| `syntax_error:line 56` | 2 |
| `syntax_error:line 49` | 2 |
| `syntax_error:line 54` | 2 |
| `name:locals` | 2 |
| `syntax_error:line 40` | 2 |
| `syntax_error:line 35` | 2 |
| `syntax_error:line 55` | 2 |
| `syntax_error:line 27` | 2 |
| `syntax_error:line 19` | 2 |
| `syntax_error:line 31` | 2 |
| `syntax_error:line 36` | 2 |
| `import:numpy.linalg` | 2 |
| `syntax_error:line 9` | 1 |
| `syntax_error:line 15` | 1 |
| `syntax_error:line 10` | 1 |
| `syntax_error:line 43` | 1 |
| `syntax_error:line 34` | 1 |
| `syntax_error:line 18` | 1 |
| `syntax_error:line 5` | 1 |
| `syntax_error:line 23` | 1 |
| `syntax_error:line 7` | 1 |
| `syntax_error:line 65` | 1 |
| `syntax_error:line 53` | 1 |
| `import:scipy.lqr` | 1 |
| `syntax_error:line 61` | 1 |
| `syntax_error:line 33` | 1 |
| `syntax_error:line 13` | 1 |
| `syntax_error:line 64` | 1 |
| `name:globals` | 1 |
| `syntax_error:line 20` | 1 |
| `syntax_error:line 41` | 1 |
| `syntax_error:line 84` | 1 |
| `syntax_error:line 72` | 1 |
| `syntax_error:line 60` | 1 |
| `name:input` | 1 |
| `syntax_error:line 59` | 1 |
| `syntax_error:line 26` | 1 |
| `syntax_error:line 11` | 1 |
| `syntax_error:line 16` | 1 |
| `syntax_error:line 14` | 1 |
| `syntax_error:line 85` | 1 |
| `syntax_error:line 21` | 1 |
| `import:matplotlib.pyplot` | 1 |

**robust_balance/g85** #0: syntax_error:line 9

```python
import numpy as np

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
    
    # Calculate total length and moment of inertia for the links
    total_length = sum(link_lengths)
    I = 0
    for i in range(n_links):
        I += (1/12) * link_masses[i] * link_lengths[i]**2  # Moment of inertia of a slender rod
    
    # PID gains (tuned for robustness and performance)
    Kp = 100.0
    Ki = 5.0
    Kd = 5.0
    
    # Integral term and previous derivative term initialization
    integral = 0.0
    prev_error = 0.0
    
    def control(obs, t):
        nonlocal integral, prev_error
        x, th_1, x_dot, th_dot_1 = obs
        
        # Error computation
        position_error
```

**robust_balance/g85** #0: syntax_error:line 28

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
    
    # Inverted Pendulum Parameters
    total_mass = cart_mass + np.sum(link_masses)
    total_length = np.sum(link_lengths)
    
    # PID Controller Parameters (tuned for robustness)
    Kp = 5.0
    Ki = 0.1
    Kd = 0.01
    
    # Initialize PID controller state
    integral = 0.0
    prev_error = 0.0
    force command_buffer = [0.0] * latency_steps

    def control(obs, t):
        nonlocal integral, prev_error, force_command_buffer
        
        # Extract observations
        x, th_1, x_dot, th_dot_1 = obs
        
        # Calculate errors
        position_error = x - target_x
        angle_error = th_
```

**balance/g79** #0: syntax_error:line 25

```python
import numpy as np
from scipy import linalg

def make_controller(p):
    # Parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    
    # Derived parameters
    I = link_mass * link_length**2 / 12  # Moment of inertia for a uniform slender rod
    
    # Linearized system matrices around the upright position (x = 0, th_1 = 0, x_dot = 0, th_dot_1 = 0)
    A = np.array([[0, 0, 1, 0],
                  [0, 0, 0, 1],
                  [0, gravity / cart_mass, 0, 0],
                  [0, -gravity / link_length, 0, 0]])
    
    B = np.array([[0],
                  [0],
                  1 / cart_mass,
                  1 / I]])
    
    C = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0],  # th_1 is already in radians
                  [0, 0, 1, 0],
                  [0, 0, 0, 1]])
    
    # Discretize the system matrices
    Ad, Bd, _, _ = lin
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**track/g198** #0 reward 0.953

```python
import numpy as np
from scipy.linalg import solve_continuous_are

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    dt = p['dt']
    max_force = p['max_force']
    target_x = p['target_x']
    
    # State: [x, th_1, x_dot, th_dot_1]
    # Control: [u]
    
    # Inverted Pendulum dynamic model
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, (link_mass * link_length**2 * gravity) / (cart_mass * link_mass * link_length), 0, 0],
        [0, (gravity * (cart_mass + link_mass)) / (link_length * (cart_mass + (link_mass / 4))), 0, 0]
    ])
    
    B = np.array([
        [0],
        [0],
        [1 / (cart_mass + (link_mass / 4))],
        [1 / (link_length * (cart_mass + (link_mass / 4)))]
    ])
    
    # Design LQR controller
    Q = np.diag([1, 10, 0.1, 0.1])  # State cost matrix
    R = np.array([[0.1]])  # Control cost matrix
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    
    # Reference state: [target_x, 0, 0, 0]
    ref_state = np.array([target_x, 0, 0, 0])
    
    def control(obs, 
```

**robust_balance/g115** #0 reward 0.945

```python
import numpy as np
from scipy.linalg import solve_continuous_are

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
    
    # Calculate moments of inertia for each link
    link_inertias = [m * l**2 / 12 for m, l in zip(link_masses, link_lengths)]
    
    # State Space Representation
    # Define the state: [x, th_1, x_dot, th_dot_1]
    # System matrices for a single link inverted pendulum on a cart
    
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -gravity/link_lengths[0], 0, 0],
        [0, 0, 0, 0]
    ])
    
    B = np.array([[0], [0], [1/cart_mass], [1/link_inertias[0]]])
    
    # Linear Quadratic Regulator (LQR) Design
    Q = np.diag([1, 100, 1, 100])  # State weight matrix
    R = np.array([[0.1]])  # Control weight matrix
    
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ (B.T @ P)
    
    # Initialize control list 
```

**track/g105** #0 reward 0.927

```python
import numpy as np
import scipy.linalg as linalg

def make_controller(p):
    # Nominal parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    dt = p['dt']
    target_x = p['target_x']
    
    # Linearized system matrices around the upright position
    # State vector: [x, th_1, x_dot, th_dot_1]
    # Control input: u (cart force)
    
    # System dynamics in state-space form: dx/dt = A*x + B*u
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -gravity/link_length, 0, 0],
        [0, (link_mass * gravity / (cart_mass * link_length**2)), 0, 0]
    ])
    
    B = np.array([
        [0],
        [0],
        [1/cart_mass],
        [1/(cart_mass * link_length**2)]
    ])
    
    # Q matrix for state cost (weights on state variables)
    Q = np.diag([10, 100, 1, 100])  # Higher weight on angles to keep pendulum upright
    
    # R matrix for control cost (weight on control effort)
    R = np.array([[1]])
    
    # Solve for the LQR gain matrix
    P = linalg.solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ (B.T @ P)
    
    def control(obs, t):
        
```
