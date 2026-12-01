# Exudyn control benchmark report

Runs: `train_rollouts`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| train_rollouts | overall | 0.101 | 0.003 | 0.014 | 0.111 | 0.992 | 0.003 |
| train_rollouts | train | 0.101 | 0.003 | 0.014 | 0.111 | 0.992 | 0.003 |

## Mean reward per family

| family | train_rollouts |
|---|---|
| balance | 0.135 |
| robust_balance | 0.074 |
| track | 0.095 |

## Failure analysis (`train_rollouts`)

Submission status:

| status | share |
|---|---|
| fail | 66.1% |
| init_error | 17.6% |
| partial | 9.1% |
| runtime_error | 5.4% |
| invalid_action | 0.7% |
| load_error | 0.3% |
| violation | 0.3% |
| pass | 0.3% |
| no_code | 0.2% |
| timeout | 0.0% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| angle_limit | 60.3% |
| init_error | 17.7% |
| horizon | 11.1% |
| runtime_error | 5.5% |
| cart_limit | 4.8% |
| invalid_action | 0.6% |
| timeout | 0.0% |

Most common controller errors (numbers replaced by N):

| error | count |
|---|---|
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'lqr'. Did you mean: 'qr'?` | 396 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'place_poles'` | 203 |
| `init_error: IndexError: index N is out of bounds for axis N with size N` | 166 |
| `init_error: numpy.linalg.LinAlgError: Failed to find a finite solution.` | 144 |
| `init_error: AttributeError: module 'numpy.linalg' has no attribute 'solve_discrete_are'` | 87 |
| `invalid_action: control() must return one finite number` | 65 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'place'` | 60 |
| `init_error: ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after N dimensions.` | 44 |
| `init_error: ValueError: Matrix a and q should have the same shape.` | 43 |
| `init_error: numpy.linalg.LinAlgError: Singular matrix` | 37 |
| `runtime_error: IndexError: list index out of range` | 33 |
| `init_error: NameError: name 'scipy' is not defined` | 32 |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (31)

| rule | count |
|---|---|
| `syntax_error:line 27` | 3 |
| `syntax_error:line 30` | 3 |
| `syntax_error:line 17` | 3 |
| `syntax_error:line 47` | 2 |
| `import:scipy.optimize` | 2 |
| `private_attr:__dict__` | 2 |
| `private_attr:_states` | 1 |
| `import:numpy.linalg` | 1 |
| `syntax_error:line 31` | 1 |
| `syntax_error:line 29` | 1 |
| `syntax_error:line 2` | 1 |
| `import:matplotlib.pyplot` | 1 |
| `syntax_error:line 37` | 1 |
| `syntax_error:line 25` | 1 |
| `syntax_error:line 41` | 1 |
| `syntax_error:line 15` | 1 |
| `name:locals` | 1 |
| `syntax_error:line 34` | 1 |
| `syntax_error:line 24` | 1 |
| `syntax_error:line 38` | 1 |
| `syntax_error:line 14` | 1 |
| `syntax_error:line 35` | 1 |

**track/g115** #0: syntax_error:line 27

```python
import numpy as np
import scipy.linalg as la

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    
    # Pendulum parameters
    a = cart_mass + link_mass
    b = link_mass * link_length / 2
    c = link_mass * link_length ** 2 / 3
    
    # State space matrices for the linearized inverted pendulum
    A = np.array([[0, 0, 1, 0],
                  [0, 0, 0, 1],
                  [0, gravity / b, -1 / a, 0],
                  [0, gravity * c / b, 0, -1 / c]])
    
    B = np.array([[0],
                  [0],
                  1 / a,
                  0]])
    
    C = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]])
    
    # Desired poles for the controller (poles should be close to the imaginary axis for stability)
    desired_poles = [-2, -3, -2 + 1j, -2 - 1j]
    
    # Design the state feedba
```

**balance/g116** #0: private_attr:_states

```python
import numpy as np
from scipy import linalg, signal

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    
    # Combined moment of inertia
    I = (1/3) * link_mass * link_length**2
    
    # State-space matrices
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, gravity / (cart_mass + link_mass), 0, 0],
        [0, gravity * (cart_mass / I), 0, 0]
    ])
    
    B = np.array([
        [0],
        [0],
        [1 / (cart_mass + link_mass)],
        [link_length / I]
    ])
    
    # Desired closed-loop poles
    poles = np.array([-1.0, -1.0, -2.0, -2.0])
    
    # State feedback controller gain
    K, _, _ = linalg.lqr(A, B, Q=np.eye(4), R=np.array([[1]]))
    
    # Filter design (optional) for smoothing control input
    wn = 0.5  # Natural frequen
```

**robust_balance/g172** #0: import:numpy.linalg

```python
import numpy as np
from numpy.linalg import inv

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    latency_steps = p['latency_steps']
    
    # Inverted pendulum parameters
    I = (1/3) * link_mass * link_length**2  # Moment of inertia for the link
    A = np.array([
        [0, 1, 0, 0],
        [0, 0, -gravity * I / (cart_mass * link_length**2), 0],
        [0, 0, 0, 1],
        [0, 0, 3 * gravity / link_length, 0]
    ])
    
    B = np.array([
        [0],
        [1 / (cart_mass * link_length)],
        [0],
        [-1 / link_length]
    ])
    
    # LQR controller design
    Q = np.diag([1, 1, 0.1, 0.1])  # State cost matrix
    R = 1e-5  # Control cost matrix
    
    # Solve the discrete-time algebraic Riccati equation
    P = inv(Q)
    for _ in range(100):  # Iteratively solve for P
        
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**robust_balance/g66** #0 reward 0.960

```python
import numpy as np
from scipy import linalg

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    dt = p['dt']
    latency_steps = p['latency_steps']
    
    # Linearized dynamics around the upright position
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -gravity/link_length, 0, 0],
        [0, 0, 0, 0]
    ])
    
    B = np.array([
        [0],
        [0],
        [1/cart_mass],
        [1/(cart_mass * link_length)]
    ])
    
    # Q and R matrices for the LQR
    Q = np.diag([1, 1, 1, 1])  # State cost matrix
    R = np.array([[1]])  # Control cost matrix
    
    # Solve the LQR problem
    P = linalg.solve_continuous_are(A, B, Q, R)
    K = np.dot(linalg.inv(R), np.dot(B.T, P))
    
    # Control function
    def control(obs, t):
        x, th_1, x_dot, th_dot_1 = obs
        # Linearize around the upright position
        x_diff = x - p['target_x']
        th_1_diff = th_1
        x_dot_diff = x_dot
        th_dot_1_diff = th_dot_1
        
        # State vector
        state = np.array([x_diff, th_1_diff, x_dot_
```

**track/g162** #0 reward 0.932

```python
import numpy as np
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
    
    # Simplify for a single inverted pendulum on a cart
    link_mass = link_masses[0]
    link_length = link_lengths[0]
    
    # Parameters for LQR
    A = np.array([[0, 0, 1, 0],
                  [0, 0, 0, 1],
                  [0, -gravity/link_length, 0, 0],
                  [0, 0, 0, 0]])
    
    B = np.array([[0],
                  [0],
                  [1/cart_mass],
                  [1/(link_mass*link_length**2)]])
    
    # State: [x, th, x_dot, th_dot]
    Q = np.diag([1, 100, 1, 100])  # Penalize position and angle more than velocity
    R = np.array([[1]])
    
    # Solve LQR problem
    P = linalg.solve_continuous_are(A, B, Q, R)
    K = linalg.inv(R) @ (B.T @ P)
    
    def control(obs, t):
        # Extract state from observation
        x, th, x_dot, th_dot = obs
        
        # State error
        error_x = x - target_x
        error_th = th  # Keep th
```

**robust_balance/g136** #0 reward 0.921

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

    # System parameters
    m_c = cart_mass
    m_l = link_masses[0]
    l_l = link_lengths[0]

    # Linearized system matrices around the upright position (x, th) = (0, 0)
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -(m_l * l_l) * gravity / (m_c * l_l + m_l * l_l / 4), 0, 0],
        [0, 3 * gravity / (2 * l_l), 0, 0]
    ])

    B = np.array([
        [0],
        [0],
        [1 / (m_c + m_l)],
        [1 / (m_c * l_l + m_l * l_l / 4)]
    ])

    # Q and R matrices for LQR
    Q = np.diag([1, 10, 0.1, 0.1])
    R = np.array([[1]])

    # Solve the discrete-time algebraic Riccati equation
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P

    # Control function
    def control(obs, t):
        # Extract stat
```
