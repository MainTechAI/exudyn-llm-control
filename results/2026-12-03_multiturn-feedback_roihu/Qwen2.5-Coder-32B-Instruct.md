# Exudyn control benchmark report

Runs: `roihu-fb3-Qwen2.5-Coder-32B-Instruct`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-fb3-Qwen2.5-Coder-32B-Instruct | overall | 0.024 | 0.003 | 0.011 | 0.010 | 0.998 | 0.001 |
| roihu-fb3-Qwen2.5-Coder-32B-Instruct | test | 0.016 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| roihu-fb3-Qwen2.5-Coder-32B-Instruct | test_ood | 0.003 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| roihu-fb3-Qwen2.5-Coder-32B-Instruct | train | 0.025 | 0.002 | 0.008 | 0.013 | 0.998 | 0.002 |
| roihu-fb3-Qwen2.5-Coder-32B-Instruct | train_heldout | 0.026 | 0.004 | 0.017 | 0.009 | 0.998 | 0.000 |

## Mean reward per family

| family | roihu-fb3-Qwen2.5-Coder-32B-Instruct |
|---|---|
| balance | 0.025 |
| double_balance | 0.004 |
| robust_balance | 0.025 |
| swing_up | 0.003 |
| track | 0.025 |
| triple_balance | 0.000 |

## Multi-turn with simulation feedback (`roihu-fb3-Qwen2.5-Coder-32B-Instruct`, 3 turns)

Every turn's controller is graded on the hidden randomised episodes (same seeds for all turns of a conversation). `has_code` = the turn answered with a code block, `changed` = its code differs from the previous turn's.

| turn | mean_reward | pass@1 | episode_survival | has_code | changed |
|---|---|---|---|---|---|
| 1 | 0.016 | 0.004 | 0.005 | 1.000 | 0.000 |
| 2 | 0.020 | 0.003 | 0.010 | 1.000 | 0.989 |
| 3 | 0.024 | 0.003 | 0.010 | 1.000 | 0.990 |

Same number of attempts without feedback: pass@3 of independent turn-1 samples = **0.011** vs pass@1 after 3 turns = **0.003** (Olausson et al., ICLR 2024).

Outcome of turn 1 -> turn 3:

| turn 1 | turn 3 | answers |
|---|---|---|
| init_error | init_error | 327 |
| fail | fail | 271 |
| init_error | fail | 219 |
| runtime_error | runtime_error | 51 |
| fail | runtime_error | 50 |
| init_error | runtime_error | 44 |
| runtime_error | fail | 34 |
| fail | init_error | 16 |
| load_error | init_error | 5 |
| violation | fail | 4 |
| invalid_action | runtime_error | 3 |
| runtime_error | invalid_action | 3 |

Example conversation (`track/g209`, reward 0.00 -> 0.93 -> 0.97):

**Turn 1** (init_error, reward 0.00):

```python
import numpy as np
from scipy.linalg import solve_continuous_are
import math

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_masses = p['link_masses']
    link_lengths = p['link_lengths']
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    
    # System parameters
    m_c = cart_mass
    m_p = link_masses[0]
    L = link_lengths[0]
    I_p = (1/3) * m_p * L**2  # Moment of inertia of the pendulum
    
    # State space representation
    # x = [x, theta, x_dot, theta_dot]
    # Define the system matrices A and B
    g = gravity
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, (m_p * g) / (m_c + m_p), -(m_p * L) / (m_c + m_p), 0],
        [0, (g * (m_c + m_p)) / (I_p + m_p * L**2), -(m_p * L * x_dot) / (I_p + m_p * L**2), 0]
    ])
    
    B = np.array([0, 0, 1 / (m_c + m_p), L / (I_p + m_p * L**2)])
    
    # Define the Q and R matrices
    Q = np.diag([10, 50, 1, 10])  # Penalize position, angle, velocity, angular velocity
    R = np.array([[1]])  # Penalize control effort
    
    # Solve the Algebraic Riccati Equation
    P = solve_continuous_are(A, B, Q, R)
    
    # Calculate the LQR gain matrix
    K = np.linalg.inv(R) @ B.T @ P
    
    def control(obs, t):
        # Current state
        x, th, x_dot, th_dot = obs
        
        # Error from the target position
        x_error = x - target_x
        
        # State vector
        st```

Feedback shown to the model:

```text
Test run in the simulator on the NOMINAL plant (masses and lengths exactly as stated; the evaluation plants differ by up to +-20%), with the task's sensor noise. 1 episode of 10 s.

Episode 1 (target x = +0.39 m): make_controller(p) raised NameError: name 'x_dot' is not defined
```

**Turn 2** (pass, reward 0.93):

```python
import numpy as np
from scipy.linalg import solve_continuous_are
import math

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_masses = p['link_masses']
    link_lengths = p['link_lengths']
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    
    # System parameters
    m_c = cart_mass
    m_p = link_masses[0]
    L = link_lengths[0]
    I_p = (1/3) * m_p * L**2  # Moment of inertia of the pendulum
    
    # State space representation
    # x = [x, theta, x_dot, theta_dot]
    # Define the system matrices A and B
    g = gravity
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, (m_p * g) / (m_c + m_p), -(m_p * L) / (m_c + m_p), 0],
        [0, (g * (m_c + m_p)) / (I_p + m_p * L**2), 0, 0]
    ])
    
    B = np.array([0, 0, 1 / (m_c + m_p), L / (I_p + m_p * L**2)]).reshape(-1, 1)
    
    # Define the Q and R matrices
    Q = np.diag([10, 50, 1, 10])  # Penalize position, angle, velocity, angular velocity
    R = np.array([[1]])  # Penalize control effort
    
    # Solve the Algebraic Riccati Equation
    P = solve_continuous_are(A, B, Q, R)
    
    # Calculate the LQR gain matrix
    K = np.linalg.inv(R) @ B.T @ P
    
    def control(obs, t):
        # Current state
        x, th, x_dot, th_dot = obs
        
        # Error from the target position
        x_error = x - target_x
        
        # State vector
        state = np.array([x_error```

Feedback shown to the model:

```text
Test run in the simulator on the NOMINAL plant (masses and lengths exactly as stated; the evaluation plants differ by up to +-20%), with the task's sensor noise. 1 episode of 10 s.

Episode 1 (target x = +0.39 m): survived the full 10 s. Episode score 0.94. Over the second half: RMS cart position error 0.023 m (tolerance 0.1 m) -> cart score 0.77; RMS link angle 0.12 deg (tolerance 2 deg) -> angle score 0.94; RMS change of u between steps 0.33 N (tolerance 6.37 N) -> smoothness score 0.95.
Force u: RMS 0.59 N, at the +-25.48 N limit 0% of the time.
Trajectory (true state, u = commanded force; th_1 from the vertical; positive angle = leaning towards -x):
  t [s]   x [m]  th_1 [deg]  u [N]
   0.02  +0.014       +2.44  -4.73
   1.02  -0.018       -0.67  +0.30
   2.02  +0.172       +0.09  -0.00
   3.02  +0.349       +0.46  -0.06
   4.02  +0.437       +0.51  -0.26
   5.02  +0.443       +0.20  -0.41
   6.00  +0.417       +0.10  -0.27
   7.00  +0.384       -0.12  -0.24
   8.00  +0.376       +0.01  +0.17
   9.00  +0.375       -0.11  -0.14
  10.00  +0.385       -0.08  +0.21
```

**Turn 3** (pass, reward 0.97):

```python
import numpy as np
from scipy.linalg import solve_continuous_are
import math

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_masses = p['link_masses']
    link_lengths = p['link_lengths']
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    
    # System parameters
    m_c = cart_mass
    m_p = link_masses[0]
    L = link_lengths[0]
    I_p = (1/3) * m_p * L**2  # Moment of inertia of the pendulum
    
    # State space representation
    # x = [x, theta, x_dot, theta_dot]
    # Define the system matrices A and B
    g = gravity
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, (m_p * g) / (m_c + m_p), -(m_p * L) / (m_c + m_p), 0],
        [0, (g * (m_c + m_p)) / (I_p + m_p * L**2), 0, 0]
    ])
    
    B = np.array([0, 0, 1 / (m_c + m_p), L / (I_p + m_p * L**2)]).reshape(-1, 1)
    
    # Define the Q and R matrices
    Q = np.diag([10, 50, 1, 10])  # Penalize position, angle, velocity, angular velocity
    R = np.array([[0.1]])  # Penalize control effort less to allow smoother control
    
    # Solve the Algebraic Riccati Equation
    P = solve_continuous_are(A, B, Q, R)
    
    # Calculate the LQR gain matrix
    K = np.linalg.inv(R) @ B.T @ P
    
    def control(obs, t):
        # Current state
        x, th, x_dot, th_dot = obs
        
        # Error from the target position
        x_error = x - target_x
        
        # State vector
```


## Failure analysis (`roihu-fb3-Qwen2.5-Coder-32B-Instruct`)

Submission status:

| status | share |
|---|---|
| fail | 50.6% |
| init_error | 33.7% |
| runtime_error | 14.4% |
| invalid_action | 0.6% |
| pass | 0.3% |
| partial | 0.3% |
| violation | 0.1% |
| load_error | 0.1% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| angle_limit | 46.0% |
| init_error | 33.7% |
| runtime_error | 14.4% |
| cart_limit | 4.4% |
| horizon | 1.0% |
| invalid_action | 0.6% |

Most common controller errors (numbers replaced by N):

| error | count |
|---|---|
| `init_error: ValueError: Expected at least a N-D array` | 82 |
| `init_error: ValueError: at least one of the requested pole is repeated more than rank(B) times` | 36 |
| `init_error: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature (n?,k),(k,m?)->(n?,m?)` | 33 |
| `runtime_error: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature (n?,k),(k,m?)->(n?,m?)` | 25 |
| `init_error: numpy.linalg.LinAlgError: Failed to find a finite solution.` | 22 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'lqr'. Did you mean: 'qr'?` | 19 |
| `init_error: ValueError: Matrix a and b should have the same number of rows.` | 16 |
| `runtime_error: ValueError: operands could not be broadcast together with shapes (N,) (N,)` | 13 |
| `init_error: ValueError: all the input array dimensions except for the concatenation axis must match exactly, but along dimension N, ` | 12 |
| `init_error: ValueError: Matrix a and q should have the same shape.` | 12 |
| `init_error: ValueError: could not broadcast input array from shape (N,N) into shape (N,N)` | 11 |
| `runtime_error: ValueError: matmul: Input operand N does not have enough dimensions (has N, gufunc core with signature (n?,k),(k,m?)->(n` | 11 |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (1)

| rule | count |
|---|---|
| `import:scipy.optimize` | 1 |

**balance/g5** #0: import:scipy.optimize

```python
import numpy as np
from scipy.optimize import minimize

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_masses = p['link_masses']
    link_lengths = p['link_lengths']
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']

    # Number of links
    n_links = len(link_masses)

    # Inverted pendulum dynamics matrices (linearized around upright position)
    M = np.zeros((n_links + 1, n_links + 1))
    G = np.zeros(n_links + 1)

    # Fill M matrix
    M[0, 0] = cart_mass + sum(link_masses)
    for i in range(n_links):
        M[i + 1, i + 1] = link_masses[i] / 4 + sum(link_masses[i:])
        M[0, i + 1] = M[i + 1, 0] = link_masses[i] * link_lengths[i] / 2

    # Fill G matrix
    for i in range(n_links):
        G[i + 1] = -link_masses[i] * gravity * link_lengths[i] / 2

    # State-space representation
    A = np.zeros((2 * (n_links + 1), 2 * (n_links + 1)))
    B = np.zeros(2 * (n_links
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**track/g209** #1 reward 0.968

```python
import numpy as np
from scipy.linalg import solve_continuous_are
import math

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_masses = p['link_masses']
    link_lengths = p['link_lengths']
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    
    # System parameters
    m_c = cart_mass
    m_p = link_masses[0]
    L = link_lengths[0]
    I_p = (1/3) * m_p * L**2  # Moment of inertia of the pendulum
    
    # State space representation
    # x = [x, theta, x_dot, theta_dot]
    # Define the system matrices A and B
    g = gravity
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, (m_p * g) / (m_c + m_p), -(m_p * L) / (m_c + m_p), 0],
        [0, (g * (m_c + m_p)) / (I_p + m_p * L**2), 0, 0]
    ])
    
    B = np.array([0, 0, 1 / (m_c + m_p), L / (I_p + m_p * L**2)]).reshape(-1, 1)
    
    # Define the Q and R matrices
    Q = np.diag([10, 50, 1, 10])  # Penalize position, angle, velocity, angular velocity
    R = np.array([[0.1]])  # Penalize control effort less to allow smoother control
    
    # Solve the Algebraic Riccati Equation
    P = solve_conti
```

**balance/g211** #7 reward 0.959

```python
import numpy as np
import scipy.linalg as la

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
    
    # Nominal values
    m_c = cart_mass
    m_1 = link_masses[0]
    l_1 = link_lengths[0]
    
    # Controller gains (PID + LQR)
    Kp = 25.0
    Ki = 0.4
    Kd = 12.0
    
    # LQR design
    J = np.array([[m_c + m_1, 0.5 * m_1 * l_1],
                  [0.5 * m_1 * l_1, (1/3) * m_1 * l_1**2]])
    B = np.array([1, 0])
    C = np.array([0, 1])
    R = np.array([[1]])  # Control weight
    Q = np.diag([10, 1, 1, 1])  # State weight
    
    A = np.zeros((4, 4))
    A[0, 2] = 1
    A[1, 3] = 1
    A[2, 1] = -(m_1 * l_1 * gravity) / J[0, 0]
    A[2, 3] = -(0.5 * m_1 * l_1**2 * C @ la.inv(J) @ C) / J[0, 0]
    A[3, 1] = (m_1 * l_1 * gravity) / J[1, 1]
    A[3, 3] = -(0.5 * m_1 * l_1**2 * C @ la.inv(J) @ C) / J[1, 1]
    
    B_lqr = np.zeros((4, 1))
    B_lqr[2, 0] = 1 / J[0, 0]
    B_lqr[3, 0] = (0.5 * m_1 * l
```

**balance/g0** #6 reward 0.911

```python
import numpy as np
from scipy.linalg import solve_continuous_are as care

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']

    # Define the linearized system matrices around the upright equilibrium point
    # State vector: [x, theta, x_dot, theta_dot]
    # Control input: u (force applied to the cart)

    # Linearized dynamics matrices (continuous-time)
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, (-gravity * link_mass * link_length) / cart_mass, 0, 0],
        [0, (gravity * (4*link_mass + cart_mass) * link_length / (2 * cart_mass)) / (link_length**2), 0, 0]
    ])

    B = np.array([[0], [0], [1/cart_mass], [1/(link_length * cart_mass)]])

    # Desired state (upright and at target_x)
    x_ref = np.array([target_x, 0, 0, 0])

    # Define Q and R matrices for LQR
    # Q penalizes deviations from the desired state
    Q = np.diag([1, 100, 0.1, 10])
    # R penalizes control effort
    R = np.array([[1]])

    # Solve the Algebraic R
```
