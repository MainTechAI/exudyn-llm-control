# Exudyn control benchmark report

Runs: `roihu-fb3-Qwen2.5-Coder-14B-Instruct`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-fb3-Qwen2.5-Coder-14B-Instruct | overall | 0.025 | 0.003 | 0.011 | 0.016 | 0.981 | 0.015 |
| roihu-fb3-Qwen2.5-Coder-14B-Instruct | test | 0.011 | 0.000 | 0.000 | 0.000 | 0.982 | 0.018 |
| roihu-fb3-Qwen2.5-Coder-14B-Instruct | test_ood | 0.003 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| roihu-fb3-Qwen2.5-Coder-14B-Instruct | train | 0.033 | 0.006 | 0.025 | 0.025 | 0.983 | 0.017 |
| roihu-fb3-Qwen2.5-Coder-14B-Instruct | train_heldout | 0.020 | 0.000 | 0.000 | 0.010 | 0.977 | 0.015 |

## Mean reward per family

| family | roihu-fb3-Qwen2.5-Coder-14B-Instruct |
|---|---|
| balance | 0.029 |
| double_balance | 0.005 |
| robust_balance | 0.019 |
| swing_up | 0.001 |
| track | 0.030 |
| triple_balance | 0.002 |

## Multi-turn with simulation feedback (`roihu-fb3-Qwen2.5-Coder-14B-Instruct`, 3 turns)

Every turn's controller is graded on the hidden randomised episodes (same seeds for all turns of a conversation). `has_code` = the turn answered with a code block, `changed` = its code differs from the previous turn's.

| turn | mean_reward | pass@1 | episode_survival | has_code | changed |
|---|---|---|---|---|---|
| 1 | 0.017 | 0.003 | 0.010 | 1.000 | 0.000 |
| 2 | 0.020 | 0.002 | 0.013 | 1.000 | 0.863 |
| 3 | 0.025 | 0.003 | 0.016 | 1.000 | 0.832 |

Same number of attempts without feedback: pass@3 of independent turn-1 samples = **0.009** vs pass@1 after 3 turns = **0.003** (Olausson et al., ICLR 2024).

Outcome of turn 1 -> turn 3:

| turn 1 | turn 3 | answers |
|---|---|---|
| init_error | init_error | 332 |
| fail | fail | 329 |
| init_error | fail | 136 |
| init_error | runtime_error | 86 |
| runtime_error | fail | 38 |
| runtime_error | runtime_error | 27 |
| fail | runtime_error | 15 |
| fail | init_error | 14 |
| load_error | fail | 12 |
| load_error | init_error | 10 |
| fail | violation | 9 |
| init_error | violation | 5 |

Example conversation (`balance/g15`, reward 0.00 -> 0.00 -> 0.95):

**Turn 1** (init_error, reward 0.00):

```python
import numpy as np
from scipy import linalg

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    
    # State space representation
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
        [1/(link_mass*link_length**2)]
    ])
    
    C = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ])
    
    # Desired closed-loop poles
    desired_poles = np.array([-1, -1, -2, -2])
    
    # LQR controller design
    Q = np.diag([1, 1, 0.1, 0.1])  # State cost matrix
    R = np.array([[1e-3]])  # Control cost matrix
    
    K, _, _ = linalg.lqr(A, B, Q, R)
    
    def control(obs, t):
        # Extract observations
        x, th_1, x_dot, th_dot_1 = obs
        
        # Error in position and angle
        x_error = x - target_x
        th_1_error = th_1
        
        # Form the state vector
        x_state = np.array([x_error, th_1_error, x_dot, th_dot_1]).reshape(-1, 1)
        
        # Compute control input using LQR
        u = -K @ x_state
        
        # Clip the force to the maximum allowed value
        u = np.clip(u[0], -max_force, max_force)
        
        return u
    
    return control
```

Feedback shown to the model:

```text
Test run in the simulator on the NOMINAL plant (masses and lengths exactly as stated; the evaluation plants differ by up to +-20%), with the task's sensor noise. 1 episode of 10 s.

Episode 1: make_controller(p) raised AttributeError: module 'scipy.linalg' has no attribute 'lqr'. Did you mean: 'qr'?
```

**Turn 2** (init_error, reward 0.00):

```python
import numpy as np
from scipy import linalg

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    
    # State space representation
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
        [1/(link_mass*link_length**2)]
    ])
    
    C = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ])
    
    # Desired closed-loop poles
    desired_poles = np.array([-1, -1, -2, -2])
    
    # LQR controller design
    Q = np.diag([1, 1, 0.1, 0.1])  # State cost matrix
    R = np.array([[1e-3]])  # Control cost matrix
    
    # Use the correct function from scipy.linalg
    K, _, _ = linalg.solve_continuous_are(A, B, Q, R)
    K = linalg.inv(R) @ B.T @ K
    
    def control(obs, t):
        # Extract observations
        x, th_1, x_dot, th_dot_1 = obs
        
        # Error in position and angle
        x_error = x - target_x
        th_1_error = th_1
        
        # Form the state vector
        x_state = np.array([x_error, th_1_error, x_dot, th_dot_1]).reshape(-1, 1)
        
        # Compute control input using LQR
        u = -K @ x_state
        
        # Clip the force to the maximum allowed value
     ```

Feedback shown to the model:

```text
Test run in the simulator on the NOMINAL plant (masses and lengths exactly as stated; the evaluation plants differ by up to +-20%), with the task's sensor noise. 1 episode of 10 s.

Episode 1: make_controller(p) raised ValueError: too many values to unpack (expected 3)
```

**Turn 3** (pass, reward 0.95):

```python
import numpy as np
from scipy import linalg

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    
    # State space representation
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
        [1/(link_mass*link_length**2)]
    ])
    
    # Desired closed-loop poles
    desired_poles = np.array([-1, -1, -2, -2])
    
    # LQR controller design
    Q = np.diag([1, 1, 0.1, 0.1])  # State cost matrix
    R = np.array([[1e-3]])  # Control cost matrix
    
    # Use the correct function from scipy.linalg
    P = linalg.solve_continuous_are(A, B, Q, R)
    K = linalg.inv(R) @ B.T @ P
    
    def control(obs, t):
        # Extract observations
        x, th_1, x_dot, th_dot_1 = obs
        
        # Error in position and angle
        x_error = x - target_x
        th_1_error = th_1
        
        # Form the state vector
        x_state = np.array([x_error, th_1_error, x_dot, th_dot_1]).reshape(-1, 1)
        
        # Compute control input using LQR
        u = -K @ x_state
        
        # Clip the force to the maximum allowed value
        u = np.clip(u[0], -max_force, max_force)
        
        return u
    
    r```


## Failure analysis (`roihu-fb3-Qwen2.5-Coder-14B-Instruct`)

Submission status:

| status | share |
|---|---|
| fail | 49.6% |
| init_error | 34.3% |
| runtime_error | 13.0% |
| violation | 1.5% |
| partial | 0.8% |
| pass | 0.3% |
| load_error | 0.3% |
| invalid_action | 0.2% |
| no_code | 0.1% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| angle_limit | 47.9% |
| init_error | 34.9% |
| runtime_error | 13.1% |
| cart_limit | 2.2% |
| horizon | 1.7% |
| invalid_action | 0.2% |

Most common controller errors (numbers replaced by N):

| error | count |
|---|---|
| `init_error: ValueError: Matrix a and q should have the same shape.` | 90 |
| `init_error: IndexError: index N is out of bounds for axis N with size N` | 65 |
| `runtime_error: IndexError: invalid index to scalar variable.` | 33 |
| `init_error: numpy.linalg.LinAlgError: Failed to find a finite solution.` | 24 |
| `runtime_error: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature (n?,k),(k,m?)->(n?,m?)` | 19 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'place_poles'` | 18 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'lqr'. Did you mean: 'qr'?` | 17 |
| `init_error: AttributeError: module 'scipy.linalg' has no attribute 'place'` | 12 |
| `init_error: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature (n?,k),(k,m?)->(n?,m?)` | 12 |
| `init_error: ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after N dimensions.` | 10 |
| `runtime_error: ValueError: shapes (N,N) and (N,N) not aligned: N (dim N) != N (dim N)` | 9 |
| `init_error: ValueError: too many values to unpack (expected N)` | 8 |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (16)

| rule | count |
|---|---|
| `import:scipy.optimize` | 7 |
| `import:control` | 3 |
| `import:control.matlab` | 1 |
| `private_attr:__dict__` | 1 |
| `syntax_error:line 27` | 1 |
| `name:locals` | 1 |
| `syntax_error:line 26` | 1 |
| `import:cvxpy` | 1 |

**balance/t1** #6: import:control.matlab

```python
import numpy as np
from control.matlab import lqr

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
    
    # Define the state space model
    def A():
        A = np.zeros((2*n_links + 1, 2*n_links + 1))
        A[0, 1] = 1
        A[2*n_links, 2*n_links] = 1
        for i in range(n_links):
            A[i+1, 2*i+2] = 1
            A[2*i+2, 0] = -(link_masses[i] + cart_mass) * gravity / (link_lengths[i] * (cart_mass + link_masses[i]))
            A[2*i+2, 2*i+1] = 1 / link_lengths[i]
            if i < n_links - 1:
                A[2*i+3, 2*i+2] = 1 / (link_lengths[i] * (cart_mass + link_masses[i]))
        return A
    
    def B():
        B = np.zeros((2*n_links + 1, 1))
        B[0, 0] = 1 / cart_mass
      
```

**balance/g11** #0: import:scipy.optimize

```python
import numpy as np
from scipy.optimize import linprog

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    prediction_horizon = 10  # Prediction horizon length

    # Define the state-space representation of the system
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -gravity/link_length, 0, 0],
        [0, 0, 0, 0]
    ])
    B = np.array([[0], [0], [1/cart_mass], [1/(link_mass*link_length)]])
    C = np.eye(4)  # Full state observation

    # Define the cost matrices for the MPC
    Q = np.diag([10, 10, 1, 1])  # Higher weight on position and angle
    R = np.array([[1]])  # Weight on control effort

    # Initialize previous observation
    prev_obs = None

    def control(obs, t):
        nonlocal prev_obs

        # Unpack observations
    
```

**robust_balance/g4** #2: import:control

```python
import numpy as np
import control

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
    
    # Define system matrices for linearized inverted pendulum
    I1 = (1/3) * link_masses[0] * link_lengths[0]**2
    A = np.array([
        [0, 1, 0, 0],
        [0, -(3*link_masses[0]*link_lengths[0]**2 + cart_mass*link_lengths[0]**2) / (cart_mass*link_lengths[0]**2 + I1), gravity*link_lengths[0], 0],
        [0, 0, 0, 1],
        [0, gravity*link_lengths[0] / (cart_mass*link_lengths[0]**2 + I1), 0, 0]
    ])
    
    B = np.array([[0], [1/(cart_mass*link_lengths[0] + I1)], [0], [link_lengths[0]/(cart_mass*link_lengths[0]**2 + I1)]])
    
    # Design LQR controller using the control package
   
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**track/g19** #3 reward 0.964

```python
import numpy as np
from scipy.linalg import solve_continuous_are

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']

    # State space representation
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -gravity / link_length, 0, 0],
        [0, 0, 0, 0]
    ])
    B = np.array([[0], [0], [1 / (cart_mass + link_mass)], [1 / (link_mass * link_length)]])
    C = np.eye(4)  # Full state observation
    D = np.zeros((4, 1))

    # Desired closed-loop poles (chosen for stability and response time)
    desired_poles = np.array([-1.0, -1.0, -2.0, -2.0])

    # Solve for the optimal gain matrix K using LQR
    Q = np.diag([1.0, 10.0, 1.0, 10.0])  # State cost matrix
    R = np.array([[0.1]])  # Control cost matrix
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P

    def control(obs, t):
        try:
            # Extract observations
            x, th_1, x_dot, th_dot_1 = obs

            # Calculate the state error
            state_e
```

**balance/g15** #7 reward 0.955

```python
import numpy as np
from scipy import linalg

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']
    
    # State space representation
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
        [1/(link_mass*link_length**2)]
    ])
    
    # Desired closed-loop poles
    desired_poles = np.array([-1, -1, -2, -2])
    
    # LQR controller design
    Q = np.diag([1, 1, 0.1, 0.1])  # State cost matrix
    R = np.array([[1e-3]])  # Control cost matrix
    
    # Use the correct function from scipy.linalg
    P = linalg.solve_continuous_are(A, B, Q, R)
    K = linalg.inv(R) @ B.T @ P
    
    def control(obs, t):
        # Extract observations
        x, th_1, x_dot, th_dot_1 = obs
        
        # Error in position and angle
        x_error = x - target_x
        th_1_error = th_1
        
        # Form the state vector
      
```

**balance/g9** #5 reward 0.893

```python
import numpy as np
from scipy import linalg, signal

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

    # Compute total mass and moment of inertia of the links
    total_link_mass = sum(link_masses)
    moment_of_inertia = sum(m * l**2 for m, l in zip(link_masses, link_lengths))

    # Linearized system matrices around the upright position
    A = np.array([
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [0, -(total_link_mass + cart_mass) * gravity / (cart_mass * moment_of_inertia), 0, 0],
        [0, gravity / moment_of_inertia, 0, 0]
    ])

    B = np.array([0, 0, 1 / (cart_mass * moment_of_inertia), 1 / moment_of_inertia]).reshape(-1, 1)

    # Desired eigenvalues for pole placement
    desired_eigenvalues = np.array([-2, -2, -10, -10])

    # Pole placement to design the controller
    try:
        K = linalg.place_poles(A, B, desired_eigenvalues).gain_matrix
 
```
