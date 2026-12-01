# Exudyn control benchmark report

Runs: `roihu-base-Qwen2.5-Coder-0.5B-Instruct`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-base-Qwen2.5-Coder-0.5B-Instruct | overall | 0.001 | 0.000 | 0.000 | 0.000 | 0.371 | 0.435 |
| roihu-base-Qwen2.5-Coder-0.5B-Instruct | test | 0.000 | 0.000 | 0.000 | 0.000 | 0.357 | 0.411 |
| roihu-base-Qwen2.5-Coder-0.5B-Instruct | test_ood | 0.001 | 0.000 | 0.000 | 0.000 | 0.531 | 0.281 |
| roihu-base-Qwen2.5-Coder-0.5B-Instruct | train | 0.001 | 0.000 | 0.000 | 0.000 | 0.362 | 0.448 |

## Mean reward per family

| family | roihu-base-Qwen2.5-Coder-0.5B-Instruct |
|---|---|
| balance | 0.001 |
| double_balance | 0.002 |
| robust_balance | 0.001 |
| swing_up | 0.000 |
| track | 0.000 |
| triple_balance | 0.000 |

## Failure analysis (`roihu-base-Qwen2.5-Coder-0.5B-Instruct`)

Submission status:

| status | share |
|---|---|
| violation | 43.5% |
| init_error | 16.4% |
| runtime_error | 13.2% |
| no_code | 11.4% |
| load_error | 7.9% |
| invalid_action | 3.9% |
| fail | 3.7% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| init_error | 44.1% |
| runtime_error | 35.5% |
| invalid_action | 10.4% |
| angle_limit | 9.5% |
| horizon | 0.5% |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (247)

| rule | count |
|---|---|
| `import:scipy.integrate` | 101 |
| `import:scipy.optimize` | 92 |
| `import:matplotlib.pyplot` | 64 |
| `missing:make_controller` | 60 |
| `import:scipy.stats` | 50 |
| `import:exedyn` | 26 |
| `import:exedyn.control` | 16 |
| `import:time` | 15 |
| `syntax_error:line 18` | 9 |
| `import_name:exedyn.*` | 8 |
| `import_name:exedyn.control.*` | 7 |
| `name:vars` | 5 |
| `syntax_error:line 13` | 3 |
| `import:random` | 3 |
| `import:exedyn.systems` | 2 |
| `syntax_error:line 28` | 2 |
| `import:exedyn.multibody` | 1 |
| `import:exudyn` | 1 |
| `import_name:exudyn.*` | 1 |
| `syntax_error:line 11` | 1 |
| `syntax_error:line 50` | 1 |
| `syntax_error:line 57` | 1 |
| `syntax_error:line 30` | 1 |
| `import:scipy.ndimage` | 1 |
| `syntax_error:line 71` | 1 |
| `syntax_error:line 16` | 1 |
| `syntax_error:line 120` | 1 |
| `syntax_error:line 32` | 1 |
| `syntax_error:line 154` | 1 |
| `syntax_error:line 43` | 1 |
| `syntax_error:line 56` | 1 |
| `import_name:exedyn.systems.*` | 1 |
| `syntax_error:line 37` | 1 |
| `syntax_error:line 46` | 1 |

**balance/t0** #0: import:exedyn.multibody

```python
from exedyn.multibody import DynamicsEngine
import numpy as np
import scipy.signal as sp
import math

def make_controller(p):
    # Initialize the dynamics engine
    engine = DynamicsEngine()

    # Define the cart dynamics
    cart = engine.add_cart()
    cart.set_mass(p['cart_mass'])
    cart.set_gravity(p['gravity'])
    
    # Define the links
    links = engine.add_links()
    links[0].set_mass(p['link_masses'][0])
    links[0].set_length(p['link_lengths'][0])
    links[1].set_mass(p['link_masses'][1])
    links[1].set_length(p['link_lengths'][1])

    # Define the link joints
    links[0].set_type('revolute')
    links[1].set_type('revolute')

    # Define the control system
    control = engine.add_control_system()
    control.add_input('obs', np.array([p['target_x'], 0, 0, 0]))
    control.add_output('force', np.zeros(4))

    # Define the cost function
    def cost_function(params):
        cart_position = np.linalg.norm(cart.get_position())
        cart_angle = np.abs(cart.g
```

**balance/t0** #1: import:exedyn, missing:make_controller

```python
from exedyn import controller
import numpy as np

# Define the cart parameters
cart_mass = 3  # kg
link_masses = [0.6, 0.6]  # kg
link_lengths = [0.8, 0.8]  # m
gravity = 9.81  # m/s^2
max_force = 40  # N
dt = 0.02  # s
cart_limit = 0.1  # m
target_x = 0.0  # m
latency_steps = 10  # number of latencies
tolerance = 0.1  # m

# Define the control parameters
def control(obs, t):
    x, th_1, x_dot, th_dot_1 = obs
    # Initial conditions and constraints
    if abs(x) > 1.8:
        return np.nan
    if abs(th_1) > 20:
        return np.nan
    if np.isfinite(state) and np.isnan(control(state, t)):
        return control(state, t)
    
    # Simulate the physics and control
    # ...

    # Calculate the cart position error
    cart_error = np.linalg.norm(x - target_x)
    
    # Calculate the link angle error
    link_error = np.abs(th_1 - target_theta)
    
    # Calculate the smoothness of the control signal
    smoothness = np.abs(np.sin(2 * np.pi * th_1 / 10))
    
    # Return the co
```

**balance/t0** #7: import:scipy.integrate, import:matplotlib.pyplot, import:time

```python
import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt
import time

# Define the control function
def make_controller(p):
    # p: dict of NOMINAL parameters: n_links, cart_mass, link_masses (list), link_lengths (list),
    #    gravity, max_force, dt, cart_limit, target_x, latency_steps
    cart_mass = p['cart_mass']
    link_masses = p['link_masses']
    link_lengths = p['link_lengths']
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    cart_limit = p['cart_limit']
    target_x = p['target_x']
    latency_steps = p['latency_steps']
    
    def cart_position(obs, t):
        # obs: [x, th_1, x_dot, th_dot_1]
        # t: time in seconds
        x, th_1, x_dot, th_dot_1 = obs
        # Calculate cart position error
        position_error = x - target_x
        return position_error
    
    def cart_velocity(obs, t):
        # obs: [x, th_1, x_dot, th_dot_1]
        # t: time in seconds
        x, th_1, x_dot, th_dot_1 = obs
 
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**robust_balance/g10** #1 reward 0.030

```python
import numpy as np
from scipy.signal import lfilter

def make_controller(p):
    # Define the controller function
    def control(obs, t):
        # Extract necessary data from the observation
        x, th_1, x_dot, th_dot_1 = obs
        
        # Calculate the velocity components
        v_x = x_dot
        v_th_1 = th_dot_1
        
        # Calculate the new position and angle
        x_new = x + v_x * t
        th_new = th_1 + v_th_1 * t
        
        # Check if the new position is within the target limits
        if np.abs(x_new - p['target_x']) > p['cart_limit']:
            return 0  # Return 0 for failure
        
        # Check if the new angle is within the range [-4.6, 20] degrees
        if np.abs(th_new - np.radians(4.6)) > np.pi / 2 or np.abs(th_new - np.radians(20)) > np.pi / 2:
            return 0  # Return 0 for failure
        
        # Check if the new velocity is within the tolerance
        if np.abs(v_x - 0.2) > p['latency_steps']:
            return 0  # Return 0 for failure
        
        # Apply the control action
        control_action = np.sign(v_x)
        
        # Return the control action
        return control_action
    
    return cont
```

**robust_balance/g3** #2 reward 0.026

```python
from numpy import sin, cos, pi, sqrt, exp, array
from scipy.signal import butter, lfilter, freqz
import math

def make_controller(p):
    # Initialize parameters for the controller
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

    # Set up the system dynamics
    def system_dynamics(t):
        # Simulate the system dynamics using Exudyn's multibody dynamics engine
        # This is a placeholder for actual system dynamics simulation
        # Replace with actual system dynamics code
        return array([0, 0, 0, 0])

    # Define the feedback controller
    def feedback_controller(obs, t):
        # Apply feedback control based on observed data
        # This is a placeholder for actual feedback control logic
        # Replace with actual feedback control logic
        return 0  # Example return value

    # Initialize the control loop
    def control(obs, t):
        # Call the feedback controller and apply the desired act
```

**balance/g9** #7 reward 0.024

```python
import numpy as np
from scipy.signal import lfilter
import math

def make_controller(p):
    # p: dict of NOMINAL parameters: n_links, cart_mass, link_masses (list), link_lengths (list),
    #    gravity, max_force, dt, cart_limit, target_x, latency_steps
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

    def cart_control(obs, t):
        x, th_1, x_dot, th_dot_1 = obs
        cart_pos = x
        cart_angle = th_1

        # Apply inverse kinematics
        # For simplicity, let's assume we have a simple system where we can directly control the position
        # Using linear algebra to solve for cart position and angle
        # This is a simplified approach and may not be accurate for complex systems
        # In a real-world scenario, you would need more sophisticated control logic
        # Here, we will use the inverse kinematics to get the position and angle

        # Simulate the inverse kinematics
        # For this 
```
