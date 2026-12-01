# Exudyn control benchmark report

Runs: `roihu-base-Qwen2.5-Coder-7B-Instruct`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-base-Qwen2.5-Coder-7B-Instruct | overall | 0.011 | 0.000 | 0.000 | 0.003 | 0.928 | 0.062 |
| roihu-base-Qwen2.5-Coder-7B-Instruct | test | 0.007 | 0.000 | 0.000 | 0.000 | 0.964 | 0.036 |
| roihu-base-Qwen2.5-Coder-7B-Instruct | test_ood | 0.002 | 0.000 | 0.000 | 0.000 | 0.812 | 0.062 |
| roihu-base-Qwen2.5-Coder-7B-Instruct | train | 0.012 | 0.000 | 0.000 | 0.003 | 0.931 | 0.065 |

## Mean reward per family

| family | roihu-base-Qwen2.5-Coder-7B-Instruct |
|---|---|
| balance | 0.009 |
| double_balance | 0.003 |
| robust_balance | 0.019 |
| swing_up | 0.000 |
| track | 0.007 |
| triple_balance | 0.000 |

## Failure analysis (`roihu-base-Qwen2.5-Coder-7B-Instruct`)

Submission status:

| status | share |
|---|---|
| runtime_error | 45.8% |
| fail | 40.1% |
| init_error | 6.3% |
| violation | 6.2% |
| load_error | 1.1% |
| invalid_action | 0.5% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| runtime_error | 49.3% |
| angle_limit | 41.6% |
| init_error | 6.8% |
| cart_limit | 1.2% |
| invalid_action | 0.6% |
| horizon | 0.5% |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (35)

| rule | count |
|---|---|
| `name:locals` | 14 |
| `name:getattr` | 4 |
| `syntax_error:line 31` | 4 |
| `syntax_error:line 36` | 3 |
| `private_attr:__dict__` | 3 |
| `syntax_error:line 16` | 2 |
| `name:setattr` | 2 |
| `syntax_error:line 40` | 1 |
| `syntax_error:line 20` | 1 |
| `syntax_error:line 35` | 1 |
| `syntax_error:line 42` | 1 |
| `syntax_error:line 33` | 1 |

**balance/t2** #0: syntax_error:line 40

```python
import numpy as np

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

    def control(obs, t):
        x, th_1, x_dot, th_dot_1 = obs
        
        # Desired positions and velocities
        x_des = target_x
        th_1_des = 0.0
        x_dot_des = 0.0
        th_dot_1_des = 0.0
        
        # Proportional and derivative gains
        Kp_cart = 50.0
        Ki_cart = 5.0
        Kd_cart = 10.0
        
        Kp_th_1 = 50.0
        Ki_th_1 = 10.0
        Kd_th_1 = 10.0
        
        # Errors
        e_x = x_des - x
        e_th_1 = th_1_des - th_1
        e_x_dot = x_dot_des - x_dot
        e_th_dot_1 = th_dot_1_des - th_dot_1
        
        # Integrators
        static integrator_cart = 0.0
   
```

**balance/t2** #3: syntax_error:line 20

```python
import numpy as np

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

    def control(obs, t):
        x, th_1, x_dot, th_dot_1 = obs
        target_th_1 = 0.0  # Upright position

        # Calculate potential energy difference for balancing
        pe_diff = -cart_mass * gravity * x + sum(link_masses[i] * gravity * link_lengths[i] * np.cos(th_1 + sum(link_lengths[:i+1]))
        
        # Calculate torque required to balance both the cart and the pendulum
        torque_cart = -pe_diff / cart_mass
        torque_pendulum = link_masses[0] * gravity * link_lengths[0] * (np.sin(th_1) - np.sin(target_th_1))
        
        # Total torque required
        total_torque = torque_cart + torque_pendulum
        
  
```

**balance/g0** #7: syntax_error:line 16

```python
import numpy as np
from scipy.signal import lti, place_poles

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

    def A_matrix(n Links):
        A = np.zeros((3 * n_links + 2, 3 * n_links + 2))
        A[0, 1] = 1
        A[3*n_links+0, 3*n_links+1] = 1
        for i in range(n_links):
            A[i*3+1, i*3] = -link_lengths[i] / 2 * np.sin(link_lengths[i])
            A[i*3+1, i*3+2] = link_lengths[i] / 2
            A[i*3+2, i*3+1] = -link_lengths[i] / 2 * np.cos(link_lengths[i])
            if i < n_links - 1:
                A[(i+1)*3+1, i*3+2] = link_lengths[i+1] / 2 * np.sin(link_lengths[i+1])
                A[(i+1)*3+1, (i+1)*3+2] = -link_lengths[i+1] / 2
                A[(i+1)*3+2, (i+1)*3+1] = l
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**robust_balance/g17** #0 reward 0.664

```python
import numpy as np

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

    def control(obs, t):
        x, th_1, x_dot, th_dot_1 = obs
        desired_th_1 = 0.0  # Upright angle
        
        # PD controller for theta_1
        Kp_th = 20.0
        Kd_th = 2.0
        th_error = desired_th_1 - th_1
        th_dot_error = -th_dot_1  # Derivative of theta_1
        torque_1 = Kp_th * th_error + Kd_th * th_dot_error
        
        # Convert torque to force using parallel axis theorem
        moment_of_inertia_1 = 0.5 * link_masses[0] * link_lengths[0]**2
        cart_force = torque_1 / (moment_of_inertia_1 / link_lengths[0]**2)
        
        # Clamp the force within the allowed range
        cart_force = np.clip(cart_force, -max_force, max_force)
        
        return cart_force
    
    return control

```

**robust_balance/g12** #0 reward 0.648

```python
import numpy as np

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

    def control(obs, t):
        x, th_1, x_dot, th_dot_1 = obs
        desired_th_1 = 0.0  # Upright angle

        # PD controller for theta_1
        Kp_th = 20.0
        Kd_th = 2.0
        th_error = desired_th_1 - th_1
        th_dot_error = -th_dot_1  # Derivative of theta_1
        torque_1 = Kp_th * th_error + Kd_th * th_dot_error

        # Convert torque to force using parallel axis theorem
        moment_of_inertia_1 = 0.5 * link_masses[0] * link_lengths[0]**2
        cart_force = torque_1 / (moment_of_inertia_1 / link_lengths[0]**2)

        # Clamp the force to the maximum allowed
        cart_force = np.clip(cart_force, -max_force, max_force)

        return cart_force

    return control

```

**balance/g8** #1 reward 0.122

```python
import numpy as np

def make_controller(p):
    dt = p['dt']
    cart_mass = p['cart_mass']
    link_masses = p['link_masses']
    link_lengths = p['link_lengths']
    gravity = p['gravity']
    max_force = p['max_force']
    target_x = p['target_x']

    def control(obs, t):
        x, th_1, x_dot, th_dot_1 = obs

        # Proportional-PD controller for the cart
        Kp_cart = 100.0
        Kd_cart = 10.0
        cart_error = target_x - x
        cart_force = Kp_cart * cart_error + Kd_cart * (target_x - x - x_dot)

        # Proportional-PD controller for the pendulum
        Kp_pendulum = 100.0
        Kd_pendulum = 10.0
        pendulum_error = 0.0 - th_1  # Upright angle is 0
        torque = Kp_pendulum * pendulum_error + Kd_pendulum * (-th_dot_1)

        # Total force
        total_force = cart_force + torque / (link_masses[0] * (link_lengths[0] ** 2))

        # Clamp force to maximum allowed
        return np.clip(total_force, -max_force, max_force)

    return control

```
