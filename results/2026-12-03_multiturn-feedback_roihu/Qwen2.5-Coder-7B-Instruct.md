# Exudyn control benchmark report

Runs: `roihu-fb3-Qwen2.5-Coder-7B-Instruct`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-fb3-Qwen2.5-Coder-7B-Instruct | overall | 0.011 | 0.000 | 0.000 | 0.004 | 0.957 | 0.029 |
| roihu-fb3-Qwen2.5-Coder-7B-Instruct | test | 0.009 | 0.000 | 0.000 | 0.000 | 0.929 | 0.071 |
| roihu-fb3-Qwen2.5-Coder-7B-Instruct | test_ood | 0.004 | 0.000 | 0.000 | 0.000 | 0.875 | 0.031 |
| roihu-fb3-Qwen2.5-Coder-7B-Instruct | train | 0.011 | 0.000 | 0.000 | 0.003 | 0.965 | 0.019 |
| roihu-fb3-Qwen2.5-Coder-7B-Instruct | train_heldout | 0.013 | 0.000 | 0.000 | 0.005 | 0.958 | 0.033 |

## Mean reward per family

| family | roihu-fb3-Qwen2.5-Coder-7B-Instruct |
|---|---|
| balance | 0.010 |
| double_balance | 0.006 |
| robust_balance | 0.016 |
| swing_up | 0.001 |
| track | 0.008 |
| triple_balance | 0.002 |

## Multi-turn with simulation feedback (`roihu-fb3-Qwen2.5-Coder-7B-Instruct`, 3 turns)

Every turn's controller is graded on the hidden randomised episodes (same seeds for all turns of a conversation). `has_code` = the turn answered with a code block, `changed` = its code differs from the previous turn's.

| turn | mean_reward | pass@1 | episode_survival | has_code | changed |
|---|---|---|---|---|---|
| 1 | 0.009 | 0.000 | 0.002 | 1.000 | 0.000 |
| 2 | 0.009 | 0.000 | 0.002 | 1.000 | 0.861 |
| 3 | 0.011 | 0.000 | 0.003 | 1.000 | 0.748 |

Same number of attempts without feedback: pass@3 of independent turn-1 samples = **0.000** vs pass@1 after 3 turns = **0.000** (Olausson et al., ICLR 2024).

Outcome of turn 1 -> turn 3:

| turn 1 | turn 3 | answers |
|---|---|---|
| runtime_error | runtime_error | 338 |
| fail | fail | 231 |
| runtime_error | fail | 178 |
| fail | runtime_error | 102 |
| init_error | init_error | 67 |
| init_error | runtime_error | 36 |
| violation | violation | 11 |
| runtime_error | load_error | 10 |
| runtime_error | invalid_action | 10 |
| fail | violation | 10 |
| runtime_error | violation | 9 |
| violation | fail | 9 |

Example conversation (`track/g12`, reward 0.00 -> 0.78 -> 0.75):

**Turn 1** (runtime_error, reward 0.00):

```python
import numpy as np
from scipy.signal import butter, filtfilt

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
        Kp_cart = 300
        Ki_cart = 10
        Kd_cart = 20
        Kp_th = 200
        Ki_th = 5
        Kd_th = 10

        e_cart = target_x - x
        e_cart_dot = 0
        integral_cart = 0
        prev_error_cart = 0

        e_th = 0 - th_1
        e_th_dot = 0 - th_dot_1
        integral_th = 0
        prev_error_th = 0

        for i in range(n_links):
            if i == 0:
                M = cart_mass + sum(link_masses)
                C = -cart_mass * g * np.sin(th_1)
                G = cart_mass * g * np.cos(th_1)
            else:
                M += link_masses[i]
                C -= link_masses[i] * g * np.sin(th_1)
                G += link_masses[i] * g * np.cos(th_1)

            e = 0 - th_1
            e_dot = 0 - th_dot_1
            integral = 0
            prev_error = 0

            u = Kp_th * e + Kd_th * e_dot + Ki_th * integral

            prev_error = e
            integral += e * dt

        u_clipped = np.clip(u, -max_force, max_force)

        return u_clipped

    return control
```

Feedback shown to the model:

```text
Test run in the simulator on the NOMINAL plant (masses and lengths exactly as stated; the evaluation plants differ by up to +-20%), with the task's sensor noise. 1 episode of 10 s.

Episode 1 (target x = +0.39 m): control(obs, t) raised at t = 0.00 s: NameError: name 'g' is not defined
```

**Turn 2** (partial, reward 0.78):

```python
import numpy as np
from scipy.signal import butter, filtfilt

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
        Kp_cart = 300
        Ki_cart = 10
        Kd_cart = 20
        Kp_th = 200
        Ki_th = 5
        Kd_th = 10

        e_cart = target_x - x
        e_cart_dot = 0
        integral_cart = 0
        prev_error_cart = 0

        e_th = 0 - th_1
        e_th_dot = 0 - th_dot_1
        integral_th = 0
        prev_error_th = 0

        for i in range(n_links):
            if i == 0:
                M = cart_mass + sum(link_masses)
                C = -cart_mass * gravity * np.sin(th_1)
                G = cart_mass * gravity * np.cos(th_1)
            else:
                M += link_masses[i]
                C -= link_masses[i] * gravity * np.sin(th_1)
                G += link_masses[i] * gravity * np.cos(th_1)

            e = 0 - th_1
            e_dot = 0 - th_dot_1
            integral = 0
            prev_error = 0

            u = Kp_th * e + Kd_th * e_dot + Ki_th * integral

            prev_error = e
            integral += e * dt

        u_clipped = np.clip(u, -max_force, max_force)

        return u_clipped

```

Feedback shown to the model:

```text
Test run in the simulator on the NOMINAL plant (masses and lengths exactly as stated; the evaluation plants differ by up to +-20%), with the task's sensor noise. 1 episode of 10 s.

Episode 1 (target x = +0.39 m): survived the full 10 s. Episode score 0.78. Over the second half: RMS cart position error 1.610 m (tolerance 0.1 m) -> cart score 0.00; RMS link angle 0.06 deg (tolerance 2 deg) -> angle score 0.97; RMS change of u between steps 0.74 N (tolerance 6.475 N) -> smoothness score 0.89.
Force u: RMS 1.05 N, at the +-25.9 N limit 0% of the time.
Trajectory (true state, u = commanded force; th_1 from the vertical; positive angle = leaning towards -x):
  t [s]   x [m]  th_1 [deg]  u [N]
   0.02  +0.014       +2.44  -9.13
   1.02  -0.174       +0.12  -0.02
   2.02  -0.331       -0.00  -0.00
   3.02  -0.489       -0.18  +0.69
   4.02  -0.640       +0.09  -0.40
   5.02  -0.800       +0.10  -0.66
   6.00  -0.958       +0.04  -0.39
   7.00  -1.124       +0.02  -0.36
   8.00  -1.287       +0.12  -0.27
   9.00  -1.454       -0.11  -0.05
  10.00  -1.613       -0.03  +0.37
```

**Turn 3** (partial, reward 0.75):

```python
import numpy as np
from scipy.signal import butter, filtfilt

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
        Kp_cart = 1000
        Ki_cart = 50
        Kd_cart = 100
        Kp_th = 500
        Ki_th = 10
        Kd_th = 50

        e_cart = target_x - x
        e_cart_dot = 0
        integral_cart = 0
        prev_error_cart = 0

        e_th = 0 - th_1
        e_th_dot = 0 - th_dot_1
        integral_th = 0
        prev_error_th = 0

        for i in range(n_links):
            if i == 0:
                M = cart_mass + sum(link_masses)
                C = -cart_mass * gravity * np.sin(th_1)
                G = cart_mass * gravity * np.cos(th_1)
            else:
                M += link_masses[i]
                C -= link_masses[i] * gravity * np.sin(th_1)
                G += link_masses[i] * gravity * np.cos(th_1)

            e = 0 - th_1
            e_dot = 0 - th_dot_1
            integral = 0
            prev_error = 0

            u = Kp_th * e + Kd_th * e_dot + Ki_th * integral

            prev_error = e
            integral += e * dt

        u_clipped = np.clip(u, -max_force, max_force)

        return u_clippe```


## Failure analysis (`roihu-fb3-Qwen2.5-Coder-7B-Instruct`)

Submission status:

| status | share |
|---|---|
| runtime_error | 46.2% |
| fail | 40.4% |
| init_error | 7.6% |
| violation | 2.9% |
| load_error | 1.4% |
| invalid_action | 1.4% |
| partial | 0.1% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| runtime_error | 48.3% |
| angle_limit | 40.9% |
| init_error | 8.0% |
| invalid_action | 1.5% |
| cart_limit | 0.7% |
| horizon | 0.7% |

Most common controller errors (numbers replaced by N):

| error | count |
|---|---|
| `runtime_error: NameError: name 'integral_cart' is not defined` | 54 |
| `runtime_error: IndexError: tuple index out of range` | 47 |
| `runtime_error: ValueError: The length of the input vector x must be greater than padlen, which is N.` | 38 |
| `runtime_error: IndexError: invalid index to scalar variable.` | 25 |
| `runtime_error: NameError: name 'integral_pos' is not defined` | 22 |
| `runtime_error: NameError: name 'integral_x' is not defined` | 18 |
| `runtime_error: ValueError: selected axis is out of range` | 16 |
| `invalid_action: control() must return one finite number` | 15 |
| `runtime_error: TypeError: 'numpy.floatN' object is not iterable` | 13 |
| `init_error: ValueError: could not broadcast input array from shape (N,N) into shape (N,N)` | 13 |
| `init_error: ValueError: Digital filter critical frequencies must be N < Wn < N` | 11 |
| `runtime_error: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature (n?,k),(k,m?)->(n?,m?)` | 9 |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (30)

| rule | count |
|---|---|
| `name:locals` | 9 |
| `name:globals` | 6 |
| `name:getattr` | 4 |
| `name:setattr` | 3 |
| `import:logging` | 2 |
| `import:scipy.optimize` | 1 |
| `syntax_error:line 28` | 1 |
| `syntax_error:line 36` | 1 |
| `syntax_error:line 52` | 1 |
| `syntax_error:line 26` | 1 |
| `syntax_error:line 25` | 1 |
| `private_attr:__dict__` | 1 |
| `syntax_error:line 48` | 1 |
| `syntax_error:line 41` | 1 |

**balance/t1** #7: name:globals

```python
import numpy as np

def make_controller(p):
    def control(obs, t):
        global pos_integral, pos_prev_e_pos, pos_prev_e_th
        x, th_1, x_dot, th_dot_1 = obs
        Kp_pos = 10
        Ki_pos = 0.1
        Kd_pos = 5
        
        Kp_th = 15
        Ki_th = 0.1
        Kd_th = 5
        
        e_pos = p['target_x'] - x
        e_th = -th_1  # Negative because we want to drive theta towards zero
        
        if 'pos_integral' not in globals():
            pos_integral = 0
        if 'pos_prev_e_pos' not in globals():
            pos_prev_e_pos = 0
        if 'pos_prev_e_th' not in globals():
            pos_prev_e_th = 0
        
        pos_integral += e_pos * p['dt']
        pos_derivative = (e_pos - pos_prev_e_pos) / p['dt']
        
        th_integral += e_th * p['dt']
        th_derivative = (e_th - pos_prev_e_th) / p['dt']
        
        u_pos = Kp_pos * e_pos + Ki_pos * pos_integral + Kd_pos * pos_derivative
        u_th = Kp_th * e_th + Ki_th * th_integral 
```

**balance/t2** #3: import:scipy.optimize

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

    # System dynamics
    def f(x, u):
        x_pos, x_theta, x_vel, x_theta_vel = x
        u = np.clip(u, -max_force, max_force)

        x_dot = x_vel
        theta_dot = x_theta_vel

        x_ddot = (u - gravity * np.sin(x_theta)) / cart_mass
        theta_ddot = ((cart_mass + sum(link_masses)) * x_ddot * np.cos(x_theta) -
                       sum(link_masses * (x_theta_vel ** 2 * np.sin(x_theta) +
                                          2 * x_ddot * x_theta_vel * np.cos(x_theta)))) / (sum(link_masses) * link_lengths[0]**2)

        return np.array([x_dot, theta_dot, x_ddot, theta_ddot])

    # Prediction horizon
    horizon = int(
```

**balance/t2** #5: import:logging

```python
import numpy as np
from scipy.signal import butter, filtfilt
import logging

# Configure logging
logging.basicConfig(level=logging.DEBUG)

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

    Kp_cart = 100.0
    Ki_cart = 10.0
    Kd_cart = 1.0
    
    Kp_pend = [100.0] * n_links
    Ki_pend = [10.0] * n_links
    Kd_pend = [1.0] * n_links

    integral_cart = 0.0
    prev_error_cart = 0.0
    integral_pend = [0.0] * n_links
    prev_error_pend = [0.0] * n_links

    lowpass_cutoff = 5.0  # Hz
    nyquist = 0.5 / dt
    normal_cutoff = lowpass_cutoff / nyquist
    b, a = butter(4, normal_cutoff, btype='low', analog=False)

    def lowpass_filter(val, prev_val):
        return filtfilt(b, a, val)[0]

    def 
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**robust_balance/g213** #7 reward 0.746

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
    latency_steps = p['latency_steps']
    
    def control(obs, t):
        x, th_1, x_dot, th_dot_1 = obs
        desired_th_1 = 0
        
        # Proportional and derivative terms for PD control
        Kp = 50
        Kd = 10
        force = Kp * (desired_th_1 - th_1) + Kd * (-th_dot_1)
        
        # Add integral term to handle steady-state error
        Ki = 1
        integral_error = 0
        integral_error += (desired_th_1 - th_1) * dt
        force += Ki * integral_error
        
        # Clamp the force within the allowed range
        force = np.clip(force, -max_force, max_force)
        
        return force
    
    return control

```

**track/g12** #3 reward 0.746

```python
import numpy as np
from scipy.signal import butter, filtfilt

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
        Kp_cart = 1000
        Ki_cart = 50
        Kd_cart = 100
        Kp_th = 500
        Ki_th = 10
        Kd_th = 50

        e_cart = target_x - x
        e_cart_dot = 0
        integral_cart = 0
        prev_error_cart = 0

        e_th = 0 - th_1
        e_th_dot = 0 - th_dot_1
        integral_th = 0
        prev_error_th = 0

        for i in range(n_links):
            if i == 0:
                M = cart_mass + sum(link_masses)
                C = -cart_mass * gravity * np.sin(th_1)
                G = cart_mass * gravity * np.cos(th_1)
            else:
                M += link_masses[i]
                C -= link_masses[i] * gravity * np.sin(th_1)
                G += link_masses[i] * gravity * np.cos(th_1)

          
```

**robust_balance/g204** #0 reward 0.627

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

    Kp_cart = 10.0
    Ki_cart = 2.0
    Kd_cart = 5.0
    
    Kp_th = 20.0
    Ki_th = 3.0
    Kd_th = 3.0

    integral_cart = 0.0
    prev_error_cart = 0.0
    derivative_cart = 0.0

    integral_th = [0.0] * n_links
    prev_error_th = [0.0] * n_links
    derivative_th = [0.0] * n_links

    def control(obs, t):
        nonlocal integral_cart, prev_error_cart, derivative_cart
        nonlocal integral_th, prev_error_th, derivative_th
        
        x, th_1, x_dot, th_dot_1 = obs
        
        error_cart = target_x - x
        derivative_cart = (error_cart - prev_error_cart) / dt
        integral_cart += error_cart * dt
        prev_error_cart = error_cart
        
        error_th = [-th_1] + [0.0] * (n_links - 1)  # Keep all links upright
        derivative_th = [(error_th[i] - prev_error_th[i]) / dt for i in range(n_links)]
 
```
