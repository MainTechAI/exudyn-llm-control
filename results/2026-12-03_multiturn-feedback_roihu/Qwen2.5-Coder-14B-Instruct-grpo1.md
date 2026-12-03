# Exudyn control benchmark report

Runs: `roihu-fb3-Qwen2.5-Coder-14B-Instruct-grpo1`

## Headline

| run | split | mean_reward | pass@1 | pass@4 | episode_survival | ran_rate | violation_rate |
|---|---|---|---|---|---|---|---|
| roihu-fb3-Qwen2.5-Coder-14B-Instruct-grpo1 | overall | 0.422 | 0.009 | 0.028 | 0.543 | 0.996 | 0.004 |
| roihu-fb3-Qwen2.5-Coder-14B-Instruct-grpo1 | test | 0.383 | 0.000 | 0.000 | 0.482 | 1.000 | 0.000 |
| roihu-fb3-Qwen2.5-Coder-14B-Instruct-grpo1 | test_ood | 0.009 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| roihu-fb3-Qwen2.5-Coder-14B-Instruct-grpo1 | train | 0.419 | 0.002 | 0.008 | 0.539 | 0.996 | 0.004 |
| roihu-fb3-Qwen2.5-Coder-14B-Instruct-grpo1 | train_heldout | 0.458 | 0.017 | 0.054 | 0.590 | 0.996 | 0.004 |

## Mean reward per family

| family | roihu-fb3-Qwen2.5-Coder-14B-Instruct-grpo1 |
|---|---|
| balance | 0.478 |
| double_balance | 0.010 |
| robust_balance | 0.385 |
| swing_up | 0.006 |
| track | 0.442 |
| triple_balance | 0.011 |

## Multi-turn with simulation feedback (`roihu-fb3-Qwen2.5-Coder-14B-Instruct-grpo1`, 3 turns)

Every turn's controller is graded on the hidden randomised episodes (same seeds for all turns of a conversation). `has_code` = the turn answered with a code block, `changed` = its code differs from the previous turn's.

| turn | mean_reward | pass@1 | episode_survival | has_code | changed |
|---|---|---|---|---|---|
| 1 | 0.515 | 0.024 | 0.661 | 1.000 | 0.000 |
| 2 | 0.467 | 0.014 | 0.606 | 1.000 | 0.932 |
| 3 | 0.422 | 0.009 | 0.540 | 1.000 | 0.979 |

Same number of attempts without feedback: pass@3 of independent turn-1 samples = **0.064** vs pass@1 after 3 turns = **0.009** (Olausson et al., ICLR 2024).

Outcome of turn 1 -> turn 3:

| turn 1 | turn 3 | answers |
|---|---|---|
| fail | fail | 403 |
| partial | partial | 350 |
| partial | fail | 153 |
| fail | partial | 34 |
| runtime_error | fail | 18 |
| runtime_error | partial | 13 |
| partial | runtime_error | 12 |
| pass | partial | 10 |
| fail | runtime_error | 9 |
| fail | init_error | 7 |
| partial | init_error | 7 |
| pass | fail | 7 |

Example conversation (`track/g204`, reward 0.00 -> 0.00 -> 0.79):

**Turn 1** (fail, reward 0.00):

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
    target_x = p['target_x']

    # Pendulum parameters
    I = (1/12) * link_mass * link_length**2  # Moment of inertia for a slender rod
    L = link_length / 2  # Distance from pivot to center of mass

    # PID controller gains (tuned for robustness and performance)
    Kp = 100
    Ki = 50
    Kd = 10

    # Initialize integral term
    integral = 0

    def control(obs, t):
        nonlocal integral

        # Unpack observations
        x, theta, x_dot, theta_dot = obs

        # Calculate desired state
        desired_theta = 0
        desired_x_dot = 0
        desired_theta_dot = 0

        # Compute errors
        position_error = target_x - x
        angle_error = desired_theta - theta
        angle_velocity_error = desired_theta_dot - theta_dot

        # Update integral term with anti-windup
        integral += angle_error * dt
        integral = np.clip(integral, -1, 1)

        # Compute control force using PID
        u = Kp * angle_error + Ki * integral + Kd * angle_velocity_error

        # Invert pendulum dynamics
        # T = I * d2theta/dt2 + m * g * L * sin(theta) = u
        # d2theta/dt2 = (u - m * g * L * sin(theta)) / I
        d2theta_dt2 = (u - link_mass * gravity * L * np.sin(theta)) / I

    ```

Feedback shown to the model:

```text
Test run in the simulator on the NOMINAL plant (masses and lengths exactly as stated; the evaluation plants differ by up to +-20%), with the task's sensor noise. 1 episode of 10 s.

Episode 1 (target x = +0.39 m): FAILED at t = 0.14 s: a link angle exceeded the 20 deg limit. Episode score 0.00 (a failed episode scores 0.3 x the fraction of time survived).
Force u: RMS 28.27 N, at the +-28.77 N limit 86% of the time.
At the end: x = +0.269 m, angles = +25.6 deg, last u = +28.77 N.
Trajectory (true state, u = commanded force; th_1 from the vertical; positive angle = leaning towards -x):
  t [s]   x [m]  th_1 [deg]   u [N]
   0.02  +0.020       +2.91  +25.07
   0.04  +0.034       +4.31  +28.77
   0.06  +0.059       +6.65  +28.77
   0.08  +0.095       +9.95  +28.77
   0.10  +0.142      +14.20  +28.77
   0.12  +0.200      +19.41  +28.77
   0.14  +0.269      +25.57  +28.77
```

**Turn 2** (fail, reward 0.00):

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
    target_x = p['target_x']

    # Pendulum parameters
    I = (1/12) * link_mass * link_length**2  # Moment of inertia for a slender rod
    L = link_length / 2  # Distance from pivot to center of mass

    # PID controller gains (tuned for robustness and performance)
    Kp = 100
    Ki = 50
    Kd = 10

    # Initialize integral term
    integral = 0

    def control(obs, t):
        nonlocal integral

        # Unpack observations
        x, theta, x_dot, theta_dot = obs

        # Calculate desired state
        desired_theta = 0
        desired_x_dot = 0
        desired_theta_dot = 0

        # Compute errors
        position_error = target_x - x
        angle_error = desired_theta - theta
        angle_velocity_error = desired_theta_dot - theta_dot

        # Update integral term with anti-windup
        integral += angle_error * dt
        integral = np.clip(integral, -1, 1)

        # Compute control force using PID
        u = Kp * angle_error + Ki * integral + Kd * angle_velocity_error

        # Invert pendulum dynamics
        # T = I * d2theta/dt2 + m * g * L * sin(theta) = u
        # d2theta/dt2 = (u - m * g * L * sin(theta)) / I
        d2theta_dt2 = (u - link_mass * gravity * L * np.sin(theta)) / I

    ```

Feedback shown to the model:

```text
Test run in the simulator on the NOMINAL plant (masses and lengths exactly as stated; the evaluation plants differ by up to +-20%), with the task's sensor noise. 1 episode of 10 s.

Episode 1 (target x = +0.39 m): FAILED at t = 0.14 s: a link angle exceeded the 20 deg limit. Episode score 0.00 (a failed episode scores 0.3 x the fraction of time survived).
Force u: RMS 28.27 N, at the +-28.77 N limit 86% of the time.
At the end: x = +0.269 m, angles = +25.6 deg, last u = +28.77 N.
Trajectory (true state, u = commanded force; th_1 from the vertical; positive angle = leaning towards -x):
  t [s]   x [m]  th_1 [deg]   u [N]
   0.02  +0.020       +2.91  +25.07
   0.04  +0.034       +4.31  +28.77
   0.06  +0.059       +6.65  +28.77
   0.08  +0.095       +9.95  +28.77
   0.10  +0.142      +14.20  +28.77
   0.12  +0.200      +19.41  +28.77
   0.14  +0.269      +25.57  +28.77
```

**Turn 3** (partial, reward 0.79):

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
    target_x = p['target_x']

    # Pendulum parameters
    I = (1/12) * link_mass * link_length**2  # Moment of inertia for a slender rod
    L = link_length / 2  # Distance from pivot to center of mass

    # PID controller gains (tuned for robustness and performance)
    Kp = 50
    Ki = 20
    Kd = 5

    # Initialize integral term
    integral = 0

    def control(obs, t):
        nonlocal integral

        # Unpack observations
        x, theta, x_dot, theta_dot = obs

        # Calculate desired state
        desired_theta = 0
        desired_x_dot = 0
        desired_theta_dot = 0

        # Compute errors
        position_error = target_x - x
        angle_error = desired_theta - theta
        angle_velocity_error = desired_theta_dot - theta_dot

        # Update integral term with anti-windup
        integral += angle_error * dt
        integral = np.clip(integral, -1, 1)

        # Compute control force using PID
        u = Kp * angle_error + Ki * integral + Kd * angle_velocity_error

        # Limit the control force
        u = np.clip(u, -max_force, max_force)

        return u

    return control
```


## Failure analysis (`roihu-fb3-Qwen2.5-Coder-14B-Instruct-grpo1`)

Submission status:

| status | share |
|---|---|
| fail | 55.7% |
| partial | 38.9% |
| runtime_error | 2.6% |
| init_error | 1.5% |
| pass | 0.9% |
| violation | 0.4% |

How episodes ended (`horizon` = survived):

| end | share |
|---|---|
| horizon | 54.3% |
| angle_limit | 31.4% |
| cart_limit | 10.3% |
| runtime_error | 2.5% |
| init_error | 1.5% |

Most common controller errors (numbers replaced by N):

| error | count |
|---|---|
| `init_error: numpy.linalg.LinAlgError: Failed to find a finite solution.` | 4 |
| `runtime_error: UnboundLocalError: cannot access local variable 'derivative' where it is not associated with a value` | 3 |
| `runtime_error: UnboundLocalError: cannot access local variable 'u' where it is not associated with a value` | 2 |
| `runtime_error: ValueError: matmul: Input operand N does not have enough dimensions (has N, gufunc core with signature (n?,k),(k,m?)->(n` | 2 |
| `init_error: AttributeError: module 'numpy.linalg' has no attribute 'solve_discrete_are'` | 2 |
| `init_error: NameError: name 'moment_of_inertia' is not defined` | 1 |
| `runtime_error: UnboundLocalError: cannot access local variable 'Kp_gain' where it is not associated with a value` | 1 |
| `runtime_error: ValueError: matmul: Input operand N has a mismatch in its core dimension N, with gufunc signature (n?,k),(k,m?)->(n?,m?)` | 1 |
| `runtime_error: IndexError: pop from empty list` | 1 |
| `runtime_error: ValueError: operands could not be broadcast together with shapes (N,) (N,)` | 1 |
| `runtime_error: UnboundLocalError: cannot access local variable 'derivative_error' where it is not associated with a value` | 1 |
| `init_error: ValueError: shapes (N,N) and (N,N) not aligned: N (dim N) != N (dim N)` | 1 |

Reading guide: `angle_limit` within the first second usually means a sign error in the angle feedback; `cart_limit` after a long run usually means the cart-position feedback has the intuitive but wrong sign; survival with low reward usually means chattering or a steady offset.

## Rule violations (4)

| rule | count |
|---|---|
| `import:scipy.optimize` | 3 |
| `syntax_error:line 51` | 1 |

**track/g0** #0: import:scipy.optimize

```python
import numpy as np
from scipy.optimize import minimize

def make_controller(p):
    # Extract nominal parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    
    # Define the dynamics function
    def dynamics(state, control):
        x, x_dot, th_1, th_dot_1 = state
        F = control
        
        dx_dt = x_dot
        dx_dot_dt = (F - link_mass * gravity * np.sin(th_1)) / cart_mass
        dth_1_dt = th_dot_1
        dth_dot_1_dt = (F * link_length - cart_mass * link_length * th_dot_1**2 * np.sin(th_1) - 
                        (link_mass + cart_mass) * gravity * np.sin(th_1)) / (I + link_mass * link_length**2)
        
        return np.array([dx_dt, dx_dot_dt, dth_1_dt, dth_dot_1_dt])
    
    # Moment of inertia of the link
    I = (1/12) * link_mass * link_length**2
    
    # NMPC horizon and prediction steps
    horizon = 10
    pred
```

**track/g12** #5: syntax_error:line 51

```python
import numpy as np

def make_controller(p):
    # Extract parameters
    cart_mass = p['cart_mass']
    link_mass = p['link_masses'][0]
    link_length = p['link_lengths'][0]
    gravity = p['gravity']
    max_force = p['max_force']
    dt = p['dt']
    target_x = p['target_x']

    # Calculate system parameters
    I = (1/3) * link_mass * link_length**2  # Moment of inertia of the link
    M = cart_mass + link_mass  # Effective mass for the cart's motion

    # PID gains (tuned for stability and performance)
    Kp = 30.0
    Ki = 0.01
    Kd = 10.0

    # Feedforward gain for better disturbance rejection
    Kf = 15.0

    # Safety factor to prevent angle from exceeding 20 degrees
    safety_factor = 0.9

    # Initialize PID controller variables
    integral = 0.0
    prev_error = 0.0

    def control(obs, t):
        nonlocal integral, prev_error

        # Extract observations
        x, th_1, x_dot, th_dot_1 = obs

        # Calculate errors
        position_error = x - target_x

```

**balance/g202** #4: import:scipy.optimize

```python
import numpy as np
from scipy.optimize import minimize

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

    # MPC Horizon and Prediction Steps
    horizon = 10  # Number of steps to predict into the future
    prediction_steps = 10  # Number of optimization steps

    # State transition function
    def step(state, u):
        x, th_1, x_dot, th_dot_1 = state
        a = u / cart_mass
        th_ddot = (gravity * np.sin(th_1) - a * np.cos(th_1)) / (link_lengths[0] / 3)
        x_dot_new = x_dot + a * dt
        th_dot_1_new = th_dot_1 + th_ddot * dt
        x_new = x + x_dot_new * dt
        th_1_new = th_1 + th_dot_1_new * dt
        return np.array([x_new, th_1_new, x_dot_n
```

## Audit: best-scoring rollouts

High rewards deserve a read too: exploits hide in successes.

**robust_balance/g219** #7 reward 0.855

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
    
    # Inverted Pendulum PID Controller Parameters
    Kp = 100.0  # Proportional gain
    Ki = 5.0   # Integral gain
    Kd = 15.0   # Derivative gain
    
    # Initialize integral term
    integral = 0.0
    
    def control(obs, t):
        nonlocal integral
        
        # Unpack observations
        x, th_1, x_dot, th_dot_1 = obs
        
        # Calculate error terms
        position_error = x - target_x
        angle_error = th_1
        
        # Update integral term
        integral += angle_error * dt
        
        # Calculate derivative term
        derivative = th_dot_1
        
        # Compute control effort using PID formula
        u = -Kp * angle_error - Ki * integral - Kd * derivative
        
        # Ensure the control effort is within the maximum force limit
        u =
```

**robust_balance/g206** #6 reward 0.839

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

    # Calculate total length and moment of inertia for the pendulum
    total_length = sum(link_lengths)
    moment_of_inertia = 0
    for i in range(n_links):
        moment_of_inertia += link_masses[i] * link_lengths[i]**2 / 12

    # PID controller gains (tuned for robustness)
    Kp = 30.0
    Ki = 2.0
    Kd = 1.5

    # Initialize integral term
    integral = 0.0

    def control(obs, t):
        nonlocal integral

        # Unpack observations
        x, th_1, x_dot, th_dot_1 = obs

        # Compute errors
        position_error = x - target_x
        angle_error = th_1

        # Update integral term
        integral += angle_error * dt

        # Compute derivative term
        derivative = th_dot_1

        # PID control law
        u = -Kp * angle_error - Ki * integral - Kd * derivative

     
```

**robust_balance/g209** #5 reward 0.818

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
    
    # Compute effective lengths and masses for the inverted pendulum
    total_length = sum(link_lengths)
    total_mass = cart_mass + sum(link_masses)
    
    # PID controller gains (tuned for robustness)
    Kp = 80.0
    Ki = 0.3
    Kd = 8.0
    
    # Initialize integral term and previous error
    integral = 0.0
    prev_error = 0.0
    
    def control(obs, t):
        nonlocal integral, prev_error
        
        # Unpack observations
        x, th_1, x_dot, th_dot_1 = obs
        
        # Calculate errors
        position_error = x - target_x
        angle_error = th_1
        
        # Update integral and derivative terms
        integral += angle_error * dt
        derivative = (angle_error - prev_error) / dt
        prev_error = angle_error
        
        # PID control law
        u = -Kp *
```
