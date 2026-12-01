"""N-link inverted pendulum on a cart, simulated in Exudyn.

Ported from the nlink_rl research codebase (envs/nlink_exudyn.py) without the gym/SB3 layer:
  - Exudyn kinematic tree: prismatic Px cart joint, then N revolute Rz joints in series
  - links are uniform rods (COM at mid-length, I = m L^2 / 12 about the COM)
  - relative joint angles, 0 = upright; gravity along -Y
  - control: horizontal LoadCoordinate force on the cart coordinate
  - disturbance: horizontal Force at the tip of the last link
  - Generalized-alpha (implicit) integration, `substeps` solver steps per control period

State convention (same as the research code): [x, th_1..th_N, x_dot, th_dot_1..th_dot_N].

This module is TRUSTED grader code. Submissions never import it; they only see observations.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import exudyn as exu
import numpy as np
from exudyn.robotics import Robot, RobotBase, RobotLink
from exudyn.utilities import HT0, Force, HTtranslateY, LoadCoordinate, MarkerKinematicTreeRigid, \
    MarkerNodeCoordinate, RigidBodyInertia


@dataclass
class Physics:
    cart_mass: float = 1.0
    link_masses: list = field(default_factory=lambda: [0.1])
    link_lengths: list = field(default_factory=lambda: [1.0])
    gravity: float = 9.81
    cart_friction: float = 0.0   # viscous, N/(m/s)
    joint_friction: float = 0.0  # viscous, Nm/(rad/s), every revolute joint

    @property
    def n_links(self) -> int:
        return len(self.link_masses)

    def scaled(self, rng: np.random.Generator, rel: float) -> "Physics":
        """Domain randomisation: every mass and length scaled by an independent U(1-rel, 1+rel)."""
        u = lambda: float(rng.uniform(1.0 - rel, 1.0 + rel))  # noqa: E731
        return Physics(
            cart_mass=self.cart_mass * u(),
            link_masses=[m * u() for m in self.link_masses],
            link_lengths=[L * u() for L in self.link_lengths],
            gravity=self.gravity,
            cart_friction=self.cart_friction * u() if self.cart_friction else 0.0,
            joint_friction=self.joint_friction * u() if self.joint_friction else 0.0,
        )


class PendulumSim:
    def __init__(self, phys: Physics, dt: float, substeps: int = 4):
        self.phys = phys
        self.dt = float(dt)
        self.n = phys.n_links
        self.nq = self.n + 1
        self.SC = exu.SystemContainer()
        self.mbs = self.SC.AddSystem()
        self._build()
        s = exu.SimulationSettings()
        s.timeIntegration.numberOfSteps = int(substeps)
        s.timeIntegration.startTime = 0.0
        s.timeIntegration.endTime = 0.0
        s.timeIntegration.verboseMode = 0
        s.timeIntegration.newton.useModifiedNewton = True
        s.timeIntegration.generalizedAlpha.checkInitialConstraints = False
        if hasattr(s, "solution") and hasattr(s.solution, "file"):  # Exudyn >= 1.13 names
            s.solution.file.write = False
            s.show.statistics = False
            s.show.computationTime = False
        else:  # older Exudyn (e.g. 1.11 as pinned in the research code)
            s.solutionSettings.writeSolutionToFile = False
            s.displayStatistics = False
            s.displayComputationTime = False
        self.settings = s
        self.solver = exu.MainSolverImplicitSecondOrder()
        self.t = 0.0

    def _build(self) -> None:
        p, mbs = self.phys, self.mbs
        robot = Robot(gravity=[0.0, -p.gravity, 0.0], base=RobotBase(), referenceConfiguration=[0.0] * self.nq)
        cart = RigidBodyInertia(p.cart_mass, np.diag([0.1 * p.cart_mass] * 3), [0.0, 0.0, 0.0], inertiaTensorAtCOM=True)
        robot.AddLink(RobotLink(cart.Mass(), cart.COM(), cart.InertiaCOM(), jointType="Px", preHT=HT0()))
        for i, (m, L) in enumerate(zip(p.link_masses, p.link_lengths)):
            I = m * L**2 / 12.0
            body = RigidBodyInertia(m, np.diag([I, max(1e-10, 0.1 * I), I]), [0.0, 0.5 * L, 0.0], inertiaTensorAtCOM=True)
            pre = HT0() if i == 0 else HTtranslateY(p.link_lengths[i - 1])
            robot.AddLink(RobotLink(body.Mass(), body.COM(), body.InertiaCOM(), jointType="Rz", preHT=pre))
        tree = robot.CreateKinematicTree(mbs)
        self.tree_obj = tree["objectKinematicTree"]
        self.tree_node = tree["nodeGeneric"]
        # viscous friction through the tree's built-in joint D-control with zero velocity offset
        damping = np.array([p.cart_friction] + [p.joint_friction] * self.n, dtype=float)
        zeros = np.zeros(self.nq)
        mbs.SetObjectParameter(self.tree_obj, "jointPControlVector", zeros)
        mbs.SetObjectParameter(self.tree_obj, "jointDControlVector", damping)
        mbs.SetObjectParameter(self.tree_obj, "jointPositionOffsetVector", zeros)
        mbs.SetObjectParameter(self.tree_obj, "jointVelocityOffsetVector", zeros)
        mc = mbs.AddMarker(MarkerNodeCoordinate(nodeNumber=self.tree_node, coordinate=0))
        self.load_u = mbs.AddLoad(LoadCoordinate(markerNumber=mc, load=0.0))
        tip = mbs.AddMarker(MarkerKinematicTreeRigid(objectNumber=self.tree_obj, linkNumber=self.n,
                                                     localPosition=[0.0, p.link_lengths[-1], 0.0]))
        self.load_d = mbs.AddLoad(Force(markerNumber=tip, loadVector=[0.0, 0.0, 0.0]))
        mbs.Assemble()

    def reset(self, state) -> np.ndarray:
        state = np.asarray(state, dtype=float)
        q, qt = state[: self.nq], state[self.nq:]
        sd = self.mbs.systemData
        for cfg in (exu.ConfigurationType.Initial, exu.ConfigurationType.Current):
            sd.SetODE2Coordinates(q, cfg)
            sd.SetODE2Coordinates_t(qt, cfg)
        self.mbs.SetLoadParameter(self.load_u, "load", 0.0)
        self.mbs.SetLoadParameter(self.load_d, "loadVector", [0.0, 0.0, 0.0])
        self.settings.timeIntegration.startTime = 0.0
        self.settings.timeIntegration.endTime = 0.0
        self.solver.InitializeSolver(self.mbs, self.settings)
        self.t = 0.0
        return self.state()

    def step(self, force: float, disturbance: float = 0.0) -> np.ndarray:
        """Hold `force` (zero-order hold) for one control period dt."""
        mbs, s = self.mbs, self.settings
        mbs.SetLoadParameter(self.load_u, "load", float(force))
        mbs.SetLoadParameter(self.load_d, "loadVector", [float(disturbance), 0.0, 0.0])
        t0 = s.timeIntegration.endTime
        s.timeIntegration.startTime = t0
        s.timeIntegration.endTime = t0 + self.dt
        self.solver.InitializeSolverInitialConditions(mbs, s)
        self.solver.SolveSteps(mbs, s)
        sd = mbs.systemData
        sd.SetSystemState(systemStateList=sd.GetSystemState(), configuration=exu.ConfigurationType.Initial)
        sd.SetODE2Coordinates_tt(coordinates=sd.GetODE2Coordinates_tt(), configuration=exu.ConfigurationType.Initial)
        self.t = t0 + self.dt
        return self.state()

    def state(self) -> np.ndarray:
        q = self.mbs.GetNodeOutput(self.tree_node, variableType=exu.OutputVariableType.Coordinates)
        qt = self.mbs.GetNodeOutput(self.tree_node, variableType=exu.OutputVariableType.Coordinates_t)
        return np.concatenate((np.asarray(q, float), np.asarray(qt, float)))
