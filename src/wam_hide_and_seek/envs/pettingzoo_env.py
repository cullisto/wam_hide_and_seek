"""PettingZoo ``ParallelEnv`` interface to a single hide-and-seek game.

This is a thin wrapper around :class:`~.vec_env.VecHideAndSeek` with one environment,
for evaluation, tools and API compatibility; training uses the batched environment
directly. Unlike the batched environment it does not reset itself: when an episode
ends, ``step`` returns the last observation and ``agents`` becomes empty until the
next ``reset``.
"""

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .config import EnvConfig
from .maps import MapPool
from .render import StepResult, render_frame, render_timeline
from .vec_env import DEFAULT_POOL_SIZE, VecHideAndSeek

STATE_CHANNELS = ("wall", "seeker", "hider")
BOX_STATE_CHANNELS = ("box", "locked_box")  # further channels in games with boxes


class HideAndSeekParallelEnv(ParallelEnv):
    """One hide-and-seek game as a PettingZoo parallel environment.

    Args:
        cfg: environment settings (default :class:`EnvConfig`).
        map_pool: maps to draw from. By default ``n_maps`` maps are generated from
            ``pool_seed``, so ``reset(seed=...)`` alone makes episodes reproducible.
        n_maps: size of the default pool.
        pool_seed: seed of the default pool.
        render_mode: ``"rgb_array"`` to let :meth:`render` return frames, or None.
    """

    metadata = {
        "name": "hide_and_seek_v0",
        "render_modes": ["rgb_array"],
        "render_fps": 10,
        "is_parallelizable": True,
    }

    def __init__(
        self,
        cfg: EnvConfig | None = None,
        map_pool: MapPool | None = None,
        n_maps: int = DEFAULT_POOL_SIZE,
        pool_seed: int = 0,
        render_mode: str | None = None,
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"render_mode must be None or one of {self.metadata['render_modes']}, "
                f"got {render_mode!r}"
            )
        self.cfg = cfg if cfg is not None else EnvConfig()
        if map_pool is None:
            map_pool = MapPool.generate(self.cfg, n_maps, seed=pool_seed)
        self._env = VecHideAndSeek(self.cfg, num_envs=1, map_pool=map_pool)
        # State behind the last returned observation, for state() and render().
        self._info: dict | None = None
        self._visible: np.ndarray | None = None  # (A, S, S)
        self._history: list[StepResult] = []

        self.possible_agents = list(self._env.agents)
        self.agents: list[str] = []
        self.render_mode = render_mode

        # Spaces are built once: PettingZoo requires the same object on every call.
        self.observation_spaces = {
            a: spaces.Dict(
                {
                    "grid": spaces.Box(0, 1, self._env.grid_shape, np.uint8),
                    "vector": spaces.Box(0.0, 1.0, (self._env.vector_size,), np.float32),
                }
            )
            for a in self.possible_agents
        }
        self.action_spaces = {a: spaces.Discrete(self.cfg.n_actions) for a in self.possible_agents}
        n = self.cfg.grid_size
        channels = len(STATE_CHANNELS) + len(BOX_STATE_CHANNELS) * (self.cfg.n_boxes > 0)
        self.state_space = spaces.Box(0, 1, (channels, n, n), np.uint8)

    def observation_space(self, agent: str) -> spaces.Dict:
        return self.observation_spaces[agent]

    def action_space(self, agent: str) -> spaces.Discrete:
        return self.action_spaces[agent]

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        """Start a new episode. ``options`` is accepted for API compatibility and ignored."""
        obs, info = self._env.reset(seed=seed)
        self._info = info
        self._visible = obs["grid"][0, :, 0]
        self._history = []
        self.agents = list(self.possible_agents)
        return self._split_obs(obs), self._split_info(info)

    def step(self, actions: dict[str, int]) -> tuple[dict, dict, dict, dict, dict]:
        """Advance one step. ``actions`` must hold one action for every live agent."""
        if not self.agents:
            raise RuntimeError("the episode is over (or not started); call reset()")
        if set(actions) != set(self.agents):
            raise ValueError(f"expected actions for {self.agents}, got {sorted(actions)}")
        batch = np.array([[int(actions[a]) for a in self.possible_agents]])
        obs, rewards, terminated, truncated, info = self._env.step(batch)
        if truncated.any():
            # The batched environment has already reset; report the episode that ended.
            obs, info = info["final_obs"], info["final_info"]
            self.agents = []
        self._info = info
        self._visible = obs["grid"][0, :, 0]
        if info["t"][0] <= self.cfg.prep_steps:
            self._history.append(StepResult.PREP)
        else:
            found = rewards[0, 0] > 0  # agent 0 is always a seeker
            self._history.append(StepResult.FOUND if found else StepResult.HIDDEN)

        def per_agent(values: np.ndarray) -> dict:
            return {a: values[0, i].item() for i, a in enumerate(self.possible_agents)}

        return (
            self._split_obs(obs),
            per_agent(rewards),
            per_agent(terminated),
            per_agent(truncated),
            self._split_info(info),
        )

    def state(self) -> np.ndarray:
        """Full board of the last returned step, ``(C, H, W)`` uint8.

        The channels are ``STATE_CHANNELS``, followed by ``BOX_STATE_CHANNELS`` in games
        with boxes.
        """
        if self._info is None:
            raise RuntimeError("call reset() before state()")
        state = np.zeros(self.state_space.shape, dtype=np.uint8)
        state[0] = self._env.map_pool.walls[self._info["map_idx"][0]]
        pos = self._info["pos"][0]
        for channel, team in ((1, self._env.is_seeker), (2, ~self._env.is_seeker)):
            state[channel, pos[team, 0], pos[team, 1]] = 1
        if self.cfg.n_boxes:
            y, x = self._env.box_cells(self._info["box_pos"], self._info["box_shape"])[0].T
            state[3, y, x] = 1
            state[4, y, x] = self._info["box_locked"][0][self._env.cell_box]
        return state

    def render(self) -> np.ndarray:
        """RGB frame of the last returned step: timeline bar on top, board below."""
        if self.render_mode != "rgb_array":
            raise RuntimeError("create the environment with render_mode='rgb_array' to render")
        if self._info is None:
            raise RuntimeError("call reset() before render()")
        frame = render_frame(
            self._env.map_pool.walls[self._info["map_idx"][0]],
            self._info["pos"][0],
            self._info["facing"][0],
            self._env.is_seeker,
            self._visible,
            box_pos=self._info["box_pos"][0],
            box_shape=self._info["box_shape"][0],
            box_locked=self._info["box_locked"][0],
            held=self._info["held"][0],
        )
        bar = render_timeline(self._history, self.cfg.max_steps, frame.shape[1])
        return np.concatenate([bar, frame])

    def close(self) -> None:
        pass

    def _split_obs(self, obs: dict) -> dict:
        return {
            a: {"grid": obs["grid"][0, i], "vector": obs["vector"][0, i]}
            for i, a in enumerate(self.possible_agents)
        }

    def _split_info(self, info: dict) -> dict:
        """Per-agent privileged info.

        ``sees[j]`` tells whether the agent sees agent j, and ``held`` is the index of the
        box the agent holds (-1 for none).
        """
        return {
            a: {
                "pos": info["pos"][0, i].copy(),
                "facing": int(info["facing"][0, i]),
                "sees": info["sees"][0, i].copy(),
                "held": int(info["held"][0, i]),
                "t": int(info["t"][0]),
                "map_idx": int(info["map_idx"][0]),
            }
            for i, a in enumerate(self.possible_agents)
        }


def parallel_env(**kwargs) -> HideAndSeekParallelEnv:
    """PettingZoo-style factory for :class:`HideAndSeekParallelEnv`."""
    return HideAndSeekParallelEnv(**kwargs)
