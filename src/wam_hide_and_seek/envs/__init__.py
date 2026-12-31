"""2D grid hide-and-seek environment."""

from .actions import ACTION_DELTAS, DIRECTION_DELTAS, N_ACTIONS, N_BOX_ACTIONS, Action, Direction
from .box_stats import BOX_STATS, BoxStatsEnv
from .config import EnvConfig
from .maps import MapPool, format_map, generate_map
from .pettingzoo_env import (
    BOX_STATE_CHANNELS,
    STATE_CHANNELS,
    HideAndSeekParallelEnv,
    parallel_env,
)
from .render import StepResult, render_frame, render_timeline, save_video
from .vec_env import (
    BOARD_CHANNELS,
    BOX_BOARD_CHANNELS,
    BOX_GRID_CHANNELS,
    BOX_VECTOR_FEATURES,
    GRID_CHANNELS,
    LONG_BOX_BOARD_CHANNELS,
    LONG_BOX_GRID_CHANNELS,
    VECTOR_FEATURES,
    EnvState,
    VecHideAndSeek,
)
from .visibility import (
    RayTable,
    build_ray_table,
    can_see,
    extract_windows,
    visible_from_windows,
    visible_window,
)

__all__ = [
    "ACTION_DELTAS",
    "BOARD_CHANNELS",
    "BOX_BOARD_CHANNELS",
    "BOX_GRID_CHANNELS",
    "BOX_STATE_CHANNELS",
    "BOX_STATS",
    "BOX_VECTOR_FEATURES",
    "DIRECTION_DELTAS",
    "GRID_CHANNELS",
    "LONG_BOX_BOARD_CHANNELS",
    "LONG_BOX_GRID_CHANNELS",
    "N_ACTIONS",
    "N_BOX_ACTIONS",
    "STATE_CHANNELS",
    "VECTOR_FEATURES",
    "Action",
    "BoxStatsEnv",
    "Direction",
    "EnvConfig",
    "EnvState",
    "HideAndSeekParallelEnv",
    "MapPool",
    "RayTable",
    "StepResult",
    "VecHideAndSeek",
    "build_ray_table",
    "can_see",
    "extract_windows",
    "format_map",
    "generate_map",
    "parallel_env",
    "render_frame",
    "render_timeline",
    "save_video",
    "visible_from_windows",
    "visible_window",
]
