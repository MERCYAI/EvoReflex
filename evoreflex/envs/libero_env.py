"""LIBERO environment wrapper, preprocessing identical to openpi's examples/libero/main.py."""

from __future__ import annotations

import math
import pathlib

import numpy as np

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256
MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    quat = quat.copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


class LiberoTask:
    def __init__(self, task_suite_name: str, task_id: int, seed: int = 7, resize: int = 224, depth: bool = False):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        suite = benchmark.get_benchmark_dict()[task_suite_name]()
        task = suite.get_task(task_id)
        self.suite_name = task_suite_name
        self.task_id = task_id
        self.init_states = suite.get_task_init_states(task_id)
        # LIBERO-PRO / LIBERO-Plus variants (e.g. libero_10_swap, libero_goal_task) keep the base suite's horizon
        base = next(k for k in sorted(MAX_STEPS, key=len, reverse=True) if task_suite_name.startswith(k))
        self.max_steps = MAX_STEPS[base]
        self.resize = resize
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        # LIBERO-PRO task perturbations rewrite :language and :goal inside the BDDL file but keep the file name.
        import re

        def _lang(path: pathlib.Path) -> str | None:
            m = re.search(r"\(:language\s+([^)]*)\)", path.read_text()) if path.exists() else None
            return " ".join(m.group(1).split()) if m else None

        lang = _lang(bddl)
        orig = _lang(pathlib.Path(get_libero_path("bddl_files")) / base / task.bddl_file)
        self.metadata_instruction = task.language
        self.bddl_instruction = lang if (lang and orig and lang.lower() != orig.lower()) else task.language
        # Official LIBERO-PRO protocol (README's OpenVLA-OFT integration): the instruction is task.language, i.e. derived
        # from the BDDL FILE NAME, which task perturbations keep -> the policy gets the original instruction while the
        # goal changed. EVOREFLEX_INSTRUCTION=bddl switches to the rewritten :language (supplementary analysis only).
        import os

        self.instruction = self.bddl_instruction if os.environ.get("EVOREFLEX_INSTRUCTION") == "bddl" else task.language
        self.env = OffScreenRenderEnv(
            bddl_file_name=str(bddl), camera_heights=LIBERO_ENV_RESOLUTION, camera_widths=LIBERO_ENV_RESOLUTION,
            camera_depths=depth,
        )
        self.env.seed(seed)

    def reset(self, episode_idx: int, num_steps_wait: int = 10):
        self.env.reset()
        obs = self.env.set_init_state(self.init_states[episode_idx % len(self.init_states)])
        for _ in range(num_steps_wait):  # let objects settle
            obs, _, _, _ = self.env.step(LIBERO_DUMMY_ACTION)
        return obs

    def step(self, action):
        obs, reward, done, info = self.env.step(list(action))
        return obs, bool(done), info

    def observation(self, obs) -> dict:
        """Policy-ready observation (openpi pi05_libero format), without the prompt."""
        from openpi_client import image_tools

        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, self.resize, self.resize))
        wrist = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, self.resize, self.resize))
        state = np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        ).astype(np.float32)
        return {"observation/image": img, "observation/wrist_image": wrist, "observation/state": state}

    # ---- code-agent harness (RoboEvo²-style interface): RGB-D + camera calibration, no privileged object state
    CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}

    AGENT_RES = 512

    def agent_images(self, obs=None) -> dict[str, np.ndarray]:
        """Upright AGENT_RES x AGENT_RES views rendered for the code agent only (pi0.5 keeps its 256 px inputs);
        pixel (u, v) = (column, row) from the top-left. Also caches the matching depth for pixel_to_world."""
        from robosuite.utils import camera_utils as cu

        sim = self.env.env.sim
        out, self._agent_depth = {}, {}
        for k, c in self.CAMERAS.items():
            rgb, d = sim.render(camera_name=c, width=self.AGENT_RES, height=self.AGENT_RES, depth=True)
            out[k] = np.ascontiguousarray(rgb[::-1])
            self._agent_depth[k] = cu.get_real_depth_map(sim, d)[::-1]
        return out

    def pixel_to_world(self, obs, camera: str, u: float, v: float) -> np.ndarray | None:
        """3D world point (m) under pixel (u, v) of the last agent view, from its depth (median over a 5x5 patch)."""
        from robosuite.utils import camera_utils as cu

        cam = self.CAMERAS[camera]
        sim = self.env.env.sim
        H = W = self.AGENT_RES
        if not getattr(self, "_agent_depth", None):
            self.agent_images()
        depth = self._agent_depth[camera]
        r, c = int(np.clip(round(v), 2, H - 3)), int(np.clip(round(u), 2, W - 3))
        patch = depth[r - 2:r + 3, c - 2:c + 3].reshape(-1)
        d = np.full((1, H, W, 1), float(np.median(patch)), np.float64)
        c2w = np.linalg.inv(cu.get_camera_transform_matrix(sim, cam, H, W))
        p = cu.transform_from_pixels_to_world(np.array([[r, c]], float), d, c2w)[0]
        return p if np.all(np.isfinite(p)) else None

    def world_to_pixel(self, camera: str, p: np.ndarray) -> tuple[int, int]:
        from robosuite.utils import camera_utils as cu

        cam = self.CAMERAS[camera]
        T = cu.get_camera_transform_matrix(self.env.env.sim, cam, self.AGENT_RES, self.AGENT_RES)
        r, c = cu.project_points_from_world_to_camera(np.asarray(p)[None], T, self.AGENT_RES, self.AGENT_RES)[0]
        return int(c), int(r)

    def close(self):
        self.env.close()
