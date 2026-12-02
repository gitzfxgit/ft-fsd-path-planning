#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
Special case of path calculation for skidpad.

Description: Skidpad requires a special case for path calculation. This file provides
a class that overwrites the path calculation for the skidpad track.
Project: fsd_path_planning
"""
from typing import Optional, Tuple

import numpy as np
from icecream import ic

from fsd_path_planning.calculate_path.core_calculate_path import (
    CalculatePath,
    PathCalculationInput,
)
from fsd_path_planning.types import FloatArray
from fsd_path_planning.utils.math_utils import trace_distance_to_next


class SkidpadCalculatePath(CalculatePath):
    """
    Skidpad needs a special case for path calculation. This class subclasses the general
    path calculation and injects skidpad specific logic.
    """

    def __init__(
        self,
        smoothing: float,
        predict_every: float,
        maximal_distance_for_valid_path: float,
        max_deg: int,
        mpc_path_length: float,
        mpc_prediction_horizon: int,
    ):
        super().__init__(
            smoothing,
            predict_every,
            maximal_distance_for_valid_path,
            max_deg,
            mpc_path_length,
            mpc_prediction_horizon,
        )
        self.index_along_path = 0
        # infinite skidpad (set by the pathing node before READY): at the start of the
        # exit jump back to the start of the first circle, so the car keeps doing the
        # figure eight (2 right, 2 left, ...) instead of leaving
        self.loop_forever = False
        self._loop_indices: Optional[Tuple[int, int]] = None

    @staticmethod
    def find_loop_indices(global_path: FloatArray) -> Optional[Tuple[int, int]]:
        """Indices where the path crosses the skidpad centre (0, 0) first (start of the
        first circle) and last (start of the exit). Same position and heading, so the
        path can jump from the last to the first."""
        radius = np.linalg.norm(global_path, axis=1)
        crossings = [
            i
            for i in range(1, len(global_path) - 1)
            if radius[i] < 0.5 and radius[i] <= radius[i - 1] and radius[i] <= radius[i + 1]
        ]
        if len(crossings) < 2:
            return None
        return crossings[0], crossings[-1]

    def set_new_input(self, new_input: PathCalculationInput) -> None:
        super().set_new_input(new_input)

    def fit_matches_as_spline(
        self,
        center_along_match_connection: FloatArray,  # pylint: disable=unused-argument
    ) -> FloatArray:
        global_path = self.input.global_path
        if global_path is None:
            return self.calculate_trivial_path()

        # estimate sampling rate
        mean_distance = np.mean(trace_distance_to_next(global_path[:10]))
        max_allowed_change = int(20 / mean_distance)

        loop = None
        if self.loop_forever:
            if self._loop_indices is None:
                self._loop_indices = self.find_loop_indices(global_path)
            loop = self._loop_indices
        if loop is not None and self.index_along_path >= loop[1]:
            self.index_along_path -= loop[1] - loop[0]

        min_index = max(self.index_along_path - max_allowed_change, 0)
        max_index = min(self.index_along_path + max_allowed_change, len(global_path))
        relevant_path = global_path[min_index:max_index]
        costs = self.cost_mpc_path_start(relevant_path)

        index_to_use = int(np.argmin(costs)) + min_index
        self.index_along_path = index_to_use

        final_index = index_to_use + int(25 / mean_distance)

        if loop is not None and final_index > loop[1]:
            # look ahead past the exit start continues into the first circle again
            loop_start, loop_end = loop
            rest = final_index - loop_end
            return np.vstack(
                (global_path[index_to_use:loop_end], global_path[loop_start : loop_start + rest])
            )

        return global_path[index_to_use:final_index]
