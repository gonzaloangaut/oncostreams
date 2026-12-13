"""
Module containing the Culture class.

Classes:
    - Culture: Class that represents a culture of cells. Usually dependent
    on the Simulation class.
"""

from datetime import datetime
from typing import (
    Set,
    Dict,
    List,
    Tuple,
    Optional,
)

import pandas as pd
import numpy as np
import pickle
import os
import tempfile

from tumorsphere.core.cells import Cell
from tumorsphere.core.output import TumorsphereOutput
from tumorsphere.core.spatial_hash_grid import SpatialHashGrid
from tumorsphere.core.forces import Force, Anisotropic_Grosmann


class _UnionFind:
    """
    Manage disjoint groups of integer indices.

    In the cluster calculation, each integer index represents a cell
    and each disjoint group represents one connected component.

    Notes
    -----
    - ``parent[index]`` points to the parent of ``index`` in the internal tree.
    - A root is an index that points to itself.
    - ``size[root]`` stores the number of elements in the group represented
      by ``root``. Values of ``size`` are only meaningful for roots.
    """

    def __init__(self, number_of_elements: int):
        """
        Initialize one independent group for each element.

        Initially, every element is its own root and therefore represents
        a connected component of size one.
        """
        self.parent = np.arange(
            number_of_elements,
            dtype=int,
        )

        self.size = np.ones(
            number_of_elements,
            dtype=int,
        )

    def find(self, index: int) -> int:
        """
        Return the root of the group containing ``index``.

        Path compression is applied so that all nodes visited during the
        search point directly to the root. This makes future searches faster.
        """
        root = index

        # Follow parent links until reaching the root.
        while self.parent[root] != root:
            root = self.parent[root]

        # Make every node visited on the path point directly to the root.
        while self.parent[index] != index:
            next_index = self.parent[index]
            self.parent[index] = root
            index = next_index

        return int(root)

    def union(self, index_i: int, index_j: int) -> None:
        """
        Merge the groups containing ``index_i`` and ``index_j``.

        The smaller group is attached below the larger group to keep the
        internal trees shallow. If both groups have the same size, the
        numerically smaller root is retained for deterministic behavior.
        """
        root_i = self.find(index_i)
        root_j = self.find(index_j)

        # The two elements already belong to the same connected component.
        if root_i == root_j:
            return

        # After this possible swap, root_i represents the larger group.
        should_swap = self.size[root_i] < self.size[root_j] or (
            self.size[root_i] == self.size[root_j] and root_i > root_j
        )

        if should_swap:
            root_i, root_j = root_j, root_i

        # Attach the smaller tree below the root of the larger tree.
        self.parent[root_j] = root_i

        # Only the size stored at the surviving root remains relevant.
        self.size[root_i] += self.size[root_j]

    def groups(self) -> dict[int, list[int]]:
        """
        Return all connected components as lists of element indices.

        Returns
        -------
        groups : dict[int, list[int]]
            Dictionary whose keys are the roots and whose values contain
            the indices belonging to each connected component.
        """
        groups = {}

        for index in range(len(self.parent)):
            root = self.find(index)

            if root not in groups:
                groups[root] = []

            groups[root].append(index)

        return groups


class Culture:
    """State and time evolution of a culture of cells.

    Supports cell reproduction and fixed-population active-matter dynamics.
    ``backend='numpy'`` selects the reference implementation;
    ``backend='numba'`` selects the optimized planar, fixed-N
    ``Anisotropic_Grosmann`` implementation. The chosen output object
    controls which diagnostics are recorded.
    """

    def __init__(
        self,
        output: TumorsphereOutput,
        force: Force,
        grid: SpatialHashGrid,
        adjacency_threshold: float = 4,
        cell_radius: float = 1,
        cell_max_repro_attempts: int = 1000,
        cell_max_def_attempts: int = 10,
        first_cell_is_stem: bool = True,
        prob_stem: float = 0,
        prob_diff: float = 0,
        rng_seed: int = 110293658491283598,
        swap_probability: float = 0.5,
        initial_number_of_cells: int = 1,
        initial_fraction_elongated: float = 0.0,
        reproduction: bool = False,
        movement: bool = True,
        deformation: bool = True,
        stabilization_time: int = 120,
        overlap_threshold_ratio: float = np.exp(-1),
        delta_t: float = 0.05,
        deformation_attempt_period: Optional[float] = None,
        initial_aspect_ratio: float = 1,
        aspect_ratio_max: float = 5,
        cell_speed_max: float = 1,
        delta_aspect_ratio: float = 0.1,
        trabajo_final: bool = False,
        initialization_mode: str = "random",
        initial_positions: Optional[np.ndarray] = None,
        deformation_warmup_steps: int = 0,
        deformation_probe_steps: int = 0,
        elongation_sleep_steps: int = 0,
        contraction_overlap_safety_ratio: Optional[float] = None,
        cluster_range_factors: Tuple[float, ...] = (1.0, 1.1),
        cluster_alignment_angle_deg: float = 45.0,
        backend: str = "numpy",
    ):
        """
        Initialize a new culture of cells.

        Parameters
        ----------
        output : TumorsphereOutput
            The output object to record the simulation data.
        force : Force
            The force used in the interaction between cells.
        grid : SpatialHashGrid
            The spatial hash grid to be used in the simulation.
        backend : {"numpy", "numba"}, optional
            Select the reference or optimized fixed-N implementation.
        adjacency_threshold : int, optional
            The maximum distance at which two cells can be considered
            neighbors, by default 4.
        cell_radius : int, optional
            The radius of a cell, by default 1.
        cell_max_repro_attempts : int, optional
            The maximum number of reproduction attempts a cell can make,
            by default 1000.
        cell_max_def_attempts : int, optional
            The maximum number of deformation attempts a cell can make,
            by default 10.
        first_cell_is_stem : bool, optional
            Whether the first cell is a stem cell or not, by default False.
        prob_stem : float, optional
            The probability that a cell becomes a stem cell, by default 0.
        prob_diff : float, optional
            The probability that a cell differentiates, by default 0.
        rng_seed : int, optional
            Seed for the random number generator, by default
            110293658491283598.
        initial_number_of_cells : int, optional
            The initial number of cells in the culture.
        initial_fraction_elongated : float, optional
            The initial fraction of elongated cells.
        reproduction : bool
            Whether the cells reproduces or not.
        movement : bool
            Whether the cells moves or not.
        deformation : bool
            Whether the cells deforms or not.
        cell_area : float
            The area of all cells in the culture.
        stabilization_time : int
            The time we have to wait in order to start the deformation.
        overlap_threshold_ratio : float
            Normalized overlap threshold used to identify interacting pairs
            and reject elongation proposals. Defaults to exp(-1).
        delta_t : float
            The time interval used to move the cells.
        initial_apect_ratio : float
            The aspect_ratio of all cells in the culture at the begining of the simulation.
        aspect_ratio_max : float
            The max value of the aspect ratio that a cell can have after deforms.
        cell_speed_max : float
            The max value of speed that an elongated cell can achieve.
        delta_aspect_ratio : float
            Increase in the aspect ratio during deformation. If trabajo_final is True, then
            delta_aspect_ratio = aspect_ratio_max - 1
        trabajo_final : bool
            If True, use instantaneous shape changes by setting
            delta_aspect_ratio to aspect_ratio_max - 1.
            Otherwise, use the supplied delta_aspect_ratio.
        initialization_mode: str
            String to determine the initial conditions to use.
        initial_positions: Optional[np.ndarray] = None
            Initial positions for the case of triangular lattice.
        deformation_warmup_steps : int
            Number of initial deformation sweeps during which elongation
            attempts remain enabled before the optional adaptive sleep logic
            may start. The default is 0. Ignored when
            ``elongation_sleep_steps == 0``.
        deformation_probe_steps : int
            Number of consecutive active deformation sweeps without any
            successful deformation required before the optional adaptive sleep
            logic temporarily disables elongation. The default is 0. Ignored
            when ``elongation_sleep_steps == 0``.
        elongation_sleep_steps : int
            Number of deformation sweeps during which elongation attempts are
            disabled by the optional adaptive sleep optimization. The default
            is 0, which bypasses the adaptive sleep mechanism entirely.
            Contractions remain active when sleeping is explicitly enabled.
        contraction_overlap_safety_ratio : float or None
            Maximum normalized overlap allowed after an instantaneous
            contraction. Set to None to disable the safety check.
        cluster_range_factors : tuple of float
            Multiplicative geometric ranges used for cluster observables.
            The default ``(1.0, 1.1)`` corresponds to the interaction range
            and a 10% enlarged range.
        cluster_alignment_angle_deg : float
            Angular tolerance used by polar and nematic cluster graphs.
            Defaults to 45 degrees.

        Attributes
        ----------
        force : Force
            The force used in the interaction between cells.
        cell_max_repro_attempts : int
            Maximum number of reproduction attempts a cell can make.
        cell_max_def_attempts : int
            Maximum number of deformation attempts a cell can make.
        adjacency_threshold : int
            The maximum distance at which two cells can be considered
            neighbors.
        cell_radius : int
            The radius of a cell.
        prob_stem : float
            The probability that a cell becomes a stem cell.
        prob_diff : float
            The probability that a cell differentiates.
        swap_probability : float
            The probability that a cell swaps its type with its offspring.
        initial_number_of_cells : int, optional
            The initial number of cells in the culture.
        initial_fraction_elongated : float, optional
            The initial fraction of elongated cells.
        side : int, optional
            The length of the side of the square where the cells move.
        reproduction : bool
            Whether the cells reproduce or not
        movement : bool
            Whether the cells move or not
        deformation : bool
            Whether the cells deforms or not.
        cell_area : float
            The area of all cells in the culture.
        stabilization_time : int
            The time we have to wait in order to start the deformation.
        overlap_threshold_ratio : float
            Normalized overlap threshold used to identify interacting pairs
            and reject elongation proposals. Defaults to exp(-1).
        delta_t : float
            The time interval used to move
        initial_apect_ratio : float
            the aspect_ratio of all cells in the culture at the begining of the simulation.
        aspect_ratio_max : float
            The max value of the aspect ratio that a cell can have after deforms
        cell_speed_max : float
            The max value of speed that an elongated cell can achieve.
        delta_aspect_ratio : float
            Increase in the aspect ratio during deformation.
        rng : numpy.random.Generator
            Random number generator.
        first_cell_is_stem : bool
            Whether the first cell is a stem cell or not.
        cell_positions : numpy.ndarray
            Matrix to store the positions of all cells in the culture.
        cell_phies : numpy.ndarray
            Matrix to store the orientations in the x-y plane of all cells in the culture.
        cells : list[Cell]
            List of all cells in the culture.
        active_cells : list[Cell]
            List of all active cells in the culture.
        """
        # A single choice governs all production components. Individual
        # component flags remain internal until kernel dispatch is migrated.
        if backend not in ("numpy", "numba"):
            raise ValueError("backend must be 'numpy' or 'numba'.")
        if backend == "numba":
            if reproduction or not movement:
                raise ValueError("backend='numba' requires fixed-N movement")
            if not isinstance(force, Anisotropic_Grosmann):
                raise ValueError(
                    "backend='numba' only supports Anisotropic_Grosmann"
                )
        self.backend = backend

        # cell attributes
        self.force = force
        self.cell_max_repro_attempts = cell_max_repro_attempts
        self.cell_max_def_attempts = cell_max_def_attempts
        self.adjacency_threshold = adjacency_threshold
        self.cell_radius = cell_radius
        self.prob_stem = prob_stem
        self.prob_diff = prob_diff
        self.swap_probability = swap_probability
        self.initial_number_of_cells = initial_number_of_cells
        self.initial_fraction_elongated = initial_fraction_elongated
        self.reproduction = reproduction
        self.movement = movement
        self.deformation = deformation
        self.overlap_threshold_ratio = overlap_threshold_ratio
        self.contraction_overlap_safety_ratio = (
            contraction_overlap_safety_ratio
        )

        cluster_range_factors = tuple(
            float(value) for value in cluster_range_factors
        )
        if not cluster_range_factors or any(
            (not np.isfinite(value)) or value < 1.0
            for value in cluster_range_factors
        ):
            raise ValueError(
                "cluster_range_factors must contain finite values >= 1."
            )

        if (
            not np.isfinite(cluster_alignment_angle_deg)
            or not 0.0 <= cluster_alignment_angle_deg <= 90.0
        ):
            raise ValueError(
                "cluster_alignment_angle_deg must be between 0 and 90."
            )

        self.cluster_range_factors = tuple(sorted(set(cluster_range_factors)))
        self.cluster_alignment_angle_deg = float(cluster_alignment_angle_deg)

        self.delta_t = delta_t
        # Preserve the legacy behavior when None is provided:
        # perform one deformation sweep per integration step.
        if deformation_attempt_period is None:
            deformation_attempt_period = self.delta_t

        # Convert the physical deformation period into integration steps
        interval_in_steps = deformation_attempt_period / self.delta_t

        rounded_interval = int(round(interval_in_steps))

        # The physical period must be representable by an integer
        # number of integration steps
        if rounded_interval < 1 or not np.isclose(
            interval_in_steps,
            rounded_interval,
        ):
            raise ValueError(
                "deformation_attempt_period must be an integer "
                "multiple of delta_t."
            )

        self.deformation_attempt_period = float(deformation_attempt_period)

        self.deformation_attempt_interval_steps = rounded_interval

        # Number of deformation sweeps performed
        self.deformation_attempt_count = 0
        self.initial_aspect_ratio = initial_aspect_ratio
        self.aspect_ratio_max = aspect_ratio_max
        self.cell_speed_max = cell_speed_max
        self.stabilization_time = stabilization_time

        # Adaptive elongation timing
        self.deformation_warmup_steps = deformation_warmup_steps

        self.deformation_probe_steps = deformation_probe_steps

        self.elongation_sleep_steps = elongation_sleep_steps

        # Adaptive elongation state
        self.steps_without_deformation = 0
        self.elongation_sleep_remaining = 0

        # Select instantaneous or gradual shape changes
        self.trabajo_final = trabajo_final

        if self.trabajo_final:
            self.delta_aspect_ratio = aspect_ratio_max - 1.0
        else:
            self.delta_aspect_ratio = delta_aspect_ratio

        # we instantiate the culture's RNG with the provided entropy
        self.rng_seed = rng_seed
        self.rng = np.random.default_rng(rng_seed)

        # state whether this is a csc-seeded culture
        self.first_cell_is_stem = first_cell_is_stem

        # initialize the positions matrix
        self.cell_positions = np.empty((0, 3), float)

        # Instantaneous velocity resulting from the cell dynamics
        self.cell_instantaneous_velocities = np.empty(
            (0, 3),
            dtype=float,
        )

        # the phies matrix
        self.cell_phies = np.array([])

        # and the nematic tensors matrix
        self.nematic_tensors = np.empty((0, 3, 3), float)

        # we initialize the lists of cells
        self.cells = []
        self.active_cell_indexes = []

        # time at wich the culture was created
        self.simulation_start = self._get_simulation_time()

        # Additional objects
        self.output = output
        self.grid = grid

        # Deformation events accumulated since the previous output
        self.reset_deformation_event_counts()

        # Normalized-overlap statistics accumulated during the current
        # output interval. The mean uses the same neighbor-overlap values
        # examined by the interaction routine.
        self.max_normalized_overlap_interval = 0.0
        self.normalized_overlap_sum_interval = 0.0
        self.normalized_overlap_count_interval = 0
        self.overlap_interval_start_tic = 1

        # First timestep included in the current deformation interval
        self.deformation_interval_start_tic = 1

        # we set the grid's culture to this one
        self.grid.culture = self

        # calculation of the side of the culture using other parameters
        self.side = self.grid.bounds
        # and calculation of the cells_area given the radius
        self.cell_area = np.pi * self.cell_radius**2

        # Initial-condition protocol
        self.initialization_mode = initialization_mode

        if initial_positions is None:
            self.initial_positions = None

        else:
            self.initial_positions = np.asarray(
                initial_positions,
                dtype=float,
            ).copy()

    # ----------------database related behavior----------------

    def _get_simulation_time(self):
        # we get the current date and time
        """Return a human-readable local timestamp for culture metadata.

        The timestamp identifies when the culture was created; it is not
        the physical time variable used by the simulation.
        """
        current_time = datetime.now()
        # we format the string
        time_string = current_time.strftime("%Y-%m-%d %H:%M:%S")
        return time_string

    # ------------------cell related behavior------------------

    def generate_new_position(self, cell_index: int) -> np.ndarray:
        """
        Generate a proposed position for the child, adjacent to the given one.

        A new position for the child cell is randomly generated, at a distance
        equals to two times the radius of a cell (all cells are assumed to
        have the same radius). This is done by randomly choosing the angular
        spherical coordinates from a uniform distribution. It uses the cell
        current position and its radius.

        Returns
        -------
        new_position : numpy.ndarray
            A 3D vector representing the new position of the cell.

        Notes
        -----
        - All cells are assumed to have the same radius.
        - To get a uniform distribution of points in the unit sphere, we have
        to choose cos(theta) uniformly in [-1, 1] instead of theta uniformly
        in [0, pi].
        """
        cos_theta = self.rng.uniform(low=-1, high=1)
        theta = np.arccos(cos_theta)  # Convert cos(theta) to theta
        phi = self.rng.uniform(low=0, high=2 * np.pi)

        x = 2 * self.cell_radius * np.sin(theta) * np.cos(phi)
        y = 2 * self.cell_radius * np.sin(theta) * np.sin(phi)
        z = 2 * self.cell_radius * np.cos(theta)
        cell_position = self.cell_positions[cell_index]
        new_position = cell_position + np.array([x, y, z])
        return new_position

    def reproduce(self, cell_index: int, tic: int) -> None:
        """The given cell reproduces, generating a new child cell.

        Attempts to create a new cell in a random position, adjacent to the
        current cell, if the cell has available space. If the cell fails to
        find a position that doesn't overlap with existing cells, (for the
        estabished maximum number of attempts), no new cell is created, and
        the current one is deactivated. This means that we set its available
        space to `False` and remove it from the list of active cells.

        Notes
        -----
        The `if cell.available_space` might be redundant since we remove the
        cells from the `active_cells` list when seting that to `False`, but
        the statement is kept as a way of double checking.
        """
        cell = self.cells[cell_index]

        if cell.available_space:
            for attempt in range(self.cell_max_repro_attempts):
                # we generate a new proposed position for the child cell
                child_position = self.generate_new_position(cell_index)

                # if the position is not within the bounds of the simulation
                # we get the corresponding position
                if not self.grid.is_position_in_bounds(child_position):
                    child_position = self.grid.get_in_bounds_position(
                        child_position
                    )

                # set of all existing cell indexes that would neighbor the new
                # cell
                neighbor_indices = list(
                    self.grid.find_neighbors(
                        position=child_position,
                    )
                )
                # modifies the set in-place to remove the parent cell index
                neighbor_indices.remove(cell_index)

                # array with the distances from the proposed child position to
                # the other cells
                if len(neighbor_indices) > 0:
                    neighbor_position_mat = self.cell_positions[
                        neighbor_indices, :
                    ]
                    distance = np.linalg.norm(
                        child_position - neighbor_position_mat, axis=1
                    )
                else:
                    distance = np.array([])

                # boolean array specifying if there is no overlap between
                # the proposed child position and the other cells
                no_overlap = np.all(distance >= 2 * self.cell_radius)
                # if it is true that there is no overlap for
                # every element of the array, we break the loop
                if no_overlap:
                    break

            # if there was no overlap, we create a child in that position
            # if not, we do nothing but specifying that there is no available
            # space
            if no_overlap:
                # we create a child in that position
                if cell.is_stem:
                    random_number = self.rng.random()
                    if random_number <= self.prob_stem:  # ps
                        child_cell = Cell(
                            position=child_position,
                            culture=self,
                            is_stem=True,
                            parent_index=cell_index,
                            creation_time=tic,
                        )
                    else:
                        child_cell = Cell(
                            position=child_position,
                            culture=self,
                            is_stem=False,
                            parent_index=cell_index,
                            creation_time=tic,
                        )
                        if random_number <= (
                            self.prob_stem + self.prob_diff
                        ):  # pd
                            cell.is_stem = False
                            self.output.record_stemness(
                                cell_index, tic, cell.is_stem
                            )
                        elif (
                            self.rng.random() <= self.swap_probability
                        ):  # pa = 1-ps-pd
                            cell.is_stem = False
                            self.output.record_stemness(
                                cell_index, tic, cell.is_stem
                            )
                            child_cell.is_stem = True
                            self.output.record_stemness(
                                child_cell._index, tic, child_cell.is_stem
                            )
                else:
                    child_cell = Cell(
                        position=child_position,
                        culture=self,
                        is_stem=False,
                        parent_index=cell_index,
                        creation_time=tic,
                    )
            else:
                # The cell has no available space to reproduce
                cell.available_space = False
                # We no longer consider it active, so we remove *all* of its
                # instances from the list of active cell indexes
                set_of_current_active_cells = set(self.active_cell_indexes)
                set_of_current_active_cells.discard(cell_index)
                self.active_cell_indexes = list(set_of_current_active_cells)
                # We record the deactivation
                self.output.record_deactivation(cell_index, tic)
                # if there was no available space, we turn off reproduction
                # and record the change in the Cells table of the DataBase
        # else:
        #     pass
        # if the cell's neighbourhood is already full, we do nothing
        # (reproduction is turned off)

    # --------------------------- Radiotherapy things ------------------------

    def realization_name(self) -> str:
        """Return the name of the realization."""
        name = (
            f"culture_pd={self.prob_diff}"
            f"_ps={self.prob_stem}"
            f"_rng_seed={self.rng_seed}"
        )
        return name

    def radiotherapy_w_susceptibility(self) -> None:
        """Simulate a radiotherapy session by assigning susceptibilities.

        This function simulates a radiotherapy session where, due to increased
        O2 consumption, the active cells are more sensitive to radiation than
        quiescent cells. The probability of survival is different for active
        and quiescent cells, by a factor beta. However, all of this is left
        for postprocessing, so data can be used both for the described
        situation, or for another one where the cells are killed with a
        probability that varies with their position.

        A pandas.DataFrame is generated and saved with the following columns:
        - the norm of the position of the cell
        - the cell's stemness
        - whether the cell is active
        - a “suceptibility” that will indicate whether the cell was killed
          given the survival ratio (in postprocessing).
        """
        # we make the dictionary for the dataframe that will store the data
        susceptibility = self.rng.random(size=len(self.cells))
        norms = np.linalg.norm(self.cell_positions, axis=1)
        data = {
            "position_norm": norms,
            "stemness": [],
            "active": [],
            "susceptibility": susceptibility,
        }

        # we get the stemness, activity, and killing status of the cells
        for cell in self.cells:
            data["stemness"].append(cell.is_stem)
            data["active"].append(cell._index in self.active_cell_indexes)
            assert (
                cell._index in self.active_cell_indexes
            ) == cell.available_space

        # we make the dataframe
        df = pd.DataFrame(data, index=False)

        # we save the dataframe to a file
        filename = (
            f"radiotherapy_active_targeted_{self.realization_name()}.csv"
        )
        df.to_csv(filename)

    # ------------------movement related behavior------------------
    def calculate_relative_positions(
        self, cell_position: np.ndarray, neighbor_positions: np.ndarray
    ) -> np.ndarray:
        """Return minimum-image displacements from neighbors to a cell.

        Periodic wrapping is applied independently to x and y when the
        absolute difference exceeds half the box side. The z component is
        preserved without minimum-image correction, matching the reference
        implementation.

        Parameters
        ----------
        cell_position : np.ndarray
            Reference position with shape ``(3,)``.
        neighbor_positions : np.ndarray
            Neighbor coordinates with shape ``(M, 3)``.

        Returns
        -------
        np.ndarray
            Displacements ``cell_position - neighbor_positions``, shape
            ``(M, 3)``, with the x/y minimum-image correction.
        """

        # Numba uses the SAME minimum-image rule as NumPy.
        backend = self.backend
        if backend == "numba":
            from tumorsphere.core.relative_positions_numba import (
                periodic_relative_positions_numba,
            )

            return periodic_relative_positions_numba(
                cell_position, neighbor_positions, float(self.side)
            )
        if backend != "numpy":
            raise ValueError(f"Unknown backend: {backend!r}")

        # Calculate the relative positions between all the neighbors and the cell
        relative_positions = cell_position - neighbor_positions

        # Calculate the absolut distances
        abs_rx = np.abs(relative_positions[:, 0])
        abs_ry = np.abs(relative_positions[:, 1])

        # Choose the distance between two cells as the shortest distance taking into account the box
        # Create a mask that tells us if the distance is greater than half the side
        mask_x = abs_rx > 0.5 * self.side
        mask_y = abs_ry > 0.5 * self.side

        # For those True in masks, we adjust the position
        relative_positions[mask_x, 0] -= (
            np.sign(relative_positions[mask_x, 0]) * self.side
        )
        relative_positions[mask_y, 1] -= (
            np.sign(relative_positions[mask_y, 1]) * self.side
        )

        return relative_positions

    def calculate_overlap_components(
        self,
        cell_index: int,
        neighbor_indices: np.ndarray,
        relative_positions: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculate absolute, normalized, and maximum pairwise overlaps.

        Parameters
        ----------
        cell_index : int
            Index of the cell of reference.
        neighbor_indices : np.ndarray
            Indices of the neighboring cells.
        relative_positions : np.ndarray
            Array of relative positions of the cell with its neighbors (shape: (N, 3)).

        Returns
        -------
        overlaps : np.ndarray
            Absolute overlaps at the supplied relative positions.
        normalized_overlaps : np.ndarray
            Overlaps normalized by their pairwise maximum values.
        max_overlaps : np.ndarray
            Maximum overlaps for the given shapes and orientations.
        """
        cell = self.cells[cell_index]
        neighbor_indices = np.array(neighbor_indices, dtype=int)
        neighbors = [self.cells[i] for i in neighbor_indices]

        # extract phies
        phi_i = self.cell_phies[cell_index]
        phi_j = self.cell_phies[neighbor_indices]

        # diagonal terms
        d_i = cell.squared_diagonal
        d_j = np.array([neighbor.squared_diagonal for neighbor in neighbors])

        eps_i = cell.anisotropy
        eps_j = np.array([neighbor.anisotropy for neighbor in neighbors])

        # Select the compiled overlap implementation for the Numba backend.
        backend = self.backend
        if backend == "numba":
            from tumorsphere.core.overlap_numba import calculate_overlap_numba

            q_i = self.nematic_tensors[cell_index]
            q_j = self.nematic_tensors[neighbor_indices]
            return calculate_overlap_numba(
                float(d_i),
                np.asarray(d_j, dtype=np.float64),
                float(eps_i),
                np.asarray(eps_j, dtype=np.float64),
                float(phi_i),
                np.asarray(phi_j, dtype=np.float64),
                float(q_i[0, 0]),
                float(q_i[0, 1]),
                np.asarray(q_j[:, 0, 0], dtype=np.float64),
                np.asarray(q_j[:, 0, 1], dtype=np.float64),
                np.asarray(relative_positions, dtype=np.float64),
                float(self.cell_area),
            )
        if backend != "numpy":
            raise ValueError(f"Unknown backend: {backend!r}")

        cos_phi_diff = np.cos(phi_i - phi_j)

        beta = (
            (d_i + d_j) ** 2
            - (d_i * eps_i - d_j * eps_j) ** 2
            - 4 * d_i * d_j * eps_i * eps_j * (cos_phi_diff**2)
        )

        # Exploit the structure of the nematic tensors:
        # Q_yy = -Q_xx, Q_xy = Q_yx, and all z components vanish.
        # This avoids constructing and multiplying 3x3 matrices.

        weight_i = d_i * eps_i
        weight_j = d_j * eps_j
        diagonal_sum = d_i + d_j

        m_xx = (
            weight_i * self.nematic_tensors[cell_index, 0, 0]
            + weight_j * self.nematic_tensors[neighbor_indices, 0, 0]
        ) / diagonal_sum

        m_xy = (
            weight_i * self.nematic_tensors[cell_index, 0, 1]
            + weight_j * self.nematic_tensors[neighbor_indices, 0, 1]
        ) / diagonal_sum

        # Quadratic form r.T @ (I - M) @ r.
        # The z contribution remains valid for nonplanar positions.
        r = np.asarray(relative_positions)

        rx = r[:, 0]
        ry = r[:, 1]
        rz = r[:, 2]

        quad = (
            (1.0 - m_xx) * rx**2
            + (1.0 + m_xx) * ry**2
            - 2.0 * m_xy * rx * ry
            + rz**2
        )

        i_0 = 4 * self.cell_area**2 / (np.pi * np.sqrt(beta))

        # Evaluate the normalized overlap directly
        exponent = (d_i + d_j) / beta * quad
        normalized_overlaps = np.exp(-exponent)

        # Recover the absolute overlap using the same geometry
        max_overlaps = i_0
        overlaps = max_overlaps * normalized_overlaps

        return overlaps, normalized_overlaps, max_overlaps

    def calculate_overlaps(
        self,
        cell_index: int,
        neighbor_indices: np.ndarray,
        relative_positions: np.ndarray,
    ) -> np.ndarray:
        """Return absolute overlaps using the shared calculation."""
        overlaps, _, _ = self.calculate_overlap_components(
            cell_index=cell_index,
            neighbor_indices=neighbor_indices,
            relative_positions=relative_positions,
        )

        return overlaps

    def propose_new_position_to_deform(
        self, cell_index: int, new_phi: float, new_aspect_ratio: float
    ) -> np.ndarray:
        """Generate a proposed position for the cell, given a new phi and a new aspect
        ratio that help us to know if there is space available to deform the
        cell.

        Parameters
        ----------
        cell_index : int
            The index of the cell.
        new_phi : float
            The orientation of the new cell.
        new_aspect_ratio : float
            The aspect ratio of the new cell.

        Returns
        -------
        new_position : numpy.ndarray
            A 3D vector representing the new position of the cell.
        """
        # Calculate the major semi axis of the new cell
        new_semi_major_axis = np.sqrt(
            (self.cell_area * new_aspect_ratio) / np.pi
        )
        # and of the old cell
        old_semi_major_axis = np.sqrt(
            (self.cell_area * self.cells[cell_index].aspect_ratio) / np.pi
        )
        # Calculate the relative position of the old and new cells
        x = (new_semi_major_axis - old_semi_major_axis) * np.cos(new_phi)
        y = (new_semi_major_axis - old_semi_major_axis) * np.sin(new_phi)
        # Update the position
        new_position = self.cell_positions[cell_index] + np.array([x, y, 0])
        # Periodic boundary conditions
        new_position = np.mod(new_position, self.side)
        return new_position

    def calculate_max_overlaps(
        self,
        cell_index: int,
        neighbor_indices: list,  # shape (N,)
    ) -> np.ndarray:  # returns shape (N,)
        """Calculate the pairwise maximum Gaussian overlap for each neighbor.

        The maximum depends on the two cell geometries and orientations,
        but not on the distance between their centers.

        Parameters
        ----------
        cell_index : int
            Reference cell index.
        neighbor_indices : sequence of int
            Indices of cells to compare against the reference cell.

        Returns
        -------
        np.ndarray
            Maximum pairwise overlaps in the supplied neighbor order.
        """
        cell = self.cells[cell_index]
        neighbor_indices = np.array(neighbor_indices, dtype=int)
        neighbors = [self.cells[i] for i in neighbor_indices]

        # extract phies
        phi_i = self.cell_phies[cell_index]
        phi_j = self.cell_phies[neighbor_indices]

        # diagonal terms
        d_i = cell.squared_diagonal
        d_j = np.array([neighbor.squared_diagonal for neighbor in neighbors])

        eps_i = cell.anisotropy
        eps_j = np.array([neighbor.anisotropy for neighbor in neighbors])

        cos_phi_diff = np.cos(phi_i - phi_j)

        beta = (
            (d_i + d_j) ** 2
            - (d_i * eps_i - d_j * eps_j) ** 2
            - 4 * d_i * d_j * eps_i * eps_j * (cos_phi_diff**2)
        )
        # finally we can calculate i_0
        # i_0 = (4*pi*l_par_k*l_perp_k*l_par_j*l_perp_j)/sqrt(beta)
        # with l_parallel = np.sqrt((cell_area*cell.aspect_ratio)/np.pi)
        # and l_perp = sqrt(cell_area/(np.pi*cell.aspect_ratio))
        max_overlap = 4 * self.cell_area**2 / (np.pi * np.sqrt(beta))

        return max_overlap

    def update_nematic_tensors(self, cell_indices: np.ndarray = None) -> None:
        """Update nematic orientation tensors for the selected cells.

        Parameters
        ----------
        cell_indices : np.ndarray or list[int], optional
            Cell indices to update. By default, the implementation updates
            indices ``0..len(active_cell_indexes)-1``; this covers all
            cells in a fixed-N culture with contiguous indices.
        """
        if cell_indices is None:
            cell_indices = np.arange(len(self.active_cell_indexes))

        phies = self.cell_phies[cell_indices]
        cos2 = np.cos(2 * phies)
        sin2 = np.sin(2 * phies)

        Q = np.zeros((len(cell_indices), 3, 3))
        Q[:, 0, 0] = cos2
        Q[:, 0, 1] = sin2
        Q[:, 1, 0] = sin2
        Q[:, 1, 1] = -cos2

        self.nematic_tensors[cell_indices] = Q

    def _is_deformation_attempt_step(
        self,
        tic: int,
    ) -> bool:
        """
        Return whether a deformation sweep is scheduled at this step.
        """
        steps_since_stabilization = tic - self.stabilization_time

        return (
            steps_since_stabilization > 0
            and steps_since_stabilization
            % self.deformation_attempt_interval_steps
            == 0
        )

    def reset_deformation_event_counts(
        self,
    ) -> None:
        """
        Reset the deformation-event counters for a new recording interval.
        """
        self.deformation_event_counts = {
            "round_elongation_attempts": 0,
            "round_elongation_successes": 0,
            "elliptical_elongation_attempts": 0,
            "elliptical_elongation_successes": 0,
            "contraction_events": 0,
            "contraction_to_round_events": 0,
            "contraction_overlap_rejections": 0,
            "max_contraction_proposed_overlap": 0.0,
            "max_contraction_accepted_overlap": 0.0,
        }
        self._ensure_deformation_proposal_counts()

    def _ensure_deformation_proposal_counts(self) -> None:
        """Initialize diagnostics, including for older pickled cultures.

        Old checkpoints may contain an unfinished interval with calls
        for which no proposal-level information was collected. Preserve
        the original counters and mark that interval as incomplete.
        """
        counts = self.deformation_event_counts
        if "proposal_counts_complete" in counts:
            return
        counts.update(
            round_elongation_proposals=0,
            round_elongation_valid_proposals=0,
            round_elongation_valid_count_histogram=[0]
            * (max(0, int(self.cell_max_def_attempts)) + 1),
            elliptical_elongation_proposals=0,
            elliptical_elongation_valid_proposals=0,
            proposal_counts_complete=not (
                counts.get("round_elongation_attempts", 0)
                or counts.get("elliptical_elongation_attempts", 0)
            ),
        )

    def _record_elongation_proposals(
        self, phenotype: str, n_proposals: int, n_valid: int
    ) -> None:
        """Accumulate completed proposal evaluations without using the RNG."""
        counts = self.deformation_event_counts
        if "proposal_counts_complete" not in counts:
            self._ensure_deformation_proposal_counts()
        counts[f"{phenotype}_elongation_proposals"] += n_proposals
        counts[f"{phenotype}_elongation_valid_proposals"] += n_valid
        if phenotype == "round":
            histogram = counts["round_elongation_valid_count_histogram"]
            if n_proposals >= len(histogram):
                histogram.extend([0] * (n_proposals + 1 - len(histogram)))
            histogram[n_valid] += 1
        context = getattr(self, "_individual_counts_context", None)
        if context is not None:
            sink, index = context
            sink.record_proposals(index, phenotype, n_proposals, n_valid)

    def _record_individual_deformation(
        self, cell_index, kind, old_position, old_phi, old_ar,
        proposed_overlap, n_proposals=-1, n_valid=-1,
    ):
        """Observe an evaluated event only within an instrumented sweep."""
        mechanical_output = getattr(self, "_mechanical_output", None)
        if mechanical_output is not None and kind.startswith("contraction_"):
            mechanical_output.record_request(
                cell_index, kind == "contraction_accepted", proposed_overlap
            )
        counts_context = getattr(self, "_individual_counts_context", None)
        if counts_context is not None and kind.startswith("contraction_"):
            sink, index = counts_context
            sink.record_contraction(index, kind == "contraction_accepted")
        context = getattr(self, "_individual_deformation_context", None)
        if context is None:
            return
        output, step, rank = context
        output.record_event(
            step, rank, int(cell_index), kind,
            old_position, old_phi, old_ar,
            self.cell_positions[cell_index], self.cell_phies[cell_index],
            self.cells[cell_index].aspect_ratio,
            proposed_overlap, n_proposals, n_valid,
        )

    def _update_deformation_interval_max(
        self,
        key: str,
        value: float,
    ) -> None:
        """Update one maximum accumulated during the output interval."""
        self.deformation_event_counts[key] = max(
            self.deformation_event_counts.get(
                key,
                0.0,
            ),
            float(value),
        )

    def elongate_from_round(self, cell_index: int) -> bool:
        """Choose the valid proposal with the smallest maximum normalized overlap.

        All proposals start from the original position and use the same
        proposed aspect ratio. Exact ties are resolved randomly.
        """
        backend = self.backend
        if backend == "numba":
            from tumorsphere.core.elongation_grouped_numba import (
                elongate_from_round_grouped,
            )

            return elongate_from_round_grouped(self, cell_index)
        if backend != "numpy":
            raise ValueError(f"Unknown backend: {backend!r}")

        cell = self.cells[cell_index]
        n_attempts = self.cell_max_def_attempts

        if n_attempts <= 0:
            self._record_elongation_proposals("round", 0, 0)
            return False

        # Save the original state
        old_position = self.cell_positions[cell_index].copy()
        old_phi = self.cell_phies[cell_index]
        old_aspect_ratio = cell.aspect_ratio
        old_tensor = self.nematic_tensors[cell_index].copy()
        old_bucket = self.grid.get_hash_key(old_position)

        # All proposals share the same shape and displacement magnitude
        new_aspect_ratio = min(
            old_aspect_ratio + self.delta_aspect_ratio,
            self.aspect_ratio_max,
        )

        displacement_length = np.sqrt(
            (self.cell_area * new_aspect_ratio) / np.pi
        ) - np.sqrt((self.cell_area * old_aspect_ratio) / np.pi)

        candidate_neighbors_by_bucket = {}
        best_score = np.inf
        best_proposals = []
        n_valid = 0

        # Apply the proposed shape once for all attempts
        cell.set_aspect_ratio(new_aspect_ratio)

        try:
            for _ in range(n_attempts):
                new_phi = self.rng.uniform(
                    low=0,
                    high=2 * np.pi,
                )

                # Always propose from the original position
                new_position = np.mod(
                    old_position
                    + np.array(
                        [
                            displacement_length * np.cos(new_phi),
                            displacement_length * np.sin(new_phi),
                            0.0,
                        ]
                    ),
                    self.side,
                )

                self.cell_positions[cell_index] = new_position
                self.cell_phies[cell_index] = new_phi
                self.update_nematic_tensors([cell_index])

                # Reuse candidate lists for proposals in the same bucket
                proposal_bucket = self.grid.get_hash_key(new_position)

                if proposal_bucket not in candidate_neighbors_by_bucket:
                    candidate_neighbors_by_bucket[proposal_bucket] = [
                        neighbor_index
                        for neighbor_index in self.grid.find_neighbors(
                            position=new_position,
                        )
                        if neighbor_index != cell_index
                    ]

                candidate_neighbors = candidate_neighbors_by_bucket[
                    proposal_bucket
                ]

                if candidate_neighbors:
                    relative_positions = self.calculate_relative_positions(
                        new_position,
                        self.cell_positions[candidate_neighbors],
                    )

                    _, normalized_overlaps, _ = (
                        self.calculate_overlap_components(
                            cell_index=cell_index,
                            neighbor_indices=candidate_neighbors,
                            relative_positions=relative_positions,
                        )
                    )

                    score = float(np.max(normalized_overlaps))
                else:
                    score = 0.0

                # Only retain valid proposals with the best score
                if score <= self.overlap_threshold_ratio:
                    n_valid += 1
                    if score < best_score:
                        best_score = score
                        best_proposals = [(new_phi, new_position)]
                    elif score == best_score:
                        best_proposals.append((new_phi, new_position))

        finally:
            # Restore the original state, including if evaluation fails
            self.cell_positions[cell_index] = old_position
            self.cell_phies[cell_index] = old_phi
            self.nematic_tensors[cell_index] = old_tensor
            cell.set_aspect_ratio(old_aspect_ratio)

        self._record_elongation_proposals("round", n_attempts, n_valid)
        if not best_proposals:
            return False

        # Choose uniformly among proposals tied for the best score
        chosen_index = self.rng.choice(len(best_proposals))
        chosen_phi, chosen_position = best_proposals[chosen_index]

        # Commit the selected proposal
        cell.set_aspect_ratio(new_aspect_ratio)
        self.cell_positions[cell_index] = chosen_position
        self.cell_phies[cell_index] = chosen_phi
        self.update_nematic_tensors([cell_index])

        self._record_individual_deformation(
            cell_index, "round_elongation", old_position, old_phi,
            old_aspect_ratio, best_score, n_attempts, n_valid,
        )
        chosen_bucket = self.grid.get_hash_key(chosen_position)

        if chosen_bucket != old_bucket:
            self.grid.remove_cell_from_hash_table(
                cell_index,
                old_position,
            )
            self.grid.add_cell_to_hash_table(
                cell_index,
                chosen_position,
            )

        return True

    def elongate_from_elliptical(self, cell_index: int) -> bool:
        """Attempt one further elongation of an already elliptical cell.

        The existing orientation is retained. A proposed aspect ratio is
        obtained by adding ``delta_aspect_ratio`` up to ``aspect_ratio_max``;
        the associated new center is tested against the overlap threshold.
        On rejection the original position and shape are restored.

        Parameters
        ----------
        cell_index : int
            Index of the elliptical cell.

        Returns
        -------
        bool
            Whether the shape change was accepted.
        """
        cell = self.cells[cell_index]
        # we save the old attributes
        old_position = np.array(self.cell_positions[cell_index])
        old_aspect_ratio = cell.aspect_ratio
        # and get the place of the grid that correspond to the cell
        old_index = self.grid.get_hash_key(old_position)

        # The elliptical cell keeps its orientation during this proposal.
        new_aspect_ratio = min(
            old_aspect_ratio + self.delta_aspect_ratio, self.aspect_ratio_max
        )
        new_position = self.propose_new_position_to_deform(
            cell_index, self.cell_phies[cell_index], new_aspect_ratio
        )
        # updating attributes
        self.cell_positions[cell_index] = new_position
        cell.set_aspect_ratio(new_aspect_ratio)
        # and calculate the new place in the grid
        new_index = self.grid.get_hash_key(new_position)
        candidate_neighbors = list(
            self.grid.find_neighbors(
                position=new_position,
            )
        )
        # Exclude the deforming cell from the candidate list.
        candidate_neighbors.remove(cell_index)

        if not candidate_neighbors:
            no_overlap = True
        else:
            # Calculate relative positions for all neighbors
            relative_positions = self.calculate_relative_positions(
                self.cell_positions[cell_index],
                np.array(
                    [self.cell_positions[i] for i in candidate_neighbors]
                ),
            )
            # Vectorized overlap + threshold check
            _, normalized_overlaps, _ = self.calculate_overlap_components(
                cell_index=cell_index,
                neighbor_indices=candidate_neighbors,
                relative_positions=relative_positions,
            )

            mask = normalized_overlaps > self.overlap_threshold_ratio
            # If there is overlap, turn back to original values
            if np.any(mask):
                self.cell_positions[cell_index] = old_position
                cell.set_aspect_ratio(old_aspect_ratio)
                no_overlap = False
            else:
                no_overlap = True

        if no_overlap:
            # if there is no overlap, the new cell remains and we finish the loop
            succesful_elongation = True
            # if we have change the index, the candidate for neighbors also change
            # Update the index of the cell if necessary
            if old_index != new_index:
                self.grid.remove_cell_from_hash_table(cell_index, old_position)
                self.grid.add_cell_to_hash_table(cell_index, new_position)
        else:
            succesful_elongation = False

        # Elliptical elongation tests one proposal at the existing angle.
        self._record_elongation_proposals(
            "elliptical", 1, int(succesful_elongation)
        )
        if succesful_elongation and getattr(
            self, "_individual_deformation_context", None
        ) is not None:
            # The existing angle is retained. Only reduce already evaluated
            # overlaps; do not run another neighbor search.
            score = (
                float(np.max(normalized_overlaps))
                if candidate_neighbors else 0.0
            )
            self._record_individual_deformation(
                cell_index, "elliptical_elongation", old_position,
                self.cell_phies[cell_index], old_aspect_ratio, score, 1, 1,
            )
        return succesful_elongation

    def _calculate_max_normalized_overlap(
        self,
        cell_index: int,
    ) -> float:
        """Return the largest normalized overlap around one cell.

        The cell must already have the proposed shape when this method is
        called.
        """
        # Find possible neighbors using the spatial hash grid
        candidate_neighbors = [
            neighbor_index
            for neighbor_index in self.grid.find_neighbors(
                position=self.cell_positions[cell_index],
            )
            if neighbor_index != cell_index
        ]

        if not candidate_neighbors:
            return 0.0

        # Calculate relative positions for all neighbors
        relative_positions = self.calculate_relative_positions(
            self.cell_positions[cell_index],
            self.cell_positions[candidate_neighbors],
        )

        _, normalized_overlaps, _ = self.calculate_overlap_components(
            cell_index=cell_index,
            neighbor_indices=candidate_neighbors,
            relative_positions=relative_positions,
        )

        return float(np.max(normalized_overlaps))

    def shrink_from_elliptical(
        self,
        cell_index: int,
    ) -> bool:
        """
        Attempt to contract an elliptical cell.

        The overlap introduced by the proposed contraction is always
        measured. If a contraction overlap safety ratio is provided,
        contractions that exceed it are rejected.

        Parameters
        ----------
        cell_index : int
            Index of the cell.

        Returns
        -------
        successful_shrinking : bool
            True if the contraction was accepted, False otherwise.
        """
        cell = self.cells[cell_index]

        # The force did not request a contraction
        if not cell.shrink:
            return False

        # Calculate the aspect ratio after the proposed contraction
        old_aspect_ratio = cell.aspect_ratio
        old_phi = self.cell_phies[cell_index]

        new_aspect_ratio = max(
            old_aspect_ratio - self.delta_aspect_ratio,
            1.0,
        )

        # Temporarily apply the proposed shape
        cell.set_aspect_ratio(
            new_aspect_ratio,
        )

        # Measure the maximum normalized overlap produced by the
        # proposed contraction
        proposed_max_normalized_overlap = (
            self._calculate_max_normalized_overlap(
                cell_index=cell_index,
            )
        )

        # Update the maximum overlap proposed
        self._update_deformation_interval_max(
            key="max_contraction_proposed_overlap",
            value=proposed_max_normalized_overlap,
        )

        # Reject the proposed contraction if the safety criterion
        # is enabled and its threshold is exceeded
        safety_check_is_enabled = (
            self.contraction_overlap_safety_ratio is not None
        )
        if (
            safety_check_is_enabled
            and proposed_max_normalized_overlap
            > self.contraction_overlap_safety_ratio
        ):
            self.deformation_event_counts["contraction_overlap_rejections"] = (
                self.deformation_event_counts.get(
                    "contraction_overlap_rejections",
                    0,
                )
                + 1
            )

            # Restore the previous shape
            cell.set_aspect_ratio(
                old_aspect_ratio,
            )

            cell.shrink = False
            self._record_individual_deformation(
                cell_index, "contraction_rejected",
                self.cell_positions[cell_index], old_phi, old_aspect_ratio,
                proposed_max_normalized_overlap,
            )
            return False

        # The proposed contraction was accepted
        self._update_deformation_interval_max(
            key="max_contraction_accepted_overlap",
            value=proposed_max_normalized_overlap,
        )

        if cell.is_round:
            self.cell_phies[cell_index] = 0.0

            self.update_nematic_tensors(
                [cell_index],
            )

        # Finalize the accepted contraction
        cell.shrink = False
        self._record_individual_deformation(
            cell_index, "contraction_accepted",
            self.cell_positions[cell_index], old_phi, old_aspect_ratio,
            proposed_max_normalized_overlap,
        )
        return True

    def _get_significant_neighbors(
        self,
        cell_index: int,
        update_overlap_diagnostic: bool = False,
    ) -> np.ndarray:
        """
        Return neighbors whose normalized overlap exceeds the threshold.

        Candidates are obtained from the spatial hash grid. A pair
        interacts when its overlap exceeds `overlap_threshold_ratio`
        times its maximum possible overlap, without an additional
        distance cutoff.

        The same criterion applies to instantaneous and gradual
        deformation modes.

        Notes
        -----
        Relative positions, absolute overlaps, and normalized overlaps
        are stored in temporary symmetric caches.
        """
        cell = self.cells[cell_index]

        # Find possible neighbors using the spatial hash grid
        candidate_neighbors = [
            neighbor_index
            for neighbor_index in self.grid.find_neighbors(
                position=self.cell_positions[cell_index],
            )
            if neighbor_index != cell_index
        ]

        # Identify neighbors whose relative positions have not yet
        # been calculated during this timestep
        to_calculate_relative_pos = [
            neighbor_index
            for neighbor_index in candidate_neighbors
            if neighbor_index not in cell.neighbors_relative_pos
        ]
        # Calculate the relative position to them
        if to_calculate_relative_pos:
            neighbor_positions = self.cell_positions[to_calculate_relative_pos]

            relative_positions = self.calculate_relative_positions(
                self.cell_positions[cell_index],
                neighbor_positions,
            )

            # Store each result for both cells in the pair.
            for neighbor_index, relative_position in zip(
                to_calculate_relative_pos,
                relative_positions,
            ):
                cell.neighbors_relative_pos[neighbor_index] = relative_position

                self.cells[neighbor_index].neighbors_relative_pos[
                    cell_index
                ] = -relative_position

        # Identify pairs whose overlap components are not yet cached
        to_calculate_overlap = [
            neighbor_index
            for neighbor_index in candidate_neighbors
            if (
                neighbor_index not in cell.neighbors_overlap
                or neighbor_index not in cell.neighbors_normalized_overlap
            )
        ]

        if to_calculate_overlap:
            relative_positions_overlap = [
                cell.neighbors_relative_pos[neighbor_index]
                for neighbor_index in to_calculate_overlap
            ]

            overlaps, normalized_overlaps, _ = (
                self.calculate_overlap_components(
                    cell_index=cell_index,
                    neighbor_indices=to_calculate_overlap,
                    relative_positions=relative_positions_overlap,
                )
            )

            # Store both quantities symmetrically for each pair
            for neighbor_index, overlap, normalized_overlap in zip(
                to_calculate_overlap,
                overlaps,
                normalized_overlaps,
            ):
                neighbor = self.cells[neighbor_index]

                cell.neighbors_overlap[neighbor_index] = overlap
                neighbor.neighbors_overlap[cell_index] = overlap

                cell.neighbors_normalized_overlap[neighbor_index] = (
                    normalized_overlap
                )

                neighbor.neighbors_normalized_overlap[cell_index] = (
                    normalized_overlap
                )

        neighbor_indices = np.asarray(
            list(cell.neighbors_overlap.keys()),
            dtype=int,
        )

        if neighbor_indices.size == 0:
            return np.empty(0, dtype=int)

        # Retrieve values in the same order as neighbor_indices
        normalized_overlaps = np.asarray(
            [
                cell.neighbors_normalized_overlap[neighbor_index]
                for neighbor_index in neighbor_indices
            ],
            dtype=float,
        )

        # Accumulate overlap diagnostics before filtering interacting neighbors.
        # The same pair can be encountered from both cells; this does not
        # change the mean because both directions carry the same value.
        if update_overlap_diagnostic:
            self.max_normalized_overlap_interval = max(
                self.max_normalized_overlap_interval,
                float(np.max(normalized_overlaps)),
            )
            self.normalized_overlap_sum_interval += float(
                np.sum(normalized_overlaps)
            )
            self.normalized_overlap_count_interval += int(
                normalized_overlaps.size
            )

        significant_neighbors_mask = (
            normalized_overlaps > self.overlap_threshold_ratio
        )

        return neighbor_indices[significant_neighbors_mask]

    def interaction(
        self, cell_index: int, delta_t: float
    ) -> Tuple[np.ndarray, float]:
        """Calculate one cell's displacement and orientation increment.

        Only the NumPy backend supports this per-cell method. The optimized
        Numba backend calculates the complete interaction sweep inside
        ``Culture.simulate``. This method returns increments without moving
        the cell; the caller applies the increments in a separate step.

        Parameters
        ----------
        cell_index : int
            Index of the cell.
        delta_t : float
            Simulation time step.

        Returns
        -------
        np.ndarray
            Position increment with shape ``(3,)``.
        float
            Orientation increment in radians.
        """
        backend = self.backend
        if backend == "numba":
            raise RuntimeError(
                "Batch backends process full sweeps; call Culture.simulate()"
            )
        if backend != "numpy":
            raise ValueError(f"Unknown backend: {backend!r}")

        cell = self.cells[cell_index]

        significant_neighbors_indexes = self._get_significant_neighbors(
            cell_index=cell_index,
            # OutputDemux computes this once per output configuration.
            # Fall back to the original True for unknown/legacy outputs.
            update_overlap_diagnostic=getattr(
                self.output, "collect_overlap_statistics", True
            ),
        )
        # Calculate interaction with final neighbors
        dif_position, dif_phi = self.force.calculate_interaction(
            self.cells,
            self.cell_phies,
            cell_index,
            delta_t,
            self.cell_area,
            significant_neighbors_indexes,
            self.nematic_tensors,
        )

        # Reset the neighbor dictionaries to empty
        cell.neighbors_relative_pos.clear()
        cell.neighbors_overlap.clear()
        cell.neighbors_normalized_overlap.clear()

        # Return the change in the position and in the phi angle of the cell
        return dif_position, dif_phi

    def calculate_clusters(
        self,
    ) -> dict[tuple[str, str, float], list[list[int]]]:
        """Calculate spatial, polar and nematic cluster graphs.

        Cluster definitions are based on the normalized Gaussian overlap.
        ``range_factor=1`` uses the same threshold as the interaction network.
        Larger range factors reproduce the geometric dilation used in the
        analysis notebooks: the overlap threshold becomes
        ``overlap_threshold_ratio ** range_factor**2``.

        Round cells only have spatial clusters. Elongated cells have spatial,
        polar and nematic clusters. Polar edges require
        ``cos(delta_phi) >= cos(theta_c)``; nematic edges require
        ``abs(cos(delta_phi)) >= cos(theta_c)``.

        Returns
        -------
        clusters : dict
            Mapping ``(phenotype, alignment, range_factor)`` to a list of
            connected components. Every component contains global cell indices;
            isolated cells appear as clusters of size one.
        """
        number_of_cells = len(self.cells)

        # Build the list of cluster graph specifications. Each specification is a
        # tuple of (phenotype, alignment, range_factor).
        graph_specs = []

        for range_factor in self.cluster_range_factors:
            graph_specs.append(("round", "spatial", range_factor))

            for alignment in ("spatial", "polar", "nematic"):
                graph_specs.append(("elongated", alignment, range_factor))

        if number_of_cells == 0:
            return {spec: [] for spec in graph_specs}

        # Initialize a union-find data structure for each cluster graph specification
        union_finds = {
            spec: _UnionFind(number_of_cells) for spec in graph_specs
        }

        thresholds = {
            range_factor: self.overlap_threshold_ratio ** (range_factor**2)
            for range_factor in self.cluster_range_factors
        }

        cos_threshold = np.cos(np.deg2rad(self.cluster_alignment_angle_deg))

        # The cluster observable can use a slightly longer range than the
        # dynamics. Ask the hash grid for enough buckets to cover the largest
        # requested geometric range.
        base_search_radius = (
            2.0
            * self.cell_radius
            * np.sqrt(
                self.aspect_ratio_max * (-np.log(self.overlap_threshold_ratio))
            )
        )

        cluster_search_radius = base_search_radius * max(
            self.cluster_range_factors
        )

        bucket_radius = max(
            1,
            int(np.ceil(cluster_search_radius / self.grid.cube_size)),
        )

        # Iterate over all cells and find their neighbors in the cluster search radius
        for cell_index in range(number_of_cells):
            candidate_neighbors = sorted(
                {
                    int(neighbor_index)
                    for neighbor_index in self.grid.find_neighbors(
                        position=self.cell_positions[cell_index],
                        bucket_radius=bucket_radius,
                    )
                    if int(neighbor_index) > cell_index
                }
            )

            if not candidate_neighbors:
                continue

            candidate_neighbors = np.asarray(
                candidate_neighbors,
                dtype=int,
            )

            relative_positions = self.calculate_relative_positions(
                self.cell_positions[cell_index],
                self.cell_positions[candidate_neighbors],
            )

            _, normalized_overlaps, _ = self.calculate_overlap_components(
                cell_index=cell_index,
                neighbor_indices=candidate_neighbors,
                relative_positions=relative_positions,
            )

            cell_is_round = self.cells[cell_index].is_round
            phi_i = self.cell_phies[cell_index]

            for neighbor_index, xi in zip(
                candidate_neighbors,
                normalized_overlaps,
            ):
                neighbor_is_round = self.cells[neighbor_index].is_round

                if cell_is_round != neighbor_is_round:
                    continue

                phenotype = "round" if cell_is_round else "elongated"

                if phenotype == "elongated":
                    cos_delta = float(
                        np.cos(phi_i - self.cell_phies[neighbor_index])
                    )

                    polar_aligned = cos_delta >= cos_threshold
                    nematic_aligned = abs(cos_delta) >= cos_threshold

                for range_factor in self.cluster_range_factors:
                    if xi <= thresholds[range_factor]:
                        continue

                    union_finds[(phenotype, "spatial", range_factor)].union(
                        cell_index,
                        int(neighbor_index),
                    )

                    if phenotype == "elongated":
                        if polar_aligned:
                            union_finds[
                                (phenotype, "polar", range_factor)
                            ].union(
                                cell_index,
                                int(neighbor_index),
                            )

                        if nematic_aligned:
                            union_finds[
                                (phenotype, "nematic", range_factor)
                            ].union(
                                cell_index,
                                int(neighbor_index),
                            )

        clusters = {}

        # Convert the union-find structures into lists of clusters for each specification
        for spec, union_find in union_finds.items():
            phenotype, _, _ = spec
            groups = union_find.groups()

            phenotype_clusters = []

            for cluster_indices in groups.values():
                representative = cluster_indices[0]
                representative_phenotype = (
                    "round"
                    if self.cells[representative].is_round
                    else "elongated"
                )

                if representative_phenotype == phenotype:
                    phenotype_clusters.append(list(cluster_indices))

            clusters[spec] = phenotype_clusters

        return clusters

    def move(
        self,
        dif_positions: np.ndarray,
        dif_phies: np.ndarray,
    ) -> None:
        """The given cell moves with a given velocity and changes its orientation.

        Attempts to move one step with a particular velocity and changes its orientation.
        If the cell arrives to a border of the culture's square, it appears on the other
        side (periodic boundary conditions).

        Parameters
        ----------
        dif_positions : np.ndarray
            Matrix that contains the changes in position of all the cells.
        dif_phies : np.ndarray
            Matrix that contains the changes in orientation of all the cells.
        -----
        """
        # Copy the positions of the cells
        old_positions = self.cell_positions.copy()
        # Updating the cell's position
        self.cell_positions = self.cell_positions + dif_positions

        # and the angle
        self.cell_phies = self.cell_phies + dif_phies
        # Update the nematic tensors
        self.update_nematic_tensors()
        # Enforcing boundary condition
        self.cell_positions = np.mod(self.cell_positions, self.side)

        # Vectorize bucket comparison; keep sequential grid mutations in the
        # original active-cell order to preserve neighbor order and cache
        # invalidation (including after checkpoint restoration).
        dimension = self.grid.spatial_dimension
        if dimension == 2 and (
            np.any(old_positions[:, 2] != 0)
            or np.any(self.cell_positions[:, 2] != 0)
        ):
            raise ValueError("A 2D spatial grid requires z=0.")

        old_buckets = np.floor(
            old_positions[:, :dimension] / self.grid.cube_size
        ).astype(int)
        new_buckets = np.floor(
            self.cell_positions[:, :dimension] / self.grid.cube_size
        ).astype(int)
        bucket_changed = np.any(old_buckets != new_buckets, axis=1)

        for cell_index in self.active_cell_indexes:
            if bucket_changed[cell_index]:
                self.grid.remove_cell_from_hash_table(
                    cell_index, old_positions[cell_index]
                )
                self.grid.add_cell_to_hash_table(
                    cell_index, self.cell_positions[cell_index]
                )

    def _record_clusters_if_needed(
        self,
        tic: int,
        final_tic: int,
    ) -> None:
        """
        Calculate and record clusters when required by the active outputs.

        The clusters are calculated using the current cell positions,
        phenotypes and interaction network.
        """
        if not self.output.should_record_clusters(
            tic=tic,
            final_tic=final_tic,
        ):
            return

        clusters = self.calculate_clusters()

        self.output.record_cluster_state(
            tic=tic,
            final_tic=final_tic,
            cells=self.cells,
            cell_positions=self.cell_positions,
            cell_phies=self.cell_phies,
            cell_instantaneous_velocities=(self.cell_instantaneous_velocities),
            clusters=clusters,
            side=self.side,
        )

    def _record_local_order_if_needed(
        self,
        tic: int,
        final_tic: int,
    ) -> None:
        """
        Calculate and record local order parameters when required
        by the active outputs.

        The local observables are calculated using the current cell
        positions, phenotypes and orientations.
        """
        if not self.output.should_record_local_order(
            tic=tic,
            final_tic=final_tic,
        ):
            return

        self.output.record_local_order_state(
            tic=tic,
            final_tic=final_tic,
            cells=self.cells,
            cell_positions=self.cell_positions,
            cell_phies=self.cell_phies,
            side=self.side,
        )

    def _record_deformation_events_if_needed(
        self,
        tic: int,
        final_tic: int,
    ) -> None:
        """
        Record the deformation events accumulated during the current
        interval when required by the active outputs.

        After recording, reset the counters and begin a new interval.
        """
        if not self.output.should_record_deformation_events(
            tic=tic,
            final_tic=final_tic,
        ):
            return

        self.output.record_deformation_events(
            tic_start=self.deformation_interval_start_tic,
            tic_end=tic,
            final_tic=final_tic,
            event_counts=dict(self.deformation_event_counts),
        )

        self.reset_deformation_event_counts()

        self.deformation_interval_start_tic = tic + 1

    def _record_overlap_parameters_if_needed(
        self,
        tic: int,
        final_tic: int,
    ) -> None:
        """
        Record the maximum normalized overlap evaluated during the
        current interval when required by the active outputs.

        After recording, reset the maximum and begin a new interval.
        """
        if not self.output.should_record_overlap_parameters(
            tic=tic,
            final_tic=final_tic,
        ):
            return

        if self.normalized_overlap_count_interval > 0:
            mean_normalized_overlap = (
                self.normalized_overlap_sum_interval
                / self.normalized_overlap_count_interval
            )
        else:
            mean_normalized_overlap = np.nan

        self.output.record_overlap_parameters(
            tic_start=self.overlap_interval_start_tic,
            tic_end=tic,
            final_tic=final_tic,
            max_normalized_overlap=(self.max_normalized_overlap_interval),
            mean_normalized_overlap=mean_normalized_overlap,
        )

        self.max_normalized_overlap_interval = 0.0
        self.normalized_overlap_sum_interval = 0.0
        self.normalized_overlap_count_interval = 0

        self.overlap_interval_start_tic = tic + 1

    def save_checkpoint(self, checkpoint_path: str, tic: int) -> None:
        """
        Write a checkpoint atomically, preserving the previous one on failure.
        """
        # Persist observations before advancing the durable checkpoint.
        self.output.flush()
        checkpoint_path = os.path.abspath(checkpoint_path)
        checkpoint_dir = os.path.dirname(checkpoint_path)

        os.makedirs(checkpoint_dir, exist_ok=True)

        temporary_path = None

        try:
            # Use the same directory to allow an atomic replacement
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=checkpoint_dir,
                prefix=os.path.basename(checkpoint_path) + ".",
                suffix=".tmp",
                delete=False,
            ) as checkpoint_file:
                temporary_path = checkpoint_file.name

                state = self.rng.bit_generator.state

                pickle.dump(
                    (self, tic, state),
                    checkpoint_file,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

                # Flush Python buffers and synchronize the file before replacement
                checkpoint_file.flush()
                os.fsync(checkpoint_file.fileno())

            # Replace the previous checkpoint only after writing successfully
            os.replace(temporary_path, checkpoint_path)
            temporary_path = None

        finally:
            # Remove an unfinished temporary file after a handled failure
            if temporary_path is not None:
                try:
                    os.remove(temporary_path)
                except FileNotFoundError:
                    pass

    # ---------------------------------------------------------

    def simulate(
        self,
        num_times: int,
        start_tic: int,
        checkpoint_path: str,
        checkpoint_period: float = 10.0,
    ) -> None:
        """Advance culture dynamics for a specified number of time steps.

        Depending on the model configuration, steps may include reproduction,
        force-driven and self-propelled movement, rotational dynamics, and
        scheduled cell deformation. The selected backend only changes the
        numerical implementation of the supported dynamics. Initial states,
        outputs, and checkpoints are managed here.

        Parameters
        ----------
        num_times : int
            Number of steps to execute.
        start_tic : int
            Starting time-step index; used when resuming a simulation.
        checkpoint_path : str or None
            Destination checkpoint path. Disable checkpoint output with None.
        checkpoint_period : float, optional
            Positive interval between checkpoints in simulation time units.
        """
        # Validate the checkpoint period
        if not np.isfinite(checkpoint_period) or checkpoint_period <= 0:
            raise ValueError(
                "checkpoint_period must be a positive finite value."
            )
        # Determine the number of steps between checkpoints
        checkpoint_interval_steps = max(
            1,
            int(round(checkpoint_period / self.delta_t)),
        )

        # if the culture is brand-new, we create the tables of the DB and the
        # first cell
        if len(self.cells) == 0 and start_tic == 0:
            # we insert the register corresponding to this culture
            self.output.begin_culture(
                self.prob_stem,
                self.prob_diff,
                self.rng_seed,
                self.simulation_start,
                self.adjacency_threshold,
                self.swap_probability,
            )

            # we instantiate the first cell (only if reproduction)
            if self.reproduction:
                Cell(
                    position=np.array([0, 0, 0]),
                    culture=self,
                    is_stem=self.first_cell_is_stem,
                    parent_index=0,
                    available_space=True,
                )
            else:
                pass

            # We add all the cells in the case of movement
            if self.movement:
                # Calculate the number of initially elongated cells
                number_of_elongated_cells = int(
                    self.initial_number_of_cells
                    * self.initial_fraction_elongated
                )

                # Store the elongated indices in a boolean mask
                elongated_mask = np.zeros(
                    self.initial_number_of_cells,
                    dtype=bool,
                )

                # Take the elongated cells
                if number_of_elongated_cells > 0:
                    elongated_indices = self.rng.choice(
                        self.initial_number_of_cells,
                        size=number_of_elongated_cells,
                        replace=False,
                    )

                    elongated_mask[elongated_indices] = True

                # Define the parameters if the cell is round or elongated
                for cell_index in range(self.initial_number_of_cells):
                    if elongated_mask[cell_index]:
                        phi = self.rng.uniform(
                            low=0,
                            high=2 * np.pi,
                        )

                        aspect_ratio = self.aspect_ratio_max

                    else:
                        phi = (
                            0
                            if np.isclose(
                                self.initial_aspect_ratio,
                                1.0,
                            )
                            else self.rng.uniform(
                                low=0,
                                high=2 * np.pi,
                            )
                        )

                        aspect_ratio = self.initial_aspect_ratio

                    # Take the positions of the cells depending on the
                    # initialization mode
                    if self.initialization_mode == "random":
                        position = np.array(
                            [
                                self.rng.uniform(
                                    low=0,
                                    high=self.side,
                                ),
                                self.rng.uniform(
                                    low=0,
                                    high=self.side,
                                ),
                                0,
                            ],
                            dtype=float,
                        )

                    else:
                        position = self.initial_positions[cell_index].copy()

                    Cell(
                        position=position,
                        culture=self,
                        is_stem=(self.first_cell_is_stem),
                        phi=phi,
                        aspect_ratio=aspect_ratio,
                        parent_index=0,
                        shrink=False,
                        available_space=True,
                    )

            self.cell_instantaneous_velocities = np.zeros_like(
                self.cell_positions,
                dtype=float,
            )

            # Save the data (for dat, ovito, and/or SQLite)
            self.output.record_culture_state(
                tic=0,
                cells=self.cells,
                cell_positions=self.cell_positions,
                cell_phies=self.cell_phies,
                active_cell_indexes=self.active_cell_indexes,
                side=self.side,
                cell_area=self.cell_area,
            )

            # Calculate and save local order parameters
            self._record_local_order_if_needed(
                tic=0,
                final_tic=num_times,
            )
            # Save the clusters data
            self._record_clusters_if_needed(
                tic=0,
                final_tic=num_times,
            )

        self._ensure_deformation_proposal_counts()
        self.output.start_segment(self, start_tic)
        individual_output = self.output.individual_deformation_output()
        counts_output = self.output.individual_deformation_counts_output()
        mechanical_output = self.output.mechanical_parameters_output()
        sweep_output = self.output.deformation_sweeps_output()
        self._individual_deformation_context = None
        self._individual_counts_context = None
        self._mechanical_output = None

        # we simulate for num_times time steps
        for i in range(start_tic + 1, num_times + 1):
            self._mechanical_output = mechanical_output
            # we reproduce and (or) move the cells
            if self.reproduction:
                # we get a permuted copy of the cells list
                active_cell_indexes = self.rng.permutation(
                    self.active_cell_indexes
                )
                # and reproduce the cells in this random order
                for index in active_cell_indexes:
                    self.reproduce(cell_index=index, tic=i)

            if self.movement:
                # Deformation is evaluated before integrating step i, so the
                # current mechanical state is the state at tic i - 1.
                if (
                    i > self.stabilization_time
                    and self.deformation
                    and self._is_deformation_attempt_step(i - 1)
                ):
                    self.deformation_attempt_count += 1
                    # Boolean to see if the elongation is sleeping
                    elongation_is_sleeping = (
                        self.deformation_attempt_count
                        > (self.deformation_warmup_steps)
                        and self.elongation_sleep_remaining > 0
                    )

                    # Boolean to determine if any deformation occurred
                    deformation_occurred = False

                    # Run for every cell
                    active_cell_indexes = self.rng.permutation(
                        self.active_cell_indexes
                    )
                    if sweep_output is not None:
                        sweep_output.record_sweep(
                            i, active_cell_indexes, not elongation_is_sleeping
                        )

                    for rank, index in enumerate(active_cell_indexes):
                        if individual_output is not None:
                            self._individual_deformation_context = (
                                individual_output, i, rank
                            )
                        cell = self.cells[index]
                        if counts_output is not None:
                            self._individual_counts_context = (counts_output, index)
                            counts_output.record_visit(index, cell.is_round)

                        if cell.is_round:
                            # Round cells only try to elongate while elongation is active
                            if not elongation_is_sleeping:
                                # Add to the count of deformation events
                                self.deformation_event_counts[
                                    "round_elongation_attempts"
                                ] += 1

                                # Try to elongate it
                                success = self.elongate_from_round(index)

                                if success:
                                    # Deformation succesful
                                    deformation_occurred = True

                                    self.deformation_event_counts[
                                        "round_elongation_successes"
                                    ] += 1

                        else:
                            # Contractions are always allowed, including during sleep
                            success = self.shrink_from_elliptical(index)

                            if success:
                                # Deformation succesful
                                deformation_occurred = True

                                self.deformation_event_counts[
                                    "contraction_events"
                                ] += 1

                                # Check if the final state is a round cell
                                if cell.is_round:
                                    self.deformation_event_counts[
                                        "contraction_to_round_events"
                                    ] += 1

                            # If the cell cant shrink, it tries to elongate
                            elif (
                                not elongation_is_sleeping
                                and cell.aspect_ratio < self.aspect_ratio_max
                            ):

                                self.deformation_event_counts[
                                    "elliptical_elongation_attempts"
                                ] += 1

                                success = self.elongate_from_elliptical(index)

                                if success:
                                    # Deformation succesful
                                    deformation_occurred = True

                                    self.deformation_event_counts[
                                        "elliptical_elongation_successes"
                                    ] += 1

                    self._individual_deformation_context = None
                    self._individual_counts_context = None

                    # Adaptive elongation sleeping is an optional optimization.
                    # With the default ``elongation_sleep_steps == 0`` this
                    # whole mechanism is bypassed, so elongation is attempted
                    # at every scheduled deformation sweep.
                    if (
                        self.elongation_sleep_steps > 0
                        and self.deformation_attempt_count
                        > self.deformation_warmup_steps
                    ):
                        if elongation_is_sleeping:
                            # A contraction changes the geometry, so elongation
                            # is reactivated from the next deformation sweep.
                            if deformation_occurred:
                                self.elongation_sleep_remaining = 0
                                self.steps_without_deformation = 0
                            else:
                                self.elongation_sleep_remaining -= 1

                        else:
                            # While elongation is active, count consecutive
                            # deformation sweeps without a successful change.
                            if deformation_occurred:
                                self.steps_without_deformation = 0
                            else:
                                self.steps_without_deformation += 1

                            if (
                                self.steps_without_deformation
                                >= self.deformation_probe_steps
                            ):
                                self.elongation_sleep_remaining = (
                                    self.elongation_sleep_steps
                                )
                                self.steps_without_deformation = 0

                if mechanical_output is not None:
                    mechanical_output.begin_force_step(i)
                if self.backend == "numba":
                    # Evaluate all ordered pairs in one compiled sweep. The
                    # returned arrays are ordinary state increments: no cache
                    # is stored on Culture or serialized into checkpoints.
                    from tumorsphere.core.interaction_batch_numba import (
                        batch_interaction_step,
                    )

                    dif_positions, dif_phies = batch_interaction_step(
                        self,
                        self.delta_t,
                    )
                else:
                    # Reference per-cell path remains unchanged.
                    dif_positions = np.zeros(
                        (len(self.cells), 3),
                        dtype=float,
                    )

                    dif_phies = np.zeros(
                        len(self.cells),
                        dtype=float,
                    )
                    for index in self.active_cell_indexes:
                        dif_position, dif_phi = self.interaction(
                            cell_index=index,
                            delta_t=self.delta_t,
                        )
                        dif_positions[index] = dif_position
                        dif_phies[index] = dif_phi

                # Instantaneous resultant velocities
                self.cell_instantaneous_velocities = (
                    dif_positions / self.delta_t
                )
                # Move all cells
                self.move(dif_positions=dif_positions, dif_phies=dif_phies)

            self._mechanical_output = None
            # Save the data (for dat, ovito, and/or SQLite)
            self.output.record_culture_state(
                tic=i,
                cells=self.cells,
                cell_positions=self.cell_positions,
                cell_phies=self.cell_phies,
                active_cell_indexes=self.active_cell_indexes,
                side=self.side,
                cell_area=self.cell_area,
            )

            # Calculate and save local order parameters only when requested
            self._record_local_order_if_needed(
                tic=i,
                final_tic=num_times,
            )

            # Calculate and save clusters only when requested
            self._record_clusters_if_needed(
                tic=i,
                final_tic=num_times,
            )

            # Save the deformation events accumulated during the
            # current recording interval.
            self._record_deformation_events_if_needed(
                tic=i,
                final_tic=num_times,
            )

            # Save the maximum normalized overlap evaluated during
            # the current recording interval.
            self._record_overlap_parameters_if_needed(
                tic=i,
                final_tic=num_times,
            )

            if i == num_times:
                self.output.finish_segment(self, i)

            # Save periodically and at the final integration step
            if checkpoint_path and (
                i % checkpoint_interval_steps == 0 or i == num_times
            ):
                self.save_checkpoint(
                    checkpoint_path=checkpoint_path,
                    tic=i,
                )

        if num_times == start_tic:
            self.output.finish_segment(self, start_tic)

        self.output.record_final_state(
            tic=num_times,
            cells=self.cells,
            cell_positions=self.cell_positions,
            active_cell_indexes=self.active_cell_indexes,
        )
