from abc import ABC, abstractmethod

import numpy as np


class Force(ABC):
    """
    The force or model used to calculate the interaction between 1 cell and all its
    neighbors.
    """

    # Let's add an abstract attribute to the class called 'name'
    @abstractmethod
    def name(self):
        """
        Gives the name of the force.
        """
        pass

    @abstractmethod
    def calculate_interaction(
        self,
        cells,
        phies,
        cell_index,
        delta_t,
        area,
        neighbors_indexes,
        nematic_tensors,
    ):
        """
        Given the force/model, it returns the change in the position and in the
        orientation of the cell because of the force or torque exerted.
        """
        pass


class No_Forces(Force):
    """
    There are no forces in the system.
    """

    def __init__(self):
        pass

    def name(self):
        return "No_Forces"

    def calculate_interaction(
        self,
        cells,
        phies,
        cell_index,
        delta_t,
        area,
        neighbors_indexes,
        nematic_tensors,
    ):
        """Return intrinsic displacement without pair forces or turning.

        The position increment is the cell's self-propulsion velocity
        multiplied by ``delta_t``; the orientation increment is zero.
        """
        cell = cells[cell_index]
        # there is no change in the orientation and no force so the only change in
        # position is because of the intrinsic velocity
        dif_phi = 0
        dif_position = (cell.velocity()) * delta_t
        return dif_position, dif_phi


class Spring_Force(Force):
    """
    The force used is a spring force. When two cells collide, they "bounce" on the
    opposite direction.
    """

    def __init__(
        self,
        k_spring_force: float = 0.5,
    ):
        self.k_spring_force = k_spring_force

    def name(self):
        """
        The force is a spring force with constant k.
        """
        return f"Spring_Force_k={self.k_spring_force}"

    def calculate_interaction(
        self,
        cells,
        phies,
        cell_index,
        delta_t,
        area,
        neighbors_indexes,
        nematic_tensors,
    ):
        """Compute spring-induced displacement and orientation change.

        Neighbor contributions are accumulated from stored relative
        positions and added to intrinsic motility. For moving cells, the
        angle increment follows the direction of the resulting velocity.
        The increments are returned, not applied to the culture state.
        """
        cell = cells[cell_index]

        # initialization of the parameters of interaction
        dif_velocity = np.zeros(3)

        # Calculate interaction with neighbors
        for neighbor_index in neighbors_indexes:
            relative_pos = cell.neighbors_relative_pos[neighbor_index]
            # we first calculate the force
            fx = -self.k_spring_force * (-relative_pos[0])
            fy = -self.k_spring_force * (-relative_pos[1])
            # Calculate change in velocity given by the force model
            dif_velocity_2 = np.array([fx, fy, 0])
            # Accumulate changes in velocity
            dif_velocity += dif_velocity_2

        # In this model the change in the velocity is equal to the force
        dif_position = (cell.velocity() + dif_velocity) * delta_t
        # Orientation change is based on the new velocity (if the cell moves intrinsically)
        dif_phi = 0
        if np.linalg.norm(cell.velocity()) != 0:
            dif_phi = (
                np.arctan2(
                    cell.velocity()[1] + dif_velocity[1],
                    cell.velocity()[0] + dif_velocity[0],
                )
                - phies[cell_index]
            )
            dif_phi = np.arctan2(
                np.sin(dif_phi), np.cos(dif_phi)
            )  # Normalize to [-pi, pi]

        return dif_position, dif_phi


class Vicsek(Force):
    """
    The cells move using the Vicsek model: if they are close enough (if they touch),
    their orientations allign.
    """

    def __init__(self):
        pass

    def name(self):
        return "Vicsek"

    def calculate_interaction(
        self,
        cells,
        phies,
        cell_index,
        delta_t,
        area,
        neighbors_indexes,
        nematic_tensors,
    ):
        # In this model there is no change in the velocity but in the orientation
        """Align a motile cell with its motile neighbors.

        The mean direction includes the cell itself. Only its intrinsic
        velocity contributes to displacement; a round, nonmotile cell
        keeps its orientation unchanged.
        """
        cell = cells[cell_index]
        # Calculate interaction with filtered neighbors
        dif_phi = 0  # Default value in case the cell is not moving
        # Their orientations allign (if the cell move)
        if np.linalg.norm(cell.velocity()) != 0:  # Check if the cell is moving
            # We take into account only the cells that move
            neighbors_indexes_moving = [
                index
                for index in neighbors_indexes
                if np.linalg.norm(cells[index].velocity()) != 0
            ]
            # Calculate the alignment based on moving neighbors
            sin_sum = np.sum(np.sin(phies[neighbors_indexes_moving]))
            cos_sum = np.sum(np.cos(phies[neighbors_indexes_moving]))
            alpha = np.arctan2(
                sin_sum + np.sin(phies[cell_index]),
                cos_sum + np.cos(phies[cell_index]),
            )
            dif_phi = alpha - phies[cell_index]
            # Normalize increment to the range [-pi, pi]
            dif_phi = np.arctan2(np.sin(dif_phi), np.cos(dif_phi))

        # No change in velocity, movement is straight with constant speed
        dif_position = cell.velocity() * delta_t
        return dif_position, dif_phi


class Vicsek_and_Spring_Force(Force):
    """
    Vicsek and Spring Force combined. They allign and bounce.
    """

    def __init__(
        self,
        k_spring_force: float = 0.5,
    ):
        self.k_spring_force = k_spring_force

    def name(self):
        """
        Vicsek and Spring Force combined with constant k for spirng force.
        """
        return f"Vicsek_and_Spring_Force_k={self.k_spring_force}"

    def calculate_interaction(
        self,
        cells,
        phies,
        cell_index,
        delta_t,
        area,
        neighbors_indexes,
        nematic_tensors,
    ):
        """Combine Vicsek orientation alignment and spring displacement.

        Moving neighbors determine the target orientation. Spring
        contributions are added to self-propulsion for the position
        increment, independently of the alignment calculation.
        """
        cell = cells[cell_index]
        # initialization of the parameters of interaction
        dif_velocity = np.zeros(3)
        # Calculate interaction with filtered neighbors
        dif_phi = 0  # Default value in case the cell is not moving
        # Their orientations allign (if the cell move)
        if np.linalg.norm(cell.velocity()) != 0:  # Check if the cell is moving
            # We take into account only the cells that move
            neighbors_indexes_moving = [
                index
                for index in neighbors_indexes
                if np.linalg.norm(cells[index].velocity()) != 0
            ]
            # Calculate the alignment based on moving neighbors
            sin_sum = np.sum(np.sin(phies[neighbors_indexes_moving]))
            cos_sum = np.sum(np.cos(phies[neighbors_indexes_moving]))
            alpha = np.arctan2(
                sin_sum + np.sin(phies[cell_index]),
                cos_sum + np.cos(phies[cell_index]),
            )
            dif_phi = alpha - phies[cell_index]
            # Normalize increment to the range [-pi, pi]
            dif_phi = np.arctan2(np.sin(dif_phi), np.cos(dif_phi))

        # And the difference in position is given by the spring force
        for neighbor_index in neighbors_indexes:
            relative_pos = cell.neighbors_relative_pos[neighbor_index]
            # we first calculate the force
            fx = -self.k_spring_force * (-relative_pos[0])
            fy = -self.k_spring_force * (-relative_pos[1])
            # Calculate change in velocity given by the force model
            dif_velocity_2 = np.array([fx, fy, 0])
            # Accumulate changes in velocity
            dif_velocity += dif_velocity_2

        # In this model the change in the velocity is equal to the force
        dif_position = (cell.velocity() + dif_velocity) * delta_t
        return dif_position, dif_phi


class Grosmann(Force):
    """
    The model is the given by Grosmann paper.
    """

    def __init__(
        self,
        kRep: float = 10,
        bExp: float = 3,
    ):
        self.kRep = kRep
        self.bExp = bExp

    def name(self):
        """
        Force model given by Grosmann paper with parameters k and gamma.
        """
        return f"Grosmann_k={self.kRep}_gamma={self.bExp}"

    def calculate_interaction(
        self,
        cells,
        phies,
        cell_index,
        delta_t,
        area,
        neighbors_indexes,
        nematic_tensors,
    ):
        # First of all we are going to calculate the force and the torque
        """Calculate Grossmann-model force and torque increments.

        Neighbor forces and torques use stored relative positions and
        the model's overlap kernel. Shape-dependent translational and
        rotational mobilities convert these totals to a displacement
        and angle increment. No culture state is changed here.
        """
        cell = cells[cell_index]
        # get some properties of the cell
        # nematic matrix
        Q_cell = nematic_tensors[cell_index]
        # longitudinal & transversal mobility
        if cell.is_round:
            mP = 1 / np.sqrt((area * cell.aspect_ratio) / np.pi)
            mS = 1 / np.sqrt((area * cell.aspect_ratio) / np.pi)
        else:
            mP = (
                1
                / np.sqrt((area * cell.aspect_ratio) / np.pi)
                * (3 * cell.aspect_ratio / 4.0)
                * (
                    (cell.aspect_ratio) / (1 - cell.aspect_ratio**2)
                    + (2.0 * cell.aspect_ratio**2 - 1.0)
                    / np.power(cell.aspect_ratio**2 - 1.0, 1.5)
                    * np.log(
                        cell.aspect_ratio + np.sqrt(cell.aspect_ratio**2 - 1.0)
                    )
                )
            )
            mS = (
                1
                / np.sqrt((area * cell.aspect_ratio) / np.pi)
                * (3 * cell.aspect_ratio / 8.0)
                * (
                    (cell.aspect_ratio) / (cell.aspect_ratio**2 - 1.0)
                    + (2.0 * cell.aspect_ratio**2 - 3.0)
                    / np.power(cell.aspect_ratio**2 - 1.0, 1.5)
                    * np.log(
                        cell.aspect_ratio + np.sqrt(cell.aspect_ratio**2 - 1.0)
                    )
                )
            )

        # rotational mobility
        mR = (
            3
            / (
                2
                * (area / np.pi)
                * (cell.aspect_ratio + 1 / cell.aspect_ratio)
            )
            * mP
        )

        # initialization of the parameters of interaction
        torque = 0
        force = np.zeros(3)
        # Calculate interaction with filtered neighbors
        for neighbor_index in neighbors_indexes:
            neighbor = cells[neighbor_index]
            relative_pos = cell.neighbors_relative_pos[neighbor_index]
            overlap = cell.neighbors_overlap[neighbor_index]
            # Calculate change in velocity and orientation given by the force model
            # First we calculate some parameters of the neighbor cell
            # nematic matrix
            Q_neighbor = nematic_tensors[neighbor_index]
            # and some parameters useful for the force
            # mean nematic matrix
            mean_nematic = (1 / 2) * (Q_cell + Q_neighbor)
            # relative angle
            relative_angle = phies[cell_index] - phies[neighbor_index]
            # and now we can calculate xi
            xi = np.exp(
                -1
                * np.matmul(
                    relative_pos,
                    (
                        np.matmul(
                            np.identity(3) - cell.anisotropy * mean_nematic,
                            relative_pos,
                        )
                    ),
                )
                / (
                    2
                    * (1 - cell.anisotropy**2 * (np.cos(relative_angle)) ** 2)
                    * cell.squared_diagonal
                )
            )

            # the kernel is: (k_rep = k, b_exp=gamma (from the paper))
            kernel = (self.kRep * self.bExp * xi**self.bExp) / (
                cell.squared_diagonal
                * (1 - cell.anisotropy**2 * (np.cos(relative_angle)) ** 2)
            )

            # finally we can calculate the force:
            force_2 = kernel * np.matmul(
                np.identity(3) - cell.anisotropy * mean_nematic, relative_pos
            )

            # On the other way, we calculate the torque
            # we introduce the theta = angle of r_kj
            theta = np.arctan2(relative_pos[1], relative_pos[0])
            torque_2 = (kernel / 2) * (
                cell.anisotropy
                * np.linalg.norm(relative_pos)
                ** 2  # (relative_pos_x**2 + relative_pos_y**2)
                * np.sin(2 * (phies[cell_index] - theta))
                + cell.anisotropy**2
                * (
                    np.matmul(
                        relative_pos,
                        (
                            np.matmul(
                                np.identity(3)
                                - cell.anisotropy * mean_nematic,
                                relative_pos,
                            )
                        ),
                    )
                    * np.sin(2 * (-relative_angle))
                    / (1 - cell.anisotropy**2 * (np.cos(relative_angle)) ** 2)
                )
            )

            # Accumulate changes in force and torque
            force += force_2
            torque += torque_2

        # Now that we have the force and torque we can calculate the change in velocity
        # and orientation as it is done in the paper.
        # then the change in the velocity is given by:
        dif_velocity = np.matmul(
            ((mP + mS) / 2) * np.identity(3) + ((mP - mS) / 2) * Q_cell,
            force,
        )
        # we calculate the change in the position of the cell, given all the neighbors.
        # Remember that the intrinsic velocity is already multiplied by the mobility
        # (Like in Grosmann paper).
        dif_position = (cell.velocity() + dif_velocity) * delta_t
        # and the change in the orientation:
        dif_phi = mR * torque * delta_t
        return dif_position, dif_phi


class Anisotropic_Grosmann(Force):
    """Anisotropic Grossmann-type force, torque, mobility and noise model.

    Pair contributions depend on normalized Gaussian overlap, cell
    geometry and orientation. The resulting deterministic displacement
    combines self-propulsion with a mobility-weighted interaction force.
    Translational/rotational noise contributes additional increments.

    Parameters
    ----------
    kRep : float, optional
        Repulsive interaction strength.
    bExp : float, optional
        Exponent applied to normalized overlap in the force kernel.
    noise_eta : float or None, optional
        Amplitude of the translational random displacement; None disables it.
    d_phi : float or None, optional
        Rotational diffusion strength; None disables rotational noise.
    shrinking : bool, optional
        Whether to update the cell's contraction request from mechanics.
    lambda_core : float, optional
        Short-range force amplification parameter, constrained to [0, 1].
    """

    def __init__(
        self,
        kRep: float = 10,
        bExp: float = 3,
        noise_eta: float = None,
        d_phi: float = None,
        shrinking: bool = False,
        lambda_core: float = 0.0,
    ):
        self.kRep = kRep
        self.bExp = bExp
        self.noise_eta = noise_eta
        self.d_phi = d_phi
        # Noise parameters remain fixed during each simulation
        self.translational_noise_enabled = bool(
            self.noise_eta is not None and not np.isclose(self.noise_eta, 0.0)
        )

        self.rotational_noise_enabled = bool(
            self.d_phi is not None and not np.isclose(self.d_phi, 0.0)
        )
        self.shrinking = shrinking
        if not np.isfinite(lambda_core) or not 0 <= lambda_core <= 1:
            raise ValueError("lambda_core must be between 0 and 1.")
        self.lambda_core = float(lambda_core)
        # Cache mobilities for each area and aspect ratio
        self._mobilities_cache = {}

    def name(self):
        """
        Force model given by the generalization of Grosmann paper with
        parameters k and gamma. If some noise is None, then there is no
        noise. If shrinking is True, we update the attribute of the cell
        in order to shrink if the force is strong enough.
        """
        name = f"Anisotropic_Grosmann_k={self.kRep:.2f}_gamma={self.bExp}"
        if (self.noise_eta is not None) or (self.d_phi is not None):
            name += f"_With_Noise"
        if self.lambda_core > 0:
            name += f"_lambda_core={self.lambda_core:g}"
        if self.noise_eta is not None:
            name += f"_eta={self.noise_eta:.3f}"
        if self.d_phi is not None:
            name += f"_d_phi={self.d_phi:.3f}"
        if self.shrinking is True:
            name += f"_With_Shrinking"
        return name

    def calculate_core_amplification(
        self,
        xi_power: float,
    ) -> float:
        """
        Return the short-range amplification of the original interaction.

        Parameters
        ----------
        xi_power : float
            Normalized overlap raised to the interaction exponent,
            xi**gamma.
        """
        if self.lambda_core == 0.0:
            return 1.0

        # Avoid division by zero if xi**gamma reaches one exactly
        # or exceeds it slightly because of numerical roundoff.
        xi_power_safe = np.clip(
            xi_power,
            0.0,
            np.nextafter(1.0, 0.0),
        )

        # Return the amplification factor,
        # which is 1 + lambda_core * xi**gamma / (1 - xi**gamma)
        return 1.0 + self.lambda_core * xi_power_safe / (1.0 - xi_power_safe)

    def calculate_mobilities(self, cell, area):
        """Return geometry-dependent longitudinal, transverse and rotational mobilities.

        Results are cached by ``(area, aspect_ratio)``. These factors act on
        interaction forces, torques and noise amplitudes; the intrinsic cell
        velocity is computed separately.

        Returns
        -------
        tuple[float, float, float]
            ``(mP, mS, mR)`` in that order.
        """
        # Reuse mobilities whenever the cell geometry matches
        cache_key = (area, cell.aspect_ratio)

        cached_mobilities = self._mobilities_cache.get(cache_key)

        if cached_mobilities is not None:
            return cached_mobilities

        # longitudinal & transversal mobility
        if cell.is_round:
            mP = 1 / np.sqrt((area * cell.aspect_ratio) / np.pi)
            mS = 1 / np.sqrt((area * cell.aspect_ratio) / np.pi)
        else:
            mP = (
                1
                / np.sqrt((area * cell.aspect_ratio) / np.pi)
                * (3 * cell.aspect_ratio / 4.0)
                * (
                    (cell.aspect_ratio) / (1 - cell.aspect_ratio**2)
                    + (2.0 * cell.aspect_ratio**2 - 1.0)
                    / np.power(cell.aspect_ratio**2 - 1.0, 1.5)
                    * np.log(
                        cell.aspect_ratio + np.sqrt(cell.aspect_ratio**2 - 1.0)
                    )
                )
            )
            mS = (
                1
                / np.sqrt((area * cell.aspect_ratio) / np.pi)
                * (3 * cell.aspect_ratio / 8.0)
                * (
                    (cell.aspect_ratio) / (cell.aspect_ratio**2 - 1.0)
                    + (2.0 * cell.aspect_ratio**2 - 3.0)
                    / np.power(cell.aspect_ratio**2 - 1.0, 1.5)
                    * np.log(
                        cell.aspect_ratio + np.sqrt(cell.aspect_ratio**2 - 1.0)
                    )
                )
            )

        # rotational mobility
        mR = (
            3
            / (
                2
                * (area / np.pi)
                * (cell.aspect_ratio + 1 / cell.aspect_ratio)
            )
            * mP
        )

        # Store the result for subsequent calls with the same geometry
        mobilities = (mP, mS, mR)
        self._mobilities_cache[cache_key] = mobilities

        return mobilities

    def calculate_noise(
        self,
        cells,
        phies,
        cell_index,
        area,
        delta_t,
        mP,
        mS,
        mR,
    ):
        """Generate translational and rotational increments for one cell.

        Random draws come from the culture's NumPy generator. Translational
        increments are sampled in axes parallel and perpendicular to the
        cell orientation, with amplitudes proportional to
        ``noise_eta * sqrt(mobility * delta_t)``. The returned translation
        is a position increment, not an instantaneous velocity.

        Returns
        -------
        tuple
            Translational increment and angular increment. A disabled
            component is returned as zero.
        """
        cell = cells[cell_index]

        # We add the noise in the position:
        # First in the parallel direction
        if not self.translational_noise_enabled:
            translational_noise = 0
        else:
            # We need the direction vector
            direction_vector = np.array(
                [
                    np.cos(phies[cell_index]),
                    np.sin(phies[cell_index]),
                    0,
                ]
            )
            s_nP = self.noise_eta * np.sqrt(mP * delta_t)
            nP = s_nP * cell.culture.rng.normal(0, 1)
            noise_parallel = nP * direction_vector

            # And in the perpendicular direction
            perpendicular_vector = np.array(
                [
                    np.cos(phies[cell_index] + np.pi / 2),
                    np.sin(phies[cell_index] + np.pi / 2),
                    0,
                ]
            )
            s_nS = self.noise_eta * np.sqrt(mS * delta_t)
            nS = s_nS * cell.culture.rng.normal(0, 1)
            noise_perpendicular = nS * perpendicular_vector

            # Translational noise
            translational_noise = noise_parallel + noise_perpendicular

        # Rotational noise
        if not self.rotational_noise_enabled:
            rotational_noise = 0
        else:
            s_nR = np.sqrt(2 * self.d_phi * mR * delta_t)
            rotational_noise = s_nR * cell.culture.rng.normal(0, 1)
        return translational_noise, rotational_noise

    def check_shrink_condition(
        self,
        cell,
        dif_velocity,
    ):
        """
        Updates the 'shrink' attribute of the cell that says wether it should
        shrink or not.
        The cell shrinks if the projection of the change in the velocity in the
        direction of the intrinsic velocity counteracts the speed.
        """
        # cell = self.cells[cell_index]
        # Now we want to see if the cell shrink. For these, we see the speed of the cell
        speed = np.linalg.norm(cell.velocity())
        # And calculate the projection of the diference in position in that direction
        if speed > 0:
            dif_velocity_project = (
                np.dot(dif_velocity, cell.velocity()) / speed
            )
        else:
            dif_velocity_project = 0
        # Store the contraction condition corresponding to the current force.
        # This prevents a request from remaining active until a later
        # deformation sweep after the mechanical condition has disappeared.
        cell.shrink = not cell.is_round and speed + dif_velocity_project <= 0
        output = getattr(cell.culture, "_mechanical_output", None)
        if output is not None:
            output.record_projection(
                cell._index, speed, dif_velocity_project, cell.shrink
            )

    def calculate_interaction(
        self,
        cells,
        phies,
        cell_index,
        delta_t,
        area,
        neighbors_indexes,
        nematic_tensors,
    ):
        # First of all we are going to calculate the force and torque and then
        # we see how these change the velocity and orientation
        """Return one cell's anisotropic force and torque increments.

        The force kernel uses normalized Gaussian overlaps and the two
        cells' shape and orientation tensors. A mobility tensor acts on
        the summed pair force, which is added to intrinsic motion.
        Translational and rotational random *increments* are added when
        enabled, advancing the culture's NumPy RNG. When configured,
        the mechanical contraction condition updates ``cell.shrink``.

        Returns
        -------
        tuple[np.ndarray, float]
            Position increment (shape ``(3,)``) and angle increment.
        """
        cell = cells[cell_index]
        # Get some properties of the cell
        # nematic matrix
        Q_cell = nematic_tensors[cell_index]

        # get the mobilities
        mP, mS, mR = self.calculate_mobilities(cell, area)
        # initialization of the parameters of interaction
        torque = 0
        force = np.zeros(3)

        identity = np.identity(3)
        # Calculate interaction with filtered neighbors
        for neighbor_index in neighbors_indexes:
            relative_pos = cell.neighbors_relative_pos[neighbor_index]
            # Reuse the normalized overlap computed during neighbor selection
            xi = cell.neighbors_normalized_overlap[neighbor_index]
            # Calculate change in velocity and orientation given by the force model
            neighbor = cells[neighbor_index]
            # First we calculate some parameters of the neighbor cell
            # nematic matrix
            Q_neighbor = nematic_tensors[neighbor_index]

            # relative position and angle
            relative_angle = phies[cell_index] - phies[neighbor_index]

            # we now calculate the mean nematic matrix (different than before) (the matrix M)
            matrix_M = (
                cell.squared_diagonal * cell.anisotropy * Q_cell
                + neighbor.squared_diagonal * neighbor.anisotropy * Q_neighbor
            ) / (cell.squared_diagonal + neighbor.squared_diagonal)

            # now we introduce the constant beta introduced by us in the TF
            beta = (
                (cell.squared_diagonal + neighbor.squared_diagonal) ** 2
                - (
                    cell.squared_diagonal * cell.anisotropy
                    - neighbor.squared_diagonal * neighbor.anisotropy
                )
                ** 2
                - 4
                * cell.squared_diagonal
                * cell.anisotropy
                * neighbor.squared_diagonal
                * neighbor.anisotropy
                * (np.cos(relative_angle)) ** 2
            )

            # Compute the power of xi for the core amplification calculation
            xi_power = xi**self.bExp

            # Calculate the core amplification factor
            core_amplification = self.calculate_core_amplification(
                xi_power=xi_power,
            )

            # Calculate the kernel with core amplification
            kernel = (
                2
                * self.kRep
                * self.bExp
                * xi_power
                * ((cell.squared_diagonal + neighbor.squared_diagonal) / beta)
                * core_amplification
            )
            # Reuse this matrix-vector product in both force and torque
            c_times_r = np.matmul(
                identity - matrix_M,
                relative_pos,
            )

            force_2 = kernel * c_times_r
            # On the other way, we calculate the torque
            # we introduce the theta=angle of r_kj
            theta = np.arctan2(relative_pos[1], relative_pos[0])
            torque_2 = kernel * (
                (
                    (
                        2
                        * cell.squared_diagonal
                        * cell.anisotropy
                        * neighbor.squared_diagonal
                        * neighbor.anisotropy
                        * np.sin(-2 * relative_angle)
                    )
                    / beta
                )
                * np.matmul(relative_pos, c_times_r)
                + (
                    cell.squared_diagonal
                    * cell.anisotropy
                    / (cell.squared_diagonal + neighbor.squared_diagonal)
                )
                * np.linalg.norm(relative_pos) ** 2
                * np.sin(2 * (phies[cell_index] - theta))
            )

            # Accumulate changes in force and torque
            force += force_2
            torque += torque_2

        # then the change in the velocity is given by:
        dif_velocity = np.matmul(
            ((mP + mS) / 2) * identity + ((mP - mS) / 2) * Q_cell,
            force,
        )
        # we calculate the change in the position of the cell, given all the neighbors.
        dif_position = (cell.velocity() + dif_velocity) * delta_t

        # and the change in the orientation:
        dif_phi = mR * torque * delta_t

        # we calculate the noise if we are in that case
        if self.translational_noise_enabled or self.rotational_noise_enabled:
            translational_noise, rotational_noise = self.calculate_noise(
                cells, phies, cell_index, area, delta_t, mP, mS, mR
            )
            dif_position += translational_noise
            dif_phi += rotational_noise

        # We check if the cell should shrink or not
        if self.shrinking is True:
            self.check_shrink_condition(cell, dif_velocity)

        return dif_position, dif_phi
