"""
Stellar-wind injection into the fluid state.

In 3D the wind is a source of the stages of every scheme
(``_wind_ei3D_source``: mass and thermal energy injected around the centre of
the box, through ``_modules/_explicit_sources.py``). On the spherical 1D grid
the injection schemes of https://arxiv.org/abs/2107.14673 (mass-and-energy
overwrite, momentum-and-energy injection, thermal-energy injection) act once
per step; ``_wind_injection`` dispatches to the configured one.

The 3D source supports several simultaneous wind sources: their positions are
taken from the current N-body state when ``config.nbody_config.nbody`` is
enabled (so the winds track the N-body orbits), else from
``params.wind_params.wind_injection_positions``; their mass-loss rates and
terminal velocities come from tabulated stellar-evolution tracks
(``params.wind_params.real_params``) when
``config.wind_config.real_wind_params`` is enabled, else from the per-source
``wind_mass_loss_rates`` / ``wind_final_velocities`` arrays. Without any of
these, a single source at the centre of the box uses the scalar
``wind_mass_loss_rate`` / ``wind_final_velocity``. See ``_wind_source_params``.
"""

# general
from functools import partial

# typing
from typing import Union
from jaxtyping import Array, Float

# jax
import jax
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import STATE_TYPE
from astronomix._modules._stellar_wind.stellar_wind_options import (
    MEO,
    MEI,
    EI,
)

# astronomix containers
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.variable_registry.registered_variables import RegisteredVariables
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix._modules._stellar_wind.stellar_wind_options import WindParams

# astronomix functions
from astronomix._fluid_equations._equations import (
    conserved_state_from_primitive,
    pressure_from_energy,
    primitive_state_from_conserved,
)
from astronomix._modules._stellar_wind.stellar_wind_functions import (
    get_current_wind_params,
)


@partial(jax.jit, static_argnames=["config", "registered_variables"])
def _wind_injection(
    primitive_state: STATE_TYPE,
    dt: Float[Array, ""],
    config: SimulationConfig,
    params: SimulationParams,
    helper_data: HelperData,
    registered_variables: RegisteredVariables,
) -> STATE_TYPE:
    """Inject stellar wind into the spherical 1D grid over one step.

    Dispatches to the configured injection scheme.

    Args:
        primitive_state: The primitive state array.
        dt: The time step.
        config: The simulation configuration.
        params: The simulation parameters.
        helper_data: The helper data.
        registered_variables: The registered variables.

    Returns:
        The primitive state array with the stellar wind injected.
    """

    if config.dimensionality == 1:
        if config.wind_config.wind_injection_scheme == MEO:
            primitive_state = _wind_meo(
                params.wind_params,
                primitive_state,
                dt,
                helper_data,
                config.num_ghost_cells,
                config.wind_config.num_injection_cells,
                params.gamma,
            )
        elif config.wind_config.wind_injection_scheme == MEI:
            primitive_state = _wind_mei(
                params.wind_params,
                primitive_state,
                dt,
                config,
                helper_data,
                config.num_ghost_cells,
                config.wind_config.num_injection_cells,
                params.gamma,
                registered_variables,
            )
        elif config.wind_config.wind_injection_scheme == EI:
            primitive_state = _wind_ei(
                params.wind_params,
                primitive_state,
                dt,
                helper_data,
                config.num_ghost_cells,
                config.wind_config.num_injection_cells,
                params.gamma,
                registered_variables,
            )
        else:
            raise ValueError("Invalid wind injection scheme")
    else:
        raise ValueError("Invalid dimensionality")

    return primitive_state


# -------------------------------------------------------------
# =============== ↓ Wind injection schemes ↓ ==================
# -------------------------------------------------------------
#
# All injection schemes here follow https://arxiv.org/abs/2107.14673.


@partial(jax.jit, static_argnames=["num_ghost_cells", "num_injection_cells"])
def _wind_meo(
    wind_params: WindParams,
    primitive_state: Float[Array, "num_vars num_cells"],
    dt: Float[Array, ""],
    helper_data: HelperData,
    num_ghost_cells: int,
    num_injection_cells: int,
    gamma: Union[float, Float[Array, ""]],
) -> Float[Array, "num_vars num_cells"]:
    """Inject stellar wind by a momentum-and-energy-overwrite scheme (MEO).

    Args:
        wind_params: The wind parameters.
        primitive_state: The primitive state array.
        dt: The time step.
        helper_data: The helper data.
        num_ghost_cells: The number of ghost cells.
        num_injection_cells: The number of injection cells.
        gamma: The adiabatic index.

    Returns:
        The primitive state array with the stellar wind injected.
    """

    # Overwrite the density in the injection cells with the steady free-wind
    # density rho = M_dot * (r_out - r_in) / (v_inf * V_cell).
    density_overwrite = (
        wind_params.wind_mass_loss_rate
        / helper_data.cell_volumes[
            num_ghost_cells : num_injection_cells + num_ghost_cells
        ]
        / wind_params.wind_final_velocity
        * (
            helper_data.outer_cell_boundaries[
                num_ghost_cells : num_injection_cells + num_ghost_cells
            ]
            - helper_data.inner_cell_boundaries[
                num_ghost_cells : num_injection_cells + num_ghost_cells
            ]
        )
    )
    primitive_state = primitive_state.at[
        0, num_ghost_cells : num_injection_cells + num_ghost_cells
    ].set(density_overwrite)

    # Overwrite the velocity with the wind terminal velocity.
    primitive_state = primitive_state.at[
        1, num_ghost_cells : num_injection_cells + num_ghost_cells
    ].set(wind_params.wind_final_velocity)

    # Overwrite the pressure with the configured floor value.
    primitive_state = primitive_state.at[
        2, num_ghost_cells : num_injection_cells + num_ghost_cells
    ].set(wind_params.pressure_floor)

    return primitive_state


@partial(
    jax.jit,
    static_argnames=[
        "config",
        "num_ghost_cells",
        "num_injection_cells",
        "registered_variables",
    ],
)
def _wind_mei(
    wind_params: WindParams,
    primitive_state: Float[Array, "num_vars num_cells"],
    dt: Float[Array, ""],
    config: SimulationConfig,
    helper_data: HelperData,
    num_ghost_cells: int,
    num_injection_cells: int,
    gamma: Union[float, Float[Array, ""]],
    registered_variables: RegisteredVariables,
) -> Float[Array, "num_vars num_cells"]:
    """Inject stellar wind by a momentum-and-energy-injection scheme (MEI).

    Args:
        wind_params: The wind parameters.
        primitive_state: The primitive state array.
        dt: The time step.
        config: The simulation configuration.
        helper_data: The helper data.
        num_ghost_cells: The number of ghost cells.
        num_injection_cells: The number of injection cells.
        gamma: The adiabatic index.
        registered_variables: The registered variables.

    Returns:
        The primitive state array with the stellar wind injected.
    """

    conservative_state = conserved_state_from_primitive(
        primitive_state, gamma, config, registered_variables
    )

    # Spherical injection volume out to the outer boundary of the last
    # injection cell.
    injection_volume = (
        4
        / 3
        * jnp.pi
        * helper_data.outer_cell_boundaries[num_injection_cells + num_ghost_cells] ** 3
    )

    # Distribute the per-step wind mass, momentum and energy over the injection
    # volume and add them to the conserved state.
    delta_density = wind_params.wind_mass_loss_rate * dt / injection_volume
    delta_momentum = wind_params.wind_final_velocity * delta_density
    delta_energy = 0.5 * wind_params.wind_final_velocity**2 * delta_density

    conservative_state = conservative_state.at[
        0, num_ghost_cells : num_injection_cells + num_ghost_cells
    ].add(delta_density)
    conservative_state = conservative_state.at[
        1, num_ghost_cells : num_injection_cells + num_ghost_cells
    ].add(delta_momentum)
    conservative_state = conservative_state.at[
        2, num_ghost_cells : num_injection_cells + num_ghost_cells
    ].add(delta_energy)

    primitive_state = primitive_state_from_conserved(
        conservative_state, gamma, config, registered_variables
    )

    return primitive_state


@partial(
    jax.jit,
    static_argnames=["num_ghost_cells", "num_injection_cells", "registered_variables"],
)
def _wind_ei(
    wind_params: WindParams,
    primitive_state: Float[Array, "num_vars num_cells"],
    dt: Float[Array, ""],
    helper_data: HelperData,
    num_ghost_cells: int,
    num_injection_cells: int,
    gamma: Union[float, Float[Array, ""]],
    registered_variables: RegisteredVariables,
) -> Float[Array, "num_vars num_cells"]:
    """Inject stellar wind by a thermal-energy-injection scheme (EI).

    Args:
        wind_params: The wind parameters.
        primitive_state: The primitive state array.
        dt: The time step.
        helper_data: The helper data.
        num_ghost_cells: The number of ghost cells.
        num_injection_cells: The number of injection cells.
        gamma: The adiabatic index.
        registered_variables: The registered variables.

    Returns:
        The primitive state array with the stellar wind injected.
    """

    source_term = jnp.zeros_like(primitive_state)

    # Total volume of the injection cells, over which the wind mass and energy
    # rates are distributed.
    injection_volume = jnp.sum(
        helper_data.cell_volumes[
            num_ghost_cells : num_injection_cells + num_ghost_cells
        ]
    )

    # Mass injection: a uniform density source rate over the injection cells.
    density_rate = wind_params.wind_mass_loss_rate / injection_volume
    source_term = source_term.at[
        0, num_ghost_cells : num_injection_cells + num_ghost_cells
    ].set(density_rate)
    updated_density = (
        primitive_state[0, num_ghost_cells : num_injection_cells + num_ghost_cells]
        + density_rate * dt
    )

    # When a wind-density tracer is active, tag the injected mass with the same
    # source rate so the tracer follows the wind material.
    if registered_variables.wind_density_active:
        source_term = source_term.at[
            registered_variables.wind_density_index,
            num_ghost_cells : num_injection_cells + num_ghost_cells,
        ].set(density_rate)

    # Energy injection: convert the kinetic luminosity of the wind into a
    # pressure source rate at the freshly injected density.
    energy_rate = (
        0.5 * wind_params.wind_final_velocity**2 * wind_params.wind_mass_loss_rate
        / injection_volume
    )

    pressure_rate = pressure_from_energy(
        energy_rate,
        updated_density,
        primitive_state[1, num_ghost_cells : num_injection_cells + num_ghost_cells],
        gamma,
    )

    source_term = source_term.at[
        2, num_ghost_cells : num_injection_cells + num_ghost_cells
    ].set(pressure_rate)

    primitive_state = primitive_state + source_term * dt

    return primitive_state


def _uses_multi_source_wind(wind_params: WindParams, config: SimulationConfig) -> bool:
    """Whether the 3D wind uses the per-source path (N-body sources, tabulated
    tracks or per-source arrays) instead of the single scalar source at the
    centre of the box. A static property: it depends on the configuration and
    on whether the optional per-source arrays are set (``None`` or not)."""
    return (
        config.nbody_config.nbody
        or config.wind_config.real_wind_params
        or wind_params.wind_mass_loss_rates is not None
    )


def _wind_source_params(
    wind_params: WindParams,
    config: SimulationConfig,
    params: SimulationParams,
):
    """Resolve the per-source injection positions, mass-loss rates and
    terminal velocities of the 3D multi-source wind.

    Positions come from the current N-body state (``config.nbody_config.nbody``)
    when active, so the wind sources track the N-body orbits (the time loop
    advances the N-body state with the hydro step, see
    ``astronomix.time_stepping.time_integration``), else from
    ``wind_params.wind_injection_positions`` (default: one source at the
    origin). Both are in the same box-centred coordinates as the N-body state
    (box centre at the origin; see ``astronomix._modules._nbody._nbody``).

    Rates come from the tabulated stellar-evolution tracks
    (``wind_params.real_params``) interpolated to the current time when
    ``config.wind_config.real_wind_params``, else from the static per-source
    ``wind_mass_loss_rates`` / ``wind_final_velocities`` arrays.

    Args:
        wind_params: The wind parameters (``params.wind_params``).
        config: The simulation configuration.
        params: The simulation parameters (provides the N-body state).

    Returns:
        ``(source_positions, mass_rates, vel_scales)`` of shape
        (n_sources, 3) / (n_sources,) / (n_sources,).
    """
    if config.nbody_config.nbody:
        if config.nbody_config.central_object_only:
            source_positions = jnp.zeros((1, 3))
        else:
            n_bodies = params.nbody_params.masses.size
            source_positions = params.nbody_params.nbody_state.reshape((n_bodies, 7))[:, 1:4]
    elif wind_params.wind_injection_positions is not None:
        source_positions = jnp.asarray(wind_params.wind_injection_positions)
    else:
        source_positions = jnp.zeros((1, 3))

    if config.wind_config.real_wind_params:
        time_value, mass_rates_value, vel_scales_value = wind_params.real_params
        mass_rates, vel_scales = get_current_wind_params(
            mass_rates_value, vel_scales_value, wind_params.current_time, time_value,
        )
    elif wind_params.wind_mass_loss_rates is not None:
        mass_rates = jnp.asarray(wind_params.wind_mass_loss_rates)
        vel_scales = jnp.asarray(wind_params.wind_final_velocities)
    else:
        mass_rates = jnp.atleast_1d(jnp.asarray(wind_params.wind_mass_loss_rate))
        vel_scales = jnp.atleast_1d(jnp.asarray(wind_params.wind_final_velocity))

    return source_positions, mass_rates, vel_scales


def _wind_source_distances(config: SimulationConfig, helper_data: HelperData, source_positions):
    """Distance of every grid cell from every wind source.

    Args:
        config: The simulation configuration.
        helper_data: The helper data (provides ``geometric_centers``).
        source_positions: Per-source positions, shape (n_sources, 3), in
            box-centred coordinates (box centre at the origin).

    Returns:
        Distances, shape (n_sources, nx, ny, nz).
    """
    box_center = jnp.array(
        [config.box_size.x / 2, config.box_size.y / 2, config.box_size.z / 2]
    )
    centered = helper_data.geometric_centers - box_center
    delta = centered[None, ...] - source_positions[:, None, None, None, :]
    return jnp.linalg.norm(delta, axis=-1)


@partial(
    jax.jit,
    static_argnames=["num_injection_cells", "registered_variables", "config"],
)
def _wind_ei3D_source(
    params: SimulationParams,
    conserved_state: STATE_TYPE,
    dt: Float[Array, ""],
    config: SimulationConfig,
    helper_data: HelperData,
    num_injection_cells: int,
    registered_variables: RegisteredVariables,
) -> STATE_TYPE:
    """Build the 3D stellar-wind source term for the conserved state (the stages of every scheme).

    Returns the conserved-state increment for one time step: a tapered spherical
    mass and thermal-energy injection, plus a momentum correction that keeps the
    kinetic energy unchanged as the density grows. With several sources (see
    ``_uses_multi_source_wind``) each source gets its own tapered sphere and the
    increments are summed.

    Args:
        params: The simulation parameters (provides the wind and, when
            active, the N-body parameters).
        conserved_state: The conserved state array.
        dt: The time step.
        config: The simulation configuration.
        helper_data: The helper data.
        num_injection_cells: The number of injection cells.
        registered_variables: The registered variables.

    Returns:
        The conserved-state source-term increment for this time step.
    """
    wind_params = params.wind_params
    if _uses_multi_source_wind(wind_params, config):
        return _wind_ei3D_source_multi(
            params,
            conserved_state,
            dt,
            config,
            helper_data,
            num_injection_cells,
            registered_variables,
        )

    source_term = jnp.zeros_like(conserved_state)

    injection_radius = num_injection_cells * config.grid_spacing
    taper_radius = 1.3 * injection_radius

    # Taper the injection linearly between the injection radius and the taper
    # radius to avoid a sharp cut-off at the injection boundary.
    injection_mask = jnp.where(
        helper_data.r <= injection_radius,
        1.0,
        jnp.where(
            (helper_data.r > injection_radius) & (helper_data.r <= taper_radius),
            (taper_radius - helper_data.r) / (taper_radius - injection_radius),
            0.0,
        ),
    )

    injection_volume = jnp.sum(injection_mask) * config.grid_spacing**3

    # Mass injection.
    density_rate = wind_params.wind_mass_loss_rate / injection_volume

    source_term = source_term.at[registered_variables.density_index].set(
        density_rate * injection_mask * dt
    )

    # Energy injection.
    delta_energy = (
        0.5 * wind_params.wind_final_velocity**2 * wind_params.wind_mass_loss_rate
        / injection_volume * dt
    )

    # We only want to inject thermal, not kinetic, energy. The kinetic energy is
    # 1/2 rho v^2 = 1/2 m^2 / rho (momentum m). Adding mass while holding the
    # momentum fixed would change the kinetic energy, so we rescale the momentum
    # to keep the kinetic energy constant:
    #   1/2 m_old^2 / rho_old = 1/2 m_new^2 / rho_new
    #   -> m_new = m_old sqrt(rho_new / rho_old)
    #   -> dm = m_old (sqrt(1 + drho * dt / rho_old) - 1).
    momentum_source_factor = jnp.sqrt(
        1 + density_rate * dt * injection_mask
        / (conserved_state[registered_variables.density_index])
    ) - 1.0
    # Restrict the momentum correction to within the taper radius. Outside it the
    # factor is already (sqrt(1 + 0) - 1) = 0 up to small numerical error, so
    # this just zeroes that residual.
    momentum_source_factor = jnp.where(
        helper_data.r <= taper_radius, momentum_source_factor, 0.0
    )

    source_term = source_term.at[registered_variables.momentum_index.x].set(
        conserved_state[registered_variables.momentum_index.x] * momentum_source_factor
    )
    source_term = source_term.at[registered_variables.momentum_index.y].set(
        conserved_state[registered_variables.momentum_index.y] * momentum_source_factor
    )
    source_term = source_term.at[registered_variables.momentum_index.z].set(
        conserved_state[registered_variables.momentum_index.z] * momentum_source_factor
    )

    source_term = source_term.at[registered_variables.energy_index].set(
        delta_energy * injection_mask
    )

    return source_term


def _wind_ei3D_source_multi(
    params: SimulationParams,
    conserved_state: STATE_TYPE,
    dt: Float[Array, ""],
    config: SimulationConfig,
    helper_data: HelperData,
    num_injection_cells: int,
    registered_variables: RegisteredVariables,
) -> STATE_TYPE:
    """The 3D stellar-wind source term from several sources (see ``_wind_source_params``).

    The same tapered mass and thermal-energy injection as ``_wind_ei3D_source``,
    one tapered sphere per source, summed over the sources.

    Args:
        params: The simulation parameters (provides the wind and, when
            active, the N-body parameters).
        conserved_state: The conserved state array.
        dt: The time step.
        config: The simulation configuration.
        helper_data: The helper data.
        num_injection_cells: The number of injection cells.
        registered_variables: The registered variables.

    Returns:
        The conserved-state source-term increment for this time step.
    """
    source_positions, mass_rates, vel_scales = _wind_source_params(
        params.wind_params, config, params
    )

    source_term = jnp.zeros_like(conserved_state)

    injection_radius = num_injection_cells * config.grid_spacing
    taper_radius = 1.3 * injection_radius

    # Taper the injection linearly between the injection radius and the taper
    # radius to avoid a sharp cut-off at the injection boundary, per source.
    dist = _wind_source_distances(config, helper_data, source_positions)
    injection_mask = jnp.where(
        dist <= injection_radius,
        1.0,
        jnp.where(
            (dist > injection_radius) & (dist <= taper_radius),
            (taper_radius - dist) / (taper_radius - injection_radius),
            0.0,
        ),
    )  # (n_sources, nx, ny, nz)

    injection_volume = jnp.sum(injection_mask, axis=(1, 2, 3)) * config.grid_spacing**3
    injection_volume_safe = jnp.where(injection_volume > 0, injection_volume, 1.0)

    # Mass injection, summed over sources.
    density_rate_sources = (mass_rates / injection_volume_safe)[:, None, None, None] * injection_mask
    added_density = jnp.sum(density_rate_sources, axis=0) * dt

    source_term = source_term.at[registered_variables.density_index].set(added_density)

    # Energy injection, summed over sources.
    energy_rate_sources = (
        (0.5 * vel_scales**2 * mass_rates / injection_volume_safe)[:, None, None, None]
        * injection_mask
    )
    delta_energy = jnp.sum(energy_rate_sources, axis=0) * dt

    # Only thermal energy is injected: rescale the momentum so that the kinetic
    # energy 1/2 m^2 / rho stays constant as the density grows (see
    # ``_wind_ei3D_source``): dm = m_old (sqrt(1 + drho / rho_old) - 1).
    momentum_source_factor = jnp.sqrt(
        1 + added_density / conserved_state[registered_variables.density_index]
    ) - 1.0
    # Restrict the momentum correction to cells inside some source's taper
    # radius, zeroing the numerical residual elsewhere.
    touched = jnp.any(dist <= taper_radius, axis=0)
    momentum_source_factor = jnp.where(touched, momentum_source_factor, 0.0)

    source_term = source_term.at[registered_variables.momentum_index.x].set(
        conserved_state[registered_variables.momentum_index.x] * momentum_source_factor
    )
    source_term = source_term.at[registered_variables.momentum_index.y].set(
        conserved_state[registered_variables.momentum_index.y] * momentum_source_factor
    )
    source_term = source_term.at[registered_variables.momentum_index.z].set(
        conserved_state[registered_variables.momentum_index.z] * momentum_source_factor
    )

    source_term = source_term.at[registered_variables.energy_index].set(delta_energy)

    return source_term

# -------------------------------------------------------------
# =============== ↑ Wind injection schemes ↑ ==================
# -------------------------------------------------------------
