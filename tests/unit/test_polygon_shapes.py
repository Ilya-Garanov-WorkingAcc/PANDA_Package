"""Boundary and surface regressions for revised polygon morphologies."""

import math

import numpy as np
import pytest
from scipy.integrate import quad, trapezoid

from panda_md import SquarePore, TrianglePore
from panda_md.core.errors import UnknownShapeError

TRIANGLE = TrianglePore(side_nm=1.0, length_nm=2.0, layer_width_nm=1.0)
SQUARE = SquarePore(side_nm=1.0, length_nm=4.0, layer_width_nm=1.0)


@pytest.mark.parametrize("theta", [135.0, 134.999])
def test_square_corner_droplet_boundary_is_strict(theta: float) -> None:
    droplet = SQUARE.interface("droplet_w2c1")
    assert droplet.is_feasible(theta=theta, delta=0.0, phi=0.02) == (theta < 135.0)


def test_triangle_corner_droplet_matches_dry_edge_limit() -> None:
    wet = TRIANGLE.interface("droplet_w2c1")
    dry = TRIANGLE.interface("droplet_w2c0")
    assert not wet.is_feasible(theta=120.0, delta=0.025, phi=0.03)
    assert not dry.is_feasible(theta=120.0, delta=0.025, phi=0.03)
    before = wet.surface_terms(theta=119.999, delta=0.025, phi=0.03)
    after = dry.surface_terms(theta=120.001, delta=0.025, phi=0.03)
    assert before.liquid_liquid_area == pytest.approx(after.liquid_liquid_area, rel=1e-4)
    assert before.liquid_solid_area == pytest.approx(after.liquid_solid_area, rel=1e-4)


def test_triangle_capsule_free_area_against_uniform_sphere_samples() -> None:
    theta = 110.0
    side = 1.0 - 2.0 * math.sqrt(3.0) * 0.03
    radius = -side / (2.0 * math.sqrt(3.0) * math.cos(math.radians(theta)))
    z = np.linspace(-radius, radius, 400_000)
    azimuth = np.arange(z.size) * (math.pi * (3.0 - math.sqrt(5.0)))
    y = np.sqrt(np.maximum(0.0, radius**2 - z**2)) * np.cos(azimuth)
    within = (z >= -side / (2.0 * math.sqrt(3.0))) & (z + math.sqrt(3.0) * np.abs(y) <= side / math.sqrt(3.0))
    expected = 4.0 * math.pi * radius**2 * np.mean(within)
    terms = TRIANGLE.interface("capsule_w3c3").surface_terms(theta=theta, delta=0.03, phi=0.55)
    assert terms.liquid_liquid_area == pytest.approx(expected, rel=3e-4)


def test_square_perforation_uses_gas_volume_and_area_of_revolution() -> None:
    model = SQUARE.interface("perforation")
    theta, delta, phi = 115.0, 0.045, 0.75
    half_width = 0.5 - delta
    length = SQUARE.length_nm
    radius = -half_width / math.cos(math.radians(theta))

    def hole_radius(z: float) -> float:
        density = model.profile(np.array([z]), theta=theta, delta=delta, phi=phi)[0]
        return math.sqrt((2.0 * half_width - density) * length / math.pi)

    gas_volume = quad(lambda z: math.pi * hole_radius(z) ** 2, -half_width, half_width)[0]
    area = quad(
        lambda z: 2.0 * math.pi * hole_radius(z) * radius / math.sqrt(radius**2 - z**2),
        -half_width,
        half_width,
    )[0]
    terms = model.surface_terms(theta=theta, delta=delta, phi=phi)
    assert gas_volume == pytest.approx(((2.0 * half_width) ** 2 - phi) * length)
    assert terms.liquid_liquid_area == pytest.approx(area)
    wetted = 8.0 * half_width * length - 2.0 * math.pi * hole_radius(half_width) ** 2
    assert terms.liquid_solid_area == pytest.approx(wetted)


@pytest.mark.parametrize("old_name", ["filament_w0c0_round", "filament_w0c0_straight"])
def test_square_rejects_retired_filament_names(old_name: str) -> None:
    with pytest.raises(UnknownShapeError, match=old_name):
        SQUARE.interface(old_name)


@pytest.mark.parametrize(("name", "corners"), [("filament_w3c1", 2), ("filament_w3c2", 1)])
def test_triangle_filament_area_counts_empty_corners(name: str, corners: int) -> None:
    theta, phi, side = 150.0, 0.75, 0.94
    delta = (1.0 - side) / (2.0 * math.sqrt(3.0))
    theta_prime = math.pi - math.radians(theta)
    arc = 2.0 * (math.pi / 3.0 - theta_prime)
    missing_area = (side**2 - phi) * math.sqrt(3.0) / 4.0
    # Wedge triangle with an opening of 60°, minus a circular segment.
    contact_per_radius = 2.0 * math.sin(arc / 2.0)
    corner_factor = math.sqrt(3.0) * contact_per_radius**2 / 4.0 - (arc - math.sin(arc)) / 2.0
    radius = math.sqrt(missing_area / (corners * corner_factor))
    terms = TRIANGLE.interface(name).surface_terms(theta=theta, delta=delta, phi=phi)
    assert terms.liquid_liquid_area == pytest.approx(corners * radius * arc * TRIANGLE.length_nm)
    wetted = 3.0 * side - 2.0 * corners * radius * contact_per_radius
    assert terms.liquid_solid_area == pytest.approx(wetted * TRIANGLE.length_nm)


@pytest.mark.parametrize("theta", [135.0, 150.0, 175.0, 180.0])
@pytest.mark.parametrize("delta", [0.0, 0.03])
def test_square_dry_corner_filament_volume_and_surfaces(theta: float, delta: float) -> None:
    """Integrate the clipped disk and infer its arc length independently from the area."""
    model = SQUARE.interface("filament_w2c0")
    phi = 0.1
    angle = math.radians(theta)
    supplementary = math.pi - angle
    radius = math.sqrt(phi / (math.pi - 2.0 * supplementary + math.sin(2.0 * supplementary)))
    wall_distance = -radius * math.cos(angle)
    floor = -0.5 + delta
    grid = np.linspace(-0.55, 0.55, 200_001)
    density = model.profile(grid, theta=theta, delta=delta, phi=phi)
    assert model.is_feasible(theta=theta, delta=delta, phi=phi)
    assert trapezoid(density, grid) == pytest.approx(phi, abs=1e-5)
    assert np.all((density >= 0.0) & (density <= 1.0))
    assert np.all(density[(grid < floor) | (grid > -floor)] == 0.0)
    terms = model.surface_terms(theta=theta, delta=delta, phi=phi)
    contact = 4.0 * radius * math.sin(angle)
    # Divergence theorem for the clipped disk: 2A = r P_LV + d P_SL.
    free = (2.0 * phi - wall_distance * contact) / radius
    assert terms.liquid_liquid_area == pytest.approx(free * SQUARE.length_nm)
    assert terms.liquid_solid_area == pytest.approx(contact * SQUARE.length_nm)


@pytest.mark.parametrize("theta", [90.0, 120.0, 134.999])
def test_square_dry_corner_filament_rejects_wet_corner(theta: float) -> None:
    assert not SQUARE.interface("filament_w2c0").is_feasible(theta=theta, delta=0.03, phi=0.1)


def test_square_dry_corner_filament_fits_opposite_wall() -> None:
    model = SQUARE.interface("filament_w2c0")
    angle = math.radians(150.0)
    side = 0.94
    radius_limit = side / (1.0 - math.cos(angle))
    factor = 2.0 * angle - math.pi - math.sin(2.0 * angle)
    phi_limit = factor * radius_limit**2
    assert model.is_feasible(theta=150.0, delta=0.03, phi=phi_limit - 1e-6)
    assert not model.is_feasible(theta=150.0, delta=0.03, phi=phi_limit + 1e-6)
    assert not model.is_feasible(theta=150.0, delta=0.03, phi=0.0)


@pytest.mark.parametrize(
    ("name", "theta", "phi", "energy"),
    [
        ("filament_w3c2", 150.0, 0.45, 7.482170108857664),
        ("filament_w3c1", 150.0, 0.5, 6.91442540739261),
        ("capsule_w3c3", 110.0, 0.1, 1.1105431703397768),
    ],
)
def test_final_triangle_reference_volume_and_energy(name: str, theta: float, phi: float, energy: float) -> None:
    """Scalar reference values from triangle (3).py, with l=4, ly=1 and delta=0.03."""
    pore = TrianglePore(side_nm=1.0, length_nm=4.0, layer_width_nm=1.0)
    model = pore.interface(name)
    grid = np.linspace(*pore.geometry().coordinate_bounds(), 200_001)
    assert model.is_feasible(theta=theta, delta=0.03, phi=phi)
    density = model.profile(grid, theta=theta, delta=0.03, phi=phi)
    assert trapezoid(density, grid) == pytest.approx(phi * math.sqrt(3.0) / 4.0, abs=1e-5)
    assert np.all((density >= 0.0) & (density <= 1.0))
    assert model.capillary_energy(theta=theta, delta=0.03, phi=phi) == pytest.approx(energy, rel=1e-10)


def test_final_triangle_corner_droplet_uses_geometric_radius() -> None:
    pore = TrianglePore(side_nm=1.0, length_nm=4.0, layer_width_nm=1.0)
    model = pore.interface("droplet_w2c1")
    theta, delta, phi = 110.0, 0.03, 0.1
    assert model.is_feasible(theta=theta, delta=delta, phi=phi)
    grid = np.linspace(*pore.geometry().coordinate_bounds(), 200_001)
    density = model.profile(grid, theta=theta, delta=delta, phi=phi)
    assert trapezoid(density, grid) == pytest.approx(phi * math.sqrt(3.0) / 4.0, abs=1e-5)
    radius = 0.4345364515578023  # independent volume quadrature in triangle (3).py
    cosine = -math.cos(math.radians(theta))
    side = 1.0 - 2.0 * math.sqrt(3.0) * delta
    bottom = -side / (2.0 * math.sqrt(3.0))
    count = 400_000
    z_relative = np.linspace(-radius, radius, count)
    azimuth = np.arange(count) * (math.pi * (3.0 - math.sqrt(5.0)))
    center_y = -side / 2.0 + math.sqrt(3.0) * radius * cosine
    y = center_y + np.sqrt(np.maximum(0.0, radius**2 - z_relative**2)) * np.cos(azimuth)
    z = bottom + radius * cosine + z_relative
    within = (z >= bottom) & (z + math.sqrt(3.0) * np.abs(y) <= side / math.sqrt(3.0))
    free_area = 4.0 * math.pi * radius**2 * np.mean(within)
    terms = model.surface_terms(theta=theta, delta=delta, phi=phi)
    assert terms.liquid_liquid_area == pytest.approx(free_area, rel=5e-4)
