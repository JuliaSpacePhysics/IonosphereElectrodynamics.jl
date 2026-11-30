"""
    IonosphereElectrodynamics

Standalone, zero-allocation 2D spherical magnetosphere–ionosphere (M–I) coupling solver.
Solves the height-integrated ionospheric potential equation
``\\nabla_h \\cdot (\\boldsymbol{\\Sigma} \\cdot \\nabla_h \\Phi) = J_r^{\\text{outward}}``
on both hemispheres in dipole SMG coordinates and maps potentials, electric fields, and
``\\mathbf{E}\\times\\mathbf{B}_0`` convection velocities along dipole field lines.
"""
module IonosphereElectrodynamics

using Adapt: Adapt
using LinearAlgebra: cross, dot, norm
using MuladdMacro: @muladd
using PrecompileTools: @compile_workload, @setup_workload
using StaticArrays: SMatrix, SVector

include("utils.jl")
include("conductance.jl")
include("dipole.jl")
include("field_models.jl")
include("solver.jl")
include("adjoint.jl")
include("mapping.jl")

export AbstractConductanceModel,
    UniformConductance,
    SolarEUVConductance,
    MoenBrekkeEUVConductance,
    AuroralConductance,
    RobinsonConductance,
    HardyConductance,
    OvationConductance,
    CustomConductance,
    knight_precipitation,
    evaluate_conductance,
    electron_mobility_tensor,
    DipoleFrame,
    build_dipole_frame,
    dipole_B0,
    map_dipole_smg,
    map_dipole_smg_with_jacobian,
    dipole_conductance_tensor,
    dipole_fac_sample_point,
    AbstractIonosphereFieldModel,
    DipoleFieldModel,
    MultipoleFieldModel,
    IGRFFieldModel,
    eval_B0,
    trace_field_line_to_radius,
    map_to_ionosphere,
    map_with_jacobian,
    map_fac_sample_point,
    IonosphereConfig,
    IonosphereSolver,
    solve_ionosphere!,
    solve_ionosphere,
    reset_ionosphere!,
    cross_polar_cap_potential,
    write_ionosphere_diagnostics,
    compute_horizontal_current,
    compute_joule_heating,
    integrated_joule_heating,
    compute_ionosphere_ground_dB,
    IonosphereFieldView,
    ionosphere_field_view,
    eval_ionosphere_E,
    eval_ionosphere_u_exb

@setup_workload begin
    @compile_workload begin
        cfg = IonosphereConfig(
            ;
            n_theta_hem = 9,
            n_phi = 16,
            conductance = AuroralConductance(MoenBrekkeEUVConductance()),
            tol = 1.0e-8,
        )
        sol = IonosphereSolver(cfg; r_iono = 1.0, dipole_moment = (0.0, 0.0, -1.0))
        jr = [sin(sol.theta[i]) * sin(sol.phi[j]) for i in 1:sol.n_theta, j in 1:sol.n_phi]
        _ = solve_ionosphere!(sol, jr)
        phi = solve_ionosphere(sol, jr)
        _ = cross_polar_cap_potential(sol)
        vf = ionosphere_field_view(sol, phi)
        x = SVector(0.0, 0.2, 2.0)
        b0 = dipole_B0(sol.frame, x)
        _ = eval_ionosphere_E(vf, x; B0 = b0)
        _ = eval_ionosphere_u_exb(vf, x, b0)
        _ = electron_mobility_tensor(1.0, 0.5, SVector(0.0, 0.0, 1.0))
    end
end

end # module IonosphereElectrodynamics
