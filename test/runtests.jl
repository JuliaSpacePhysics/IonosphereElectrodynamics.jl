using Adapt: Adapt
using Aqua: Aqua
using ChainRulesCore: ChainRulesCore, NoTangent, Tangent, ZeroTangent, frule, rrule
using ExplicitImports: check_no_implicit_imports, check_no_stale_explicit_imports
using ForwardDiff: ForwardDiff
using LinearAlgebra: dot, norm
using IonosphereElectrodynamics
using StaticArrays: SMatrix, SVector
using Test

function _alloc_eval_E(v, x, b)
    eval_ionosphere_E(v, x; B0 = b)
    return @allocated eval_ionosphere_E(v, x; B0 = b)
end

function _alloc_eval_u_exb(v, x, b)
    eval_ionosphere_u_exb(v, x, b)
    return @allocated eval_ionosphere_u_exb(v, x, b)
end

function _alloc_mobility_tensor(sp, sh, b_hat, s0)
    electron_mobility_tensor(sp, sh, b_hat; sigma_0 = s0)
    return @allocated electron_mobility_tensor(sp, sh, b_hat; sigma_0 = s0)
end

function _alloc_bicgstab_transpose(op, ws, tol, max_iter)
    fill!(ws.x, zero(eltype(ws.x)))
    IonosphereElectrodynamics._solve_bicgstab!(op, ws, tol, max_iter, Val(true))
    fill!(ws.x, zero(eltype(ws.x)))
    return @allocated IonosphereElectrodynamics._solve_bicgstab!(
        op, ws, tol, max_iter, Val(true),
    )
end

function _fd_grad(f, x::AbstractVector{Float64}; h::Float64 = 1.0e-6)
    g = similar(x)
    xp = copy(x)
    xm = copy(x)
    for i in eachindex(x)
        hi = x[i] == 0.0 ? h : h * abs(x[i])
        xp[i] = x[i] + hi
        xm[i] = x[i] - hi
        g[i] = (f(xp) - f(xm)) / (2 * hi)
        xp[i] = x[i]
        xm[i] = x[i]
    end
    return g
end

function _fd_jac(f, x::AbstractVector{Float64}; h::Float64 = 1.0e-6)
    y0 = f(x)
    J = Matrix{Float64}(undef, length(y0), length(x))
    xp = copy(x)
    xm = copy(x)
    for j in eachindex(x)
        hj = x[j] == 0.0 ? h : h * abs(x[j])
        xp[j] = x[j] + hj
        xm[j] = x[j] - hj
        J[:, j] .= (f(xp) .- f(xm)) ./ (2 * hj)
        xp[j] = x[j]
        xm[j] = x[j]
    end
    return J
end

struct _AdaptedTestMatrix{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(a::_AdaptedTestMatrix) = size(a.data)
Base.getindex(a::_AdaptedTestMatrix, i::Int, j::Int) = a.data[i, j]

struct _ToAdaptedTestMatrix end
Adapt.adapt_storage(::_ToAdaptedTestMatrix, a::AbstractMatrix) = _AdaptedTestMatrix(Array(a))

@testset "IonosphereElectrodynamics.jl" begin
    @testset "Package Hygiene, Aqua.jl & API Docstrings" begin
        Aqua.test_all(
            IonosphereElectrodynamics;
            ambiguities = true,
            piracies = true,
            stale_deps = true,
            deps_compat = (check_extras = (ignore = [:Test],),),
        )
        @test check_no_implicit_imports(IonosphereElectrodynamics; skip = (Base, Core)) === nothing
        @test check_no_stale_explicit_imports(IonosphereElectrodynamics) === nothing
        for ext_sym in (
                :IonosphereElectrodynamicsAdaptExt,
                :IonosphereElectrodynamicsForwardDiffExt,
                :IonosphereElectrodynamicsChainRulesCoreExt,
            )
            ext = Base.get_extension(IonosphereElectrodynamics, ext_sym)
            @test ext !== nothing
            @test check_no_implicit_imports(ext; skip = (Base, Core)) === nothing
            @test check_no_stale_explicit_imports(ext) === nothing
        end
        docs_meta = Base.Docs.meta(IonosphereElectrodynamics)
        missing_docstrings = [
            s for s in names(IonosphereElectrodynamics) if
                s !== :IonosphereElectrodynamics &&
                !haskey(docs_meta, Base.Docs.Binding(IonosphereElectrodynamics, s))
        ]
        @test isempty(missing_docstrings)
    end

    @testset "Validation & Conductance Models" begin
        @test_throws ArgumentError UniformConductance(0.0, 0.0)
        @test_throws ArgumentError UniformConductance(-1.0, 0.0)
        @test_throws ArgumentError UniformConductance(1.0, Inf)
        @test_throws ArgumentError SolarEUVConductance(; sigma_P_night = 0.0)
        @test_throws ArgumentError SolarEUVConductance(; sun_dir = (0.0, 0.0, 0.0))
        @test SolarEUVConductance().sun_dir == SVector(1.0, 0.0, 0.0)
        @test_throws ArgumentError MoenBrekkeEUVConductance(; f107 = 0.5)
        @test_throws ArgumentError AuroralConductance(UniformConductance(1.0); mode = :invalid)

        @test_throws ArgumentError IonosphereConfig(; n_theta_hem = 4)
        @test_throws ArgumentError IonosphereConfig(; n_phi = 7)
        @test_throws ArgumentError IonosphereConfig(; n_phi = 9)
        @test_throws ArgumentError IonosphereConfig(; low_lat_bc = :invalid)
        @test_throws ArgumentError IonosphereConfig(; particle_bc = :invalid)
        @test_throws ArgumentError IonosphereConfig(; relax_alpha = 0.0)
        @test_throws ArgumentError IonosphereConfig(; couple_every = 0)
        @test_throws ArgumentError IonosphereConfig(; u_max = 0.0)
        @test_throws ArgumentError IonosphereConfig(; r_iono = 2.0, r_ib = 1.0)
        @test_throws ArgumentError IonosphereConfig(; r_fac = 0.8, r_ib = 1.0)

        mb = MoenBrekkeEUVConductance(; f107 = 150.0, sigma_P_night = 3.0, sigma_H_night = 3.0, sun_dir = (1.0, 0.0, 0.0))
        sp_day, sh_day = evaluate_conductance(mb, 0.5 * pi, 0.0, SVector(1.0, 0.0, 0.0), 0.0)
        sp_ngt, sh_ngt = evaluate_conductance(mb, 0.5 * pi, pi, SVector(-1.0, 0.0, 0.0), 0.0)
        @test sp_day > sp_ngt == 3.0
        @test sh_day > sh_ngt == 3.0

        aur = AuroralConductance(mb; sigma_P_max = 15.0, hall_ratio = 1.5, fac_scale = 1.0e-6)
        sp_up, sh_up = evaluate_conductance(aur, 0.5 * pi, pi, SVector(-1.0, 0.0, 0.0), 0.0; jr_outward = 1.0e-6)
        sp_dn, sh_dn = evaluate_conductance(aur, 0.5 * pi, pi, SVector(-1.0, 0.0, 0.0), 0.0; jr_outward = -1.0e-6)
        @test sp_up > sp_dn == 3.0
        @test sh_up > sh_dn == 3.0
    end

    @testset "Tilted Dipole Frame, 2x3 Jacobian & E ⋅ B0 ≡ 0 (Including Pole)" begin
        th_tilt = deg2rad(23.0)
        ph_tilt = deg2rad(35.0)
        b_eq = -3.0e-5
        mom = SVector(-b_eq * sin(th_tilt) * cos(ph_tilt), -b_eq * sin(th_tilt) * sin(ph_tilt), b_eq * cos(th_tilt))
        ctr = SVector(0.5, -0.3, 0.2)

        cfg = IonosphereConfig(; n_theta_hem = 91, n_phi = 180)
        sol = IonosphereSolver(cfg; r_iono = 1.017, dipole_moment = mom, center = ctr)
        @test sol.frame.dipole_sign == -1.0
        @test sol.frame.rot[3, 3] > 0.0

        # Seed smooth potential on both hemispheres
        for j in 1:sol.n_phi, i in 1:sol.n_theta
            sol.phi_pot[i, j] = 5.0e4 * sin(sol.theta[i])^2 * sin(sol.phi[j])
        end
        IonosphereElectrodynamics._compute_gradients!(sol)

        view = ionosphere_field_view(sol)
        r_body = 3.0
        eps_fd = 1.0e-6
        max_ortho = 0.0
        max_jac_err = 0.0

        for ilat in (-70, -50, 50, 70), ilon in 0:45:315
            th = deg2rad(90 - ilat)
            ph = deg2rad(ilon)
            x_sim = ctr + SVector(r_body * sin(th) * cos(ph), r_body * sin(th) * sin(ph), r_body * cos(th))
            b0 = dipole_B0(sol.frame, x_sim)
            e = eval_ionosphere_E(view, x_sim)
            if norm(e) > 1.0e-12
                max_ortho = max(max_ortho, abs(dot(e, b0)) / (norm(e) * norm(b0)))
            end

            x_smg = sol.frame.rot * (x_sim - ctr)
            i_hem, _, _, _, jac = map_dipole_smg_with_jacobian(x_smg, sol.frame.r_iono)
            if i_hem != 0
                for d in 1:3
                    dv = SVector{3, Float64}(d == 1 ? eps_fd : 0.0, d == 2 ? eps_fd : 0.0, d == 3 ? eps_fd : 0.0)
                    _, _, thp, php = map_dipole_smg(x_smg + dv, sol.frame.r_iono)
                    _, _, thm, phm = map_dipole_smg(x_smg - dv, sol.frame.r_iono)
                    dth_num = (thp - thm) / (2 * eps_fd)
                    dph_diff = atan(sin(php - phm), cos(php - phm))
                    dph_num = dph_diff / (2 * eps_fd)
                    max_jac_err = max(max_jac_err, abs(jac[1, d] - dth_num), abs(jac[2, d] - dph_num))
                end
            end
        end
        @test max_ortho < 1.0e-13
        @test max_jac_err < 1.0e-8

        # Exact magnetic pole regularity: nonzero convection E_IB and E ⋅ B0 == 0 right at rho = 0!
        for j in 1:sol.n_phi, i in 1:sol.n_theta
            sol.phi_pot[i, j] = 1.0e4 * sin(sol.theta[i]) * sin(sol.phi[j])
        end
        IonosphereElectrodynamics._compute_gradients!(sol)
        x_pole_N = ctr + r_body * (transpose(sol.frame.rot) * SVector(0.0, 0.0, 1.0))
        e_pole = eval_ionosphere_E(sol, x_pole_N)
        b_pole = dipole_B0(sol.frame, x_pole_N)
        @test norm(e_pole) > 1.0
        @test abs(dot(e_pole, b_pole)) / (norm(e_pole) * norm(b_pole)) < 1.0e-14
    end

    @testset "2nd-Order MMS Convergence (Pedersen, Hall+Dip, SolarEUV+Cowling, N & S)" begin
        r_iono = 1.017
        lat_bnd = 30.0
        th_max = deg2rad(90.0 - lat_bnd)
        phi0 = 4.0e4

        function mms_phi(th, ph)
            a = th <= 0.5 * pi ? th : pi - th
            a >= th_max && return 0.0
            return phi0 * sin(a)^2 * sin(pi * a / th_max) * (cos(ph) + 0.5 * sin(2 * ph))
        end

        function mms_jr(th, ph, cond, dip_sign, s0_par, use_dip)
            eps_d = 1.0e-5
            function flux(th_q, ph_q)
                r_hat = SVector(sin(th_q) * cos(ph_q), sin(th_q) * sin(ph_q), cos(th_q))
                sp, sh = evaluate_conductance(cond, th_q, ph_q, r_hat, 0.0)
                s_tt, s_tp, s_pp = dipole_conductance_tensor(
                    sp, sh, cos(th_q), sin(th_q), dip_sign;
                    sigma_parallel = s0_par, use_dip_angle = use_dip,
                )
                dp_dth = (mms_phi(th_q + eps_d, ph_q) - mms_phi(th_q - eps_d, ph_q)) / (2 * eps_d)
                dp_dph = (mms_phi(th_q, ph_q + eps_d) - mms_phi(th_q, ph_q - eps_d)) / (2 * eps_d)
                f_th = sin(th_q) * s_tt * dp_dth + s_tp * dp_dph
                f_ph = -s_tp * dp_dth + (s_pp / sin(th_q)) * dp_dph
                return (f_th, f_ph)
            end
            ft_p, _ = flux(th + eps_d, ph)
            ft_m, _ = flux(th - eps_d, ph)
            _, fp_p = flux(th, ph + eps_d)
            _, fp_m = flux(th, ph - eps_d)
            return ((ft_p - ft_m) + (fp_p - fp_m)) / (2 * eps_d * r_iono^2 * sin(th))
        end

        for (label, cond, dip_sign) in (
                ("Uniform Pedersen", UniformConductance(5.0, 0.0), -1.0),
                ("Uniform Ped+Hall+Dip", UniformConductance(5.0, 10.0), -1.0),
                ("SolarEUV+Cowling (reversed polarity)", SolarEUVConductance(; sigma_P_day = 8.0, sigma_H_day = 12.0, sigma_P_night = 2.0, sigma_H_night = 1.0, sun_dir = (1.0, 0.0, 0.0)), +1.0),
            )
            errs_N = Float64[]
            errs_S = Float64[]
            for nth_hem in (24, 46, 91)
                np = 2 * (nth_hem - 1)
                cfg = IonosphereConfig(
                    ;
                    n_theta_hem = nth_hem, n_phi = np,
                    lat_boundary_deg = lat_bnd, low_lat_bc = :dirichlet,
                    conductance = cond, use_dip_angle = true,
                    sigma_parallel = 1000.0, neutralize_fac = false,
                    tol = 1.0e-11, max_iter = 2000,
                )
                sol = IonosphereSolver(cfg; r_iono = r_iono, dipole_moment = (0.0, 0.0, dip_sign * 3.0e-5))
                jr = zeros(sol.n_theta, sol.n_phi)
                for j in 1:sol.n_phi
                    ph = sol.phi[j]
                    for i in (sol.i_min_N):(sol.i_max_N)
                        jr[i, j] = mms_jr(sol.theta[i], ph, cond, dip_sign, 1000.0, true)
                    end
                    for i in (sol.i_min_S):(sol.i_max_S)
                        jr[i, j] = mms_jr(sol.theta[i], ph, cond, dip_sign, 1000.0, true)
                    end
                end
                @test solve_ionosphere!(sol, jr)
                eN = 0.0; rN = 0.0
                for j in 1:sol.n_phi, i in (sol.i_min_N):(sol.i_max_N)
                    ex = mms_phi(sol.theta[i], sol.phi[j])
                    eN += (sol.phi_pot[i, j] - ex)^2
                    rN += ex^2
                end
                eS = 0.0; rS = 0.0
                for j in 1:sol.n_phi, i in (sol.i_min_S):(sol.i_max_S)
                    ex = mms_phi(sol.theta[i], sol.phi[j])
                    eS += (sol.phi_pot[i, j] - ex)^2
                    rS += ex^2
                end
                push!(errs_N, sqrt(eN / rN))
                push!(errs_S, sqrt(eS / rS))
            end
            @test log2(errs_N[1] / errs_N[2]) > 1.9
            @test log2(errs_N[2] / errs_N[3]) > 1.9
            @test log2(errs_S[1] / errs_S[2]) > 1.9
            @test log2(errs_S[2] / errs_S[3]) > 1.9
            @test errs_N[3] < 1.0e-3
            @test errs_S[3] < 1.0e-3
        end
    end

    @testset "Exact FLEKS Analytic R1+R2 + Moen-Brekke EUV + Auroral Benchmark (128.2 kV)" begin
        r_planet_si = 6.371e6
        cond = AuroralConductance(
            MoenBrekkeEUVConductance(; f107 = 150.0, sigma_P_night = 3.0, sigma_H_night = 3.0, sun_dir = (1.0, 0.0, 0.0));
            sigma_P_max = 15.0, hall_ratio = 1.5, fac_scale = 1.0e-6, mode = :tanh_sqrt,
        )
        cfg = IonosphereConfig(
            ;
            n_theta_hem = 91, n_phi = 180,
            lat_boundary_deg = 20.0, low_lat_bc = :dirichlet,
            conductance = cond, use_dip_angle = true,
            sigma_parallel = 1000.0, sigma_P_floor = 0.1,
            neutralize_fac = false, n_smooth_fac = 1,
            tol = 1.0e-8, max_iter = 1000,
        )
        sol = IonosphereSolver(cfg; r_iono = 1.017 * r_planet_si, dipole_moment = (0.0, 0.0, -3.0e-5 * r_planet_si^3))

        th_r1 = deg2rad(18.0); th_r2 = deg2rad(24.0); sig = deg2rad(2.5)
        jr = zeros(sol.n_theta, sol.n_phi)
        for i in 1:(sol.n_theta)
            th = sol.theta[i]
            th_hem = th <= 0.5 * pi ? th : (pi - th)
            r1 = exp(-0.5 * ((th_hem - th_r1) / sig)^2)
            r2 = exp(-0.5 * ((th_hem - th_r2) / sig)^2)
            for j in 1:(sol.n_phi)
                jr[i, j] = (1.2e-6 * r1 - 0.6e-6 * r2) * sin(sol.phi[j])
            end
        end

        @test solve_ionosphere!(sol, jr)
        cpcp = cross_polar_cap_potential(sol)
        cpcp_n_kv = cpcp.north * 1.0e-3
        cpcp_s_kv = cpcp.south * 1.0e-3
        @test isapprox(cpcp_n_kv, 128.2; rtol = 0.01)
        @test isapprox(cpcp_s_kv, cpcp_n_kv; rtol = 1.0e-6)

        # Verify GSM Dungey convection signs: Dawn (3pi/2) > 0, Dusk (pi/2) < 0, antisunward ExB (-x) across poles
        i_r1_N = argmin([abs(sol.theta[i] - th_r1) for i in 1:(sol.n_theta_hem)])
        i_r1_S = argmin([abs(sol.theta[i] - (pi - th_r1)) for i in (sol.n_theta_hem):(sol.n_theta)]) + sol.n_theta_hem - 1
        j_dusk = 1 + sol.n_phi ÷ 4
        j_dawn = 1 + 3 * (sol.n_phi ÷ 4)
        @test sol.phi_pot[i_r1_N, j_dawn] > 5.0e4
        @test sol.phi_pot[i_r1_N, j_dusk] < -5.0e4
        @test sol.phi_pot[i_r1_S, j_dawn] > 5.0e4
        @test sol.phi_pot[i_r1_S, j_dusk] < -5.0e4

        # Check Noon (j=1) potential shifts negative from Hall rotation in BOTH hemispheres
        @test sol.phi_pot[i_r1_N, 1] < -1.0e3
        @test sol.phi_pot[i_r1_S, 1] < -1.0e3

        # Antisunward ExB drift at both North and South poles (sun at +x -> antisunward is -x)
        x_pN = SVector(0.0, 0.2 * r_planet_si, 3.0 * r_planet_si)
        x_pS = SVector(0.0, 0.2 * r_planet_si, -3.0 * r_planet_si)
        u_N = eval_ionosphere_u_exb(sol, x_pN, dipole_B0(sol.frame, x_pN); u_max = 1.0e9)
        u_S = eval_ionosphere_u_exb(sol, x_pS, dipole_B0(sol.frame, x_pS); u_max = 1.0e9)
        @test u_N[1] < 0.0
        @test u_S[1] < 0.0

        # Reversed dipole polarity flips ExB direction across poles when FAC is unchanged,
        # and Hall rotation reverses azimuthal sense
        sol_rev = IonosphereSolver(cfg; r_iono = 1.017 * r_planet_si, dipole_moment = (0.0, 0.0, +3.0e-5 * r_planet_si^3))
        @test sol_rev.frame.dipole_sign == 1.0
        @test solve_ionosphere!(sol_rev, jr)
        @test sol_rev.phi_pot[i_r1_N, 1] > 1.0e3
        @test sol_rev.phi_pot[i_r1_S, 1] > 1.0e3
    end

    @testset "Neumann Low-Lat BC, Analytic 3D Corotation (No Boundary Spike) & 0 B Alloc" begin
        for dip_sign in (-1.0, +1.0)
            omega = SVector(0.1, -0.05, 0.25)
            cfg = IonosphereConfig(
                ;
                n_theta_hem = 33, n_phi = 64,
                lat_boundary_deg = 20.0, low_lat_bc = :neumann,
                conductance = UniformConductance(5.0, 2.0),
                omega_corot = omega, u_max = 100.0,
                tol = 1.0e-11, max_iter = 1000,
            )
            sol = IonosphereSolver(cfg; r_iono = 0.8, dipole_moment = (0.0, 0.0, dip_sign * 6.0))
            @test solve_ionosphere!(sol) # Jr == 0 -> pure corotation

            # Verify exact rigid-body Omega x r ALL THE WAY to just inside lat_boundary_deg (70 deg colat!)
            r_ib = 1.6
            max_cor_err = 0.0
            for th_deg in (10.0, 25.0, 45.0, 60.0, 68.0, 112.0, 120.0, 155.0), ph_deg in (15.0, 110.0, 230.0)
                th = deg2rad(th_deg); ph = deg2rad(ph_deg)
                x_sim = SVector(r_ib * sin(th) * cos(ph), r_ib * sin(th) * sin(ph), r_ib * cos(th))
                b0 = dipole_B0(sol.frame, x_sim)
                u_exb = eval_ionosphere_u_exb(sol, x_sim, b0)
                u_exact = SVector(
                    omega[2] * x_sim[3] - omega[3] * x_sim[2],
                    omega[3] * x_sim[1] - omega[1] * x_sim[3],
                    omega[1] * x_sim[2] - omega[2] * x_sim[1],
                )
                max_cor_err = max(max_cor_err, norm(u_exb - u_exact))
                e_cor = eval_ionosphere_E(sol, x_sim; B0 = b0)
                @test abs(dot(e_cor, b0)) / max(norm(e_cor) * norm(b0), 1.0e-30) < 1.0e-14
            end
            @test max_cor_err < 1.0e-13
        end

        # Steady-state 0 B allocation checks
        cfg_a = IonosphereConfig(; n_theta_hem = 25, n_phi = 48, conductance = AuroralConductance(SolarEUVConductance()))
        sol_a = IonosphereSolver(cfg_a; r_iono = 1.0, dipole_moment = (0.0, 0.0, -5.0))
        jr_a = [sin(sol_a.theta[i]) * sin(sol_a.phi[j]) for i in 1:sol_a.n_theta, j in 1:sol_a.n_phi]
        solve_ionosphere!(sol_a, jr_a)
        @test (@allocated solve_ionosphere!(sol_a, jr_a)) == 0

        v_a = ionosphere_field_view(sol_a)
        x_a = SVector(0.5, 0.4, 1.5)
        b_a = dipole_B0(sol_a.frame, x_a)
        eval_ionosphere_E(v_a, x_a; B0 = b_a)
        eval_ionosphere_u_exb(v_a, x_a, b_a)
        @test _alloc_eval_E(v_a, x_a, b_a) == 0
        @test _alloc_eval_u_exb(v_a, x_a, b_a) == 0
    end

    @testset "End-to-End 3D B1 -> J_parallel(r_fac) -> Phi -> (E, u_ExB) Mapping" begin
        r_iono = 0.6
        r_ib = 1.2
        r_fac = 2.0
        dip_mom = (0.0, 0.0, -5.0)
        L0 = 4.5
        dL = 1.8
        A0 = 0.45

        function b1_analytic(x_vec)
            x, y, z = x_vec[1], x_vec[2], x_vec[3]
            rho = hypot(x, y)
            r = hypot(rho, z)
            if r <= 0.35 * r_ib || rho <= 1.0e-8
                return SVector(0.0, 0.0, -0.2)
            end
            sin_th = rho / r
            L = r / (sin_th * sin_th)
            w_r = 0.5 * (1.0 + tanh((r - 0.8 * r_ib) / (0.2 * r_ib)))
            sin_phi = y / rho
            cos_phi = x / rho
            cos_th = z / r
            g_val = -A0 * cos_th * exp(-((L - L0) / dL)^2) * sin_phi * w_r
            b_phi = g_val / rho
            return SVector(-b_phi * sin_phi, b_phi * cos_phi, -0.2)
        end

        function curl_b1(x_vec)
            h = 1.0e-6
            ex = SVector(h, 0.0, 0.0)
            ey = SVector(0.0, h, 0.0)
            ez = SVector(0.0, 0.0, h)
            bx_p = b1_analytic(x_vec + ex); bx_m = b1_analytic(x_vec - ex)
            by_p = b1_analytic(x_vec + ey); by_m = b1_analytic(x_vec - ey)
            bz_p = b1_analytic(x_vec + ez); bz_m = b1_analytic(x_vec - ez)
            dBz_dy = (by_p[3] - by_m[3]) / (2 * h)
            dBy_dz = (bz_p[2] - bz_m[2]) / (2 * h)
            dBx_dz = (bz_p[1] - bz_m[1]) / (2 * h)
            dBz_dx = (bx_p[3] - bx_m[3]) / (2 * h)
            dBy_dx = (bx_p[2] - bx_m[2]) / (2 * h)
            dBx_dy = (by_p[1] - by_m[1]) / (2 * h)
            return SVector(dBz_dy - dBy_dz, dBx_dz - dBz_dx, dBy_dx - dBx_dy)
        end

        cfg5 = IonosphereConfig(;
            r_iono = r_iono, r_ib = r_ib, r_fac = r_fac,
            dipole_moment = dip_mom, n_theta_hem = 46, n_phi = 72,
            conductance = UniformConductance(5.0, 0.0),
            u_max = 100.0, tol = 1.0e-11, max_iter = 1000,
        )
        cfg25 = IonosphereConfig(;
            r_iono = r_iono, r_ib = r_ib, r_fac = r_fac,
            dipole_moment = dip_mom, n_theta_hem = 46, n_phi = 72,
            conductance = UniformConductance(25.0, 0.0),
            u_max = 100.0, tol = 1.0e-11, max_iter = 1000,
        )
        cfg_euv = IonosphereConfig(;
            r_iono = r_iono, r_ib = r_ib, r_fac = r_fac,
            dipole_moment = dip_mom, n_theta_hem = 46, n_phi = 72,
            conductance = SolarEUVConductance(;
                sigma_P_day = 8.0, sigma_H_day = 12.0,
                sigma_P_night = 2.0, sigma_H_night = 1.0,
                sun_dir = (-1.0, 0.0, 0.0),
            ),
            u_max = 100.0, tol = 1.0e-11, max_iter = 1000,
        )

        sol5 = IonosphereSolver(cfg5)
        sol25 = IonosphereSolver(cfg25)
        sol_euv = IonosphereSolver(cfg_euv)

        jr_3d = zeros(sol5.n_theta, sol5.n_phi)
        for j in 1:sol5.n_phi, i in 1:sol5.n_theta
            in_active = (sol5.i_min_N <= i <= sol5.i_max_N) || (sol5.i_min_S <= i <= sol5.i_max_S)
            in_active || continue
            valid, x_fac, _, _, b_iono_mag, br_over_b_iono = dipole_fac_sample_point(
                sol5.frame, sol5.theta[i], sol5.phi[j], r_fac,
            )
            valid || continue
            b_tot = dipole_B0(sol5.frame, x_fac) + b1_analytic(x_fac)
            b_tot_mag = norm(b_tot)
            j_vec = curl_b1(x_fac)
            j_par = dot(j_vec, b_tot) / b_tot_mag
            jr_3d[i, j] = j_par * (b_iono_mag / b_tot_mag) * br_over_b_iono
        end

        @test solve_ionosphere!(sol5, jr_3d)
        @test solve_ionosphere!(sol25, jr_3d)
        @test solve_ionosphere!(sol_euv, jr_3d)

        j_dawn = 1 + sol5.n_phi ÷ 4         # phi = pi/2 (+y Dawn)
        j_dusk = 1 + 3 * (sol5.n_phi ÷ 4)   # phi = 3pi/2 (-y Dusk)
        i_r1_N = argmin([abs(sol5.theta[i] - deg2rad(16.0)) for i in 1:(sol5.n_theta_hem)])
        i_r2_N = argmin([abs(sol5.theta[i] - deg2rad(28.0)) for i in 1:(sol5.n_theta_hem)])

        # Clear R1 (poleward: -down at Dawn, +up at Dusk) & R2 (equatorward: +up at Dawn, -down at Dusk)
        @test sol5.jr_outward[i_r1_N, j_dawn] < -1.0
        @test sol5.jr_outward[i_r1_N, j_dusk] > 1.0
        @test sol5.jr_outward[i_r2_N, j_dawn] > 0.2
        @test sol5.jr_outward[i_r2_N, j_dusk] < -0.2

        # Exact North/South FAC & potential symmetry
        jr_S_mirrored = reverse(sol5.jr_outward[(sol5.n_theta_hem):end, :]; dims = 1)
        @test isapprox(sol5.jr_outward[1:(sol5.n_theta_hem), :], jr_S_mirrored; rtol = 1.0e-8)
        @test sol5.phi_solved[i_r1_N, j_dawn] > 0.0
        @test sol5.phi_solved[i_r1_N, j_dusk] < 0.0

        # 1 / Sigma_P CPCP scaling & Hall phase shift
        cp5 = cross_polar_cap_potential(sol5)
        cp25 = cross_polar_cap_potential(sol25)
        @test cp5.north > 0.0
        @test isapprox(cp5.south, cp5.north; rtol = 1.0e-6)
        @test isapprox(cp5.north / cp25.north, 5.0; rtol = 1.0e-6)
        @test maximum(abs, sol_euv.phi_solved .- sol5.phi_solved) > 1.0e-4

        # Map back to 3D inner boundary r_ib: antisunward (+x) ExB at poles and E . B0 == 0
        for sol_test in (sol5, sol_euv)
            x_pole_N = SVector(0.0, 0.1 * r_ib, 0.99 * r_ib)
            x_pole_S = SVector(0.0, 0.1 * r_ib, -0.99 * r_ib)
            u_pN = eval_ionosphere_u_exb(sol_test, x_pole_N, dipole_B0(sol_test.frame, x_pole_N))
            u_pS = eval_ionosphere_u_exb(sol_test, x_pole_S, dipole_B0(sol_test.frame, x_pole_S))
            @test u_pN[1] > 0.0
            @test u_pS[1] > 0.0

            max_ortho_3d = 0.0
            for th_deg in (12.0, 22.0, 35.0, 145.0, 158.0, 168.0), ph_deg in (20.0, 90.0, 210.0, 300.0)
                th = deg2rad(th_deg); ph = deg2rad(ph_deg)
                x_ib = SVector(r_ib * sin(th) * cos(ph), r_ib * sin(th) * sin(ph), r_ib * cos(th))
                b0 = dipole_B0(sol_test.frame, x_ib)
                e_ib = eval_ionosphere_E(sol_test, x_ib; B0 = b0)
                if norm(e_ib) > 1.0e-12
                    max_ortho_3d = max(max_ortho_3d, abs(dot(e_ib, b0)) / (norm(e_ib) * norm(b0)))
                end
            end
            @test max_ortho_3d < 1.0e-13
        end
    end

    @testset "Electron Mobility Tensor" begin
        b_z = SVector(0.0, 0.0, 1.0)
        M = electron_mobility_tensor(2.0, 3.0, b_z; sigma_0 = 5.0)
        @test M ≈ SMatrix{3, 3, Float64}(
            2.0, 3.0, 0.0,
            -3.0, 2.0, 0.0,
            0.0, 0.0, 5.0,
        )
        @test M * b_z ≈ 5.0 * b_z
        @test _alloc_mobility_tensor(2.0, 3.0, b_z, 5.0) == 0
    end

    @testset "Type Stability (@inferred), Float32, Wavefront Edge Grids & 0 B Allocs" begin
        m_unif = UniformConductance(5.0, 2.0)
        m_euv = SolarEUVConductance()
        m_mb = MoenBrekkeEUVConductance()
        m_aur = AuroralConductance(m_mb)
        m_cust = CustomConductance((th, ph, t) -> (5.0, 1.0))
        r_hat = SVector(0.6, 0.0, 0.8)
        b_hat = SVector(0.0, 0.0, 1.0)
        frame = build_dipole_frame((0.0, 0.0, -5.0); r_iono = 1.0)
        x_sim = SVector(0.5, 0.4, 1.5)
        x_smg = frame.rot * (x_sim - frame.center)
        b0 = dipole_B0(frame, x_sim)

        @test (@inferred evaluate_conductance(m_unif, 0.5, 0.5, r_hat, 0.0)) isa Tuple{Float64, Float64}
        @test (@inferred evaluate_conductance(m_euv, 0.5, 0.5, r_hat, 0.0)) isa Tuple{Float64, Float64}
        @test (@inferred evaluate_conductance(m_mb, 0.5, 0.5, r_hat, 0.0)) isa Tuple{Float64, Float64}
        @test (@inferred evaluate_conductance(m_aur, 0.5, 0.5, r_hat, 0.0; jr_outward = 1.0e-6)) isa Tuple{Float64, Float64}
        @test (@inferred evaluate_conductance(m_cust, 0.5, 0.5, r_hat, 0.0)) isa Tuple{Float64, Float64}
        @test (@inferred electron_mobility_tensor(2.0, 3.0, b_hat)) isa SMatrix{3, 3, Float64, 9}
        @test (@inferred dipole_B0(frame, x_sim)) isa SVector{3, Float64}
        @test (@inferred map_dipole_smg(x_smg, 1.0)) isa Tuple{Int, SVector{3, Float64}, Float64, Float64}
        @test (@inferred map_dipole_smg_with_jacobian(x_smg, 1.0)) isa Tuple{Int, SVector{3, Float64}, Float64, Float64, SMatrix{2, 3, Float64, 6}}
        @test (@inferred dipole_conductance_tensor(5.0, 2.0, 0.8, 0.6, -1.0)) isa Tuple{Float64, Float64, Float64}
        @test (@inferred dipole_fac_sample_point(frame, 0.4, 1.0, 2.0)) isa Tuple{Bool, SVector{3, Float64}, SVector{3, Float64}, SVector{3, Float64}, Float64, Float64}

        # Float32 end-to-end stability and 0 B steady-state allocation
        cfg32 = IonosphereConfig(
            ;
            n_theta_hem = 17, n_phi = 32,
            conductance = AuroralConductance(SolarEUVConductance(; FT = Float32); FT = Float32),
            FT = Float32,
        )
        sol32 = IonosphereSolver(cfg32; r_iono = 1.0f0, dipole_moment = (0.0f0, 0.0f0, -3.0f-5))
        jr32 = [1.0f-6 * sin(sol32.theta[i])^2 * sin(sol32.phi[j]) for i in 1:sol32.n_theta, j in 1:sol32.n_phi]
        @test (@inferred solve_ionosphere!(sol32, jr32))
        @test (@allocated solve_ionosphere!(sol32, jr32)) == 0
        vf32 = @inferred ionosphere_field_view(sol32)
        x32 = SVector(0.5f0, 0.4f0, 1.5f0)
        b32 = @inferred dipole_B0(sol32.frame, x32)
        @test (@inferred eval_ionosphere_E(vf32, x32; B0 = b32)) isa SVector{3, Float32}
        @test (@inferred eval_ionosphere_u_exb(vf32, x32, b32)) isa SVector{3, Float32}
        @test _alloc_eval_E(vf32, x32, b32) == 0
        @test _alloc_eval_u_exb(vf32, x32, b32) == 0

        # Additional 0 B steady-state solve paths (Dirichlet + smooth + relax, Neumann)
        for (bc, nsm, rlx) in ((:dirichlet, 2, 0.5), (:neumann, 1, 0.8))
            cfg_z = IonosphereConfig(
                ;
                n_theta_hem = 21, n_phi = 36,
                low_lat_bc = bc, n_smooth_fac = nsm, relax_alpha = rlx,
                conductance = AuroralConductance(MoenBrekkeEUVConductance()),
            )
            sol_z = IonosphereSolver(cfg_z; r_iono = 1.0, dipole_moment = (0.0, 0.0, -5.0))
            jr_z = [1.0e-6 * sin(sol_z.theta[i])^2 * sin(sol_z.phi[j]) for i in 1:sol_z.n_theta, j in 1:sol_z.n_phi]
            @test solve_ionosphere!(sol_z, jr_z)
            @test (@allocated solve_ionosphere!(sol_z, jr_z)) == 0
        end

        # Wavefront edge-case grid sizes: n_th = 1, n_th = 2, n_phi = 10, n_th > n_ph
        for (nth_hem, np, lat_b, bc) in (
                (5, 8, 65.0, :dirichlet),   # n_th == 1
                (5, 10, 40.0, :dirichlet),  # n_th == 2, n_phi == 10
                (5, 10, 40.0, :neumann),    # n_th == 2, Neumann
                (15, 8, 20.0, :dirichlet),  # n_th > n_ph
                (15, 8, 20.0, :neumann),    # n_th > n_ph, Neumann
            )
            cfg_e = IonosphereConfig(
                ;
                n_theta_hem = nth_hem, n_phi = np, lat_boundary_deg = lat_b,
                low_lat_bc = bc, conductance = UniformConductance(5.0, 2.0),
                tol = 1.0e-10, max_iter = 500,
            )
            sol_e = IonosphereSolver(cfg_e; r_iono = 1.0, dipole_moment = (0.0, 0.0, -5.0))
            jr_e = [1.0e-6 * sin(sol_e.theta[i]) * sin(sol_e.phi[j]) for i in 1:sol_e.n_theta, j in 1:sol_e.n_phi]
            @test solve_ionosphere!(sol_e, jr_e)
            @test (@allocated solve_ionosphere!(sol_e, jr_e)) == 0
            cp_e = @inferred cross_polar_cap_potential(sol_e)
            @test isapprox(cp_e.north, cp_e.south; rtol = 1.0e-6)
        end
    end

    @testset "Reset & Diagnostics Output" begin
        cfg = IonosphereConfig(; n_theta_hem = 9, n_phi = 16)
        sol = IonosphereSolver(cfg; r_iono = 1.0, dipole_moment = (0.0, 0.0, -5.0))
        jr = [1.0e-6 * sin(sol.theta[i]) * sin(sol.phi[j]) for i in 1:sol.n_theta, j in 1:sol.n_phi]
        @test solve_ionosphere!(sol, jr)
        @test sol.has_prev_solution

        mktempdir() do dir
            diag_path = joinpath(dir, "iono_diag.dat")
            ret = write_ionosphere_diagnostics(diag_path, sol; time = 1.5, cycle = 3)
            @test ret == diag_path
            @test isfile(diag_path)
            lines = readlines(diag_path)
            @test startswith(lines[1], "# Ionosphere Diagnostics")
            @test occursin("cycle = 3", lines[2])
            @test length(lines) == 4 + sol.n_theta * sol.n_phi
        end

        @test reset_ionosphere!(sol) === nothing
        @test !sol.has_prev_solution
        @test iszero(sol.jr_outward)
        @test iszero(sol.phi_solved)
        @test iszero(sol.phi_pot)
        @test sol.cpcp_north == 0.0
        @test sol.cpcp_south == 0.0
        @test sol.last_iters_north == 0
        @test sol.last_iters_south == 0
    end

    @testset "Generic Numeric Types (BigFloat, Float16, Auto-Inferred FT & Mixed Inputs)" begin
        # Auto-inferred FT in constructors
        @test UniformConductance(5.0f0) isa UniformConductance{Float32}
        @test UniformConductance(5.0f0, 2.0f0) isa UniformConductance{Float32}
        @test UniformConductance(5, 2) isa UniformConductance{Float64}
        @test SolarEUVConductance(; sigma_P_day = 8.0f0) isa SolarEUVConductance{Float32}
        @test MoenBrekkeEUVConductance(; f107 = 150.0f0) isa MoenBrekkeEUVConductance{Float32}
        @test AuroralConductance(SolarEUVConductance(; FT = Float32)) isa
            AuroralConductance{Float32, SolarEUVConductance{Float32}}
        @test build_dipole_frame((0.0f0, 0.0f0, -3.0f-5)) isa DipoleFrame{Float32}
        @test IonosphereConfig(; tol = 1.0f-5) isa IonosphereConfig{Float32}
        @test IonosphereConfig(; conductance = SolarEUVConductance(; FT = Float32)) isa
            IonosphereConfig{Float32}

        # Mixed-type & AbstractVector / NTuple inputs
        frame64 = build_dipole_frame((0.0, 0.0, -3.0e-5); r_iono = 1.017)
        @test isbits(frame64)
        b_vec = @inferred dipole_B0(frame64, [0.5, 0.4, 1.5])
        b_tup = @inferred dipole_B0(frame64, (0.5f0, 0.4f0, 1.5f0))
        b_sv = dipole_B0(frame64, SVector(0.5, 0.4, 1.5))
        @test b_vec ≈ b_sv
        @test b_tup ≈ b_sv rtol = 1.0e-6

        M_vec = electron_mobility_tensor(2.0f0, 3.0, [0.0, 0.0, 1.0]; sigma_0 = 5)
        @test M_vec isa SMatrix{3, 3, Float64, 9}
        @test M_vec * SVector(0.0, 0.0, 1.0) ≈ SVector(0.0, 0.0, 5.0)

        # Adapt.adapt round-trip preserves isbits fields
        cfg_adp = IonosphereConfig(; n_theta_hem = 9, n_phi = 16, FT = Float32)
        sol_adp = IonosphereSolver(cfg_adp; r_iono = 1.0f0, dipole_moment = (0.0f0, 0.0f0, -5.0f0))
        jr_adp = [1.0f-6 * sin(sol_adp.theta[i]) * sin(sol_adp.phi[j]) for i in 1:sol_adp.n_theta, j in 1:sol_adp.n_phi]
        @test solve_ionosphere!(sol_adp, jr_adp)
        vf_orig = ionosphere_field_view(sol_adp)
        vf_wrapped = Adapt.adapt(_ToAdaptedTestMatrix(), vf_orig)
        @test vf_wrapped isa IonosphereFieldView{Float32, _AdaptedTestMatrix{Float32}}
        @test vf_wrapped.dphi_dtheta isa _AdaptedTestMatrix{Float32}
        @test vf_wrapped.dphi_dphi isa _AdaptedTestMatrix{Float32}
        @test vf_wrapped.dphi_dtheta.data == vf_orig.dphi_dtheta
        @test vf_wrapped.dphi_dphi.data == vf_orig.dphi_dphi
        @test isbits(vf_wrapped.frame)
        vf_adp = Adapt.adapt(Array, vf_wrapped)
        @test vf_adp isa IonosphereFieldView{Float32, Matrix{Float32}}
        @test vf_adp.dphi_dtheta == vf_orig.dphi_dtheta
        @test vf_adp.dphi_dphi == vf_orig.dphi_dphi
        @test isbits(vf_adp.frame)

        # BigFloat end-to-end high-precision test
        cond_bf = AuroralConductance(
            MoenBrekkeEUVConductance(; f107 = BigFloat(150), sun_dir = (BigFloat(1), BigFloat(0), BigFloat(0)));
            sigma_P_max = BigFloat(15), hall_ratio = BigFloat(1.5), fac_scale = BigFloat(1.0e-6),
        )
        cfg_bf = IonosphereConfig(
            ;
            n_theta_hem = 7, n_phi = 12, conductance = cond_bf,
            tol = BigFloat(1.0e-25), max_iter = 500,
        )
        sol_bf = IonosphereSolver(cfg_bf; r_iono = BigFloat(1.017), dipole_moment = (BigFloat(0), BigFloat(0), BigFloat(-5)))
        @test sol_bf isa IonosphereSolver{BigFloat}
        jr_bf = [BigFloat(1.0e-6) * sin(sol_bf.theta[i]) * sin(sol_bf.phi[j]) for i in 1:sol_bf.n_theta, j in 1:sol_bf.n_phi]
        @test solve_ionosphere!(sol_bf, jr_bf)
        @test sol_bf.last_resid_north < BigFloat(1.0e-24)
        x_bf = SVector(BigFloat(0.6), BigFloat(0.4), BigFloat(2.0))
        b_bf = dipole_B0(sol_bf.frame, x_bf)
        e_bf = eval_ionosphere_E(sol_bf, x_bf; B0 = b_bf)
        u_bf = eval_ionosphere_u_exb(sol_bf, x_bf, b_bf)
        @test e_bf isa SVector{3, BigFloat}
        @test u_bf isa SVector{3, BigFloat}
        @test abs(dot(e_bf, b_bf)) / (norm(e_bf) * norm(b_bf)) < BigFloat(1.0e-60)

        # Float16 smoke test (no underflow / NaN in tiny tolerances)
        cfg16 = IonosphereConfig(
            ;
            n_theta_hem = 7, n_phi = 12,
            conductance = UniformConductance(Float16(5.0), Float16(1.0)),
            tol = Float16(1.0e-2), max_iter = 200, FT = Float16,
        )
        sol16 = IonosphereSolver(cfg16; r_iono = Float16(1.0), dipole_moment = (Float16(0), Float16(0), Float16(-5)))
        jr16 = [Float16(0.1) * sin(sol16.theta[i]) * sin(sol16.phi[j]) for i in 1:sol16.n_theta, j in 1:sol16.n_phi]
        @test solve_ionosphere!(sol16, jr16)
        @test all(isfinite, sol16.phi_pot)
        x16 = SVector(Float16(0.5), Float16(0.4), Float16(1.5))
        b16 = dipole_B0(sol16.frame, x16)
        @test all(isfinite, eval_ionosphere_E(sol16, x16; B0 = b16))
        @test all(isfinite, eval_ionosphere_u_exb(sol16, x16, b16))
    end

    @testset "ForwardDiff AD: Pointwise Conductance, Dipole & 3D Field Evaluation" begin
        # 1. Conductance models (including nightside sigma_H_night == 0 NaN check)
        r_day = [0.6, 0.2, sqrt(1.0 - 0.4)]
        r_ngt = [-0.6, 0.2, sqrt(1.0 - 0.4)]

        f_unif(p) = collect(evaluate_conductance(UniformConductance(p[1], p[2]), 0.5, 0.3, r_day, 0.0))
        @test ForwardDiff.jacobian(f_unif, [5.0, 2.0]) ≈ [1.0 0.0; 0.0 1.0]

        f_euv_day(p) = collect(
            evaluate_conductance(
                SolarEUVConductance(; sigma_P_day = p[1], sigma_H_day = p[2], sigma_P_night = p[3], sigma_H_night = p[4], exponent = p[5], sun_dir = (1.0, 0.0, 0.0)),
                0.5, 0.3, r_day, 0.0,
            ),
        )
        p_euv = [8.0, 12.0, 2.0, 0.5, 0.6]
        @test ForwardDiff.jacobian(f_euv_day, p_euv) ≈ _fd_jac(f_euv_day, p_euv) rtol = 1.0e-7

        # Nightside with sigma_H_night == 0 must produce finite (zero) derivatives, no NaN
        f_euv_ngt(p) = collect(
            evaluate_conductance(
                SolarEUVConductance(; sigma_P_day = p[1], sigma_H_day = p[2], sigma_P_night = p[3], sigma_H_night = 0.0, sun_dir = (1.0, 0.0, 0.0)),
                0.5, 0.3, r_ngt, 0.0,
            ),
        )
        J_ngt = ForwardDiff.jacobian(f_euv_ngt, [8.0, 12.0, 2.0])
        @test all(isfinite, J_ngt)
        @test J_ngt ≈ [0.0 0.0 1.0; 0.0 0.0 0.0]

        f_mb(p) = collect(
            evaluate_conductance(
                MoenBrekkeEUVConductance(; f107 = p[1], sigma_P_night = p[2], sigma_H_night = p[3], sun_dir = (1.0, 0.0, 0.0)),
                0.5, 0.3, SVector(p[4], p[5], sqrt(1.0 - p[4]^2 - p[5]^2)), 0.0,
            ),
        )
        p_mb = [150.0, 3.0, 2.0, 0.6, 0.2]
        @test ForwardDiff.jacobian(f_mb, p_mb) ≈ _fd_jac(f_mb, p_mb) rtol = 1.0e-7

        for mode in (:tanh_sqrt, :saturating)
            f_aur(p) = collect(
                evaluate_conductance(
                    AuroralConductance(
                        MoenBrekkeEUVConductance(; f107 = p[1], sun_dir = (1.0, 0.0, 0.0));
                        sigma_P_max = p[2], hall_ratio = p[3], fac_scale = p[4], mode = mode,
                    ),
                    0.5, 0.3, r_day, 0.0; jr_outward = p[5],
                ),
            )
            p_aur = [140.0, 15.0, 1.5, 1.0e-6, 1.3e-6]
            @test ForwardDiff.jacobian(f_aur, p_aur) ≈ _fd_jac(f_aur, p_aur) rtol = 1.0e-7
        end

        f_cust(p) = collect(
            evaluate_conductance(
                CustomConductance((th, ph, t) -> (3.0 + p[1] * sin(th) + t, 1.0 + p[2] * cos(ph))),
                p[3], p[4], r_day, p[5],
            ),
        )
        p_cust = [2.0, 1.5, 0.7, 1.1, 0.4]
        @test ForwardDiff.jacobian(f_cust, p_cust) ≈ _fd_jac(f_cust, p_cust) rtol = 1.0e-7

        # 2. Electron mobility tensor
        f_mob(p) = vec(electron_mobility_tensor(p[1], p[2], p[4:6]; sigma_0 = p[3]))
        p_mob = [2.0, 3.0, 10.0, 0.2, -0.3, sqrt(1.0 - 0.13)]
        @test ForwardDiff.jacobian(f_mob, p_mob) ≈ _fd_jac(f_mob, p_mob) rtol = 1.0e-7

        # 3. DipoleFrame & dipole_B0 (including center softening: zero NaN)
        f_b0(p) = collect(dipole_B0(build_dipole_frame(p[1:3]; center = p[4:6], r_iono = 1.0), p[7:9]))
        p_b0 = [0.2, -0.3, -3.0, 0.1, -0.2, 0.05, 1.2, 0.8, 2.0]
        @test ForwardDiff.jacobian(f_b0, p_b0) ≈ _fd_jac(f_b0, p_b0) rtol = 1.0e-7
        frame_c = build_dipole_frame((0.0, 0.0, -3.0); center = (0.1, -0.2, 0.05))
        J_center = ForwardDiff.jacobian(x -> collect(dipole_B0(frame_c, x)), [0.1, -0.2, 0.05])
        @test all(isfinite, J_center)

        # 4. map_dipole_smg & map_dipole_smg_with_jacobian (including y = 0, x > 0 and pole)
        for x0 in ([1.2, 0.8, 2.0], [1.5, 0.0, 2.0], [-1.2, 0.5, -2.1])
            _, _, _, _, jac_exact = map_dipole_smg_with_jacobian(SVector{3}(x0), 1.017)
            jac_ad = ForwardDiff.jacobian(x -> collect(map_dipole_smg(x, 1.017)[3:4]), x0)
            @test jac_ad ≈ Matrix(jac_exact) atol = 1.0e-12 rtol = 1.0e-12
        end
        # Regression check specifically for atan(-0.0) derivative preservation at y = 0, x > 0
        g_phi_y0 = ForwardDiff.gradient(x -> map_dipole_smg(x, 1.0)[4], [1.5, 0.0, 2.0])
        @test g_phi_y0 ≈ [0.0, 1.0 / 1.5, 0.0] atol = 1.0e-14
        # Pole must not produce NaN in map_dipole_smg_with_jacobian
        J_map_pole = ForwardDiff.jacobian(
            x -> collect(map_dipole_smg_with_jacobian(x, 1.0)[2]), [0.0, 0.0, 2.5],
        )
        @test all(isfinite, J_map_pole)

        # 5. dipole_conductance_tensor
        for (use_dip, s_par) in ((true, nothing), (true, 1000.0), (false, nothing))
            f_dct(p) = collect(
                dipole_conductance_tensor(
                    p[1], p[2], cos(p[3]), sin(p[3]), -1.0;
                    sigma_parallel = s_par, use_dip_angle = use_dip,
                ),
            )
            p_dct = [5.0, 10.0, 0.45]
            @test ForwardDiff.jacobian(f_dct, p_dct) ≈ _fd_jac(f_dct, p_dct) rtol = 1.0e-7
        end

        # 6. dipole_fac_sample_point (off-pole and exact north pole)
        f_fac(p) = let (_, xf, xi, rh, bm, br) = dipole_fac_sample_point(frame_c, p[1], p[2], p[3])
            vcat(collect(xf), collect(xi), collect(rh), bm, br)
        end
        p_fac = [0.35, 1.1, 2.5]
        @test ForwardDiff.jacobian(f_fac, p_fac) ≈ _fd_jac(f_fac, p_fac) rtol = 1.0e-7
        J_fac_pole = ForwardDiff.jacobian(f_fac, [0.0, 1.1, 2.5])
        @test all(isfinite, J_fac_pole)

        # 7. eval_ionosphere_E & eval_ionosphere_u_exb (off-pole, on-pole, capped, and u == 0)
        cfg_m = IonosphereConfig(
            ;
            n_theta_hem = 25, n_phi = 48,
            conductance = UniformConductance(5.0, 2.0),
            omega_corot = (0.05, -0.02, 0.1), u_max = 100.0,
        )
        sol_m = IonosphereSolver(cfg_m; r_iono = 1.0, dipole_moment = (0.0, 0.0, -5.0))
        jr_m = [1.0e-3 * sin(sol_m.theta[i])^2 * sin(sol_m.phi[j]) for i in 1:sol_m.n_theta, j in 1:sol_m.n_phi]
        @test solve_ionosphere!(sol_m, jr_m)
        vf_m = ionosphere_field_view(sol_m)

        f_E(x) = collect(eval_ionosphere_E(vf_m, x; B0 = dipole_B0(vf_m.frame, x)))
        f_u(x) = collect(eval_ionosphere_u_exb(vf_m, x, dipole_B0(vf_m.frame, x)))
        f_u_cap(p) = collect(eval_ionosphere_u_exb(vf_m, p[1:3], dipole_B0(vf_m.frame, p[1:3]); u_max = p[4]))

        x_off = [0.7, 0.5, 2.1]
        @test ForwardDiff.jacobian(f_E, x_off) ≈ _fd_jac(f_E, x_off) rtol = 1.0e-6
        @test ForwardDiff.jacobian(f_u, x_off) ≈ _fd_jac(f_u, x_off) rtol = 1.0e-6
        u_mag = norm(eval_ionosphere_u_exb(vf_m, x_off, dipole_B0(vf_m.frame, x_off)))
        p_cap = vcat(x_off, 0.5 * u_mag)
        @test ForwardDiff.jacobian(f_u_cap, p_cap) ≈ _fd_jac(f_u_cap, p_cap) rtol = 1.0e-6

        # Exact pole: finite derivatives, zero NaN
        J_E_pole = ForwardDiff.jacobian(f_E, [0.0, 0.0, 2.5])
        J_u_pole = ForwardDiff.jacobian(f_u, [0.0, 0.0, 2.5])
        @test all(isfinite, J_E_pole)
        @test all(isfinite, J_u_pole)

        # Zero velocity (Jr = 0, omega_corot = 0): zero NaN in eval_ionosphere_u_exb
        cfg_zero = IonosphereConfig(; n_theta_hem = 9, n_phi = 16, u_max = 1.0)
        sol_zero = IonosphereSolver(cfg_zero; r_iono = 1.0, dipole_moment = (0.0, 0.0, -5.0))
        vf_zero = ionosphere_field_view(sol_zero)
        J_u_zero = ForwardDiff.jacobian(
            x -> collect(eval_ionosphere_u_exb(vf_zero, x, dipole_B0(vf_zero.frame, x); u_max = 1.0)),
            x_off,
        )
        @test all(isfinite, J_u_zero)
        @test iszero(J_u_zero)
    end

    @testset "Exact Transpose Operator A^T, ILU(0)^T & 0 B Adjoint Solve" begin
        for (nth_hem, np, lat_b, bc, cond) in (
                (9, 16, 20.0, :dirichlet, UniformConductance(5.0, 8.0)),
                (9, 16, 20.0, :neumann, SolarEUVConductance(; sun_dir = (1.0, 0.0, 0.0))),
                (5, 8, 65.0, :dirichlet, UniformConductance(5.0, 2.0)),  # n_th == 1
                (5, 10, 40.0, :neumann, UniformConductance(5.0, 2.0)),   # n_th == 2
                (13, 8, 20.0, :neumann, AuroralConductance(MoenBrekkeEUVConductance())), # n_th > n_ph
            )
            cfg = IonosphereConfig(
                ;
                n_theta_hem = nth_hem, n_phi = np, lat_boundary_deg = lat_b,
                low_lat_bc = bc, conductance = cond, tol = 1.0e-12, max_iter = 1000,
            )
            sol = IonosphereSolver(cfg; r_iono = 1.0, dipole_moment = (0.0, 0.0, -5.0))
            jr = [1.0e-6 * sin(sol.theta[i]) * sin(sol.phi[j]) for i in 1:sol.n_theta, j in 1:sol.n_phi]
            @test solve_ionosphere!(sol, jr)

            for (op, ws) in ((sol.op_N, sol.ws_N), (sol.op_S, sol.ws_S))
                n = length(ws.rhs)
                u = [sin(0.37 * k) + 0.5 * cos(1.13 * k) for k in 1:n]
                v = [cos(0.71 * k) - 0.3 * sin(0.29 * k) for k in 1:n]
                Au = similar(u)
                ATv = similar(v)
                Minv_u = similar(u)
                MinvT_v = similar(v)
                IonosphereElectrodynamics._matvec!(Au, u, op)
                IonosphereElectrodynamics._matvec_transpose!(ATv, v, op)
                @test isapprox(dot(v, Au), dot(ATv, u); rtol = 1.0e-13, atol = 1.0e-13)

                IonosphereElectrodynamics._apply_ilu0!(Minv_u, u, op)
                IonosphereElectrodynamics._apply_ilu0_transpose!(MinvT_v, v, op)
                @test isapprox(dot(v, Minv_u), dot(MinvT_v, u); rtol = 1.0e-13, atol = 1.0e-13)

                # Verify 0 B steady-state allocation in transpose BiCGSTAB solve
                copyto!(ws.rhs, v)
                @test _alloc_bicgstab_transpose(op, ws, sol.config.tol, sol.config.max_iter) == 0
                IonosphereElectrodynamics._matvec_transpose!(ATv, ws.x, op)
                @test norm(ATv - v) / norm(v) < 1.0e-11
            end
        end
    end

    @testset "2D PDE Solver AD: ForwardDiff (Implicit JVP, Warm-Start, Jr=0, Hessians) & ChainRulesCore (rrule/frule)" begin
        # Grid small enough for fast FD verification, large enough to exercise full wavefronts
        nth_hem, np = 9, 16
        base_cfg = IonosphereConfig(; n_theta_hem = nth_hem, n_phi = np, tol = 1.0e-12, max_iter = 1000)
        base_sol = IonosphereSolver(base_cfg; r_iono = 1.017, dipole_moment = (0.0, 0.0, -5.0))
        m1 = [1.0e-6 * sin(base_sol.theta[i])^2 * sin(base_sol.phi[j]) for i in 1:base_sol.n_theta, j in 1:base_sol.n_phi]
        m2 = [1.0e-6 * sin(base_sol.theta[i]) * cos(2 * base_sol.phi[j]) for i in 1:base_sol.n_theta, j in 1:base_sol.n_phi]
        w_loss = [cos(0.4 * i + 0.7 * j) for i in 1:base_sol.n_theta, j in 1:base_sol.n_phi]

        # 1. ForwardDiff through solve_ionosphere w.r.t. jr_outward (including Jr == 0!)
        for (label, bc, nsm, neut, cond) in (
                ("Uniform Dirichlet", :dirichlet, 0, true, UniformConductance(5.0, 8.0)),
                ("Uniform Neumann + Smooth", :neumann, 2, true, UniformConductance(5.0, 2.0)),
                ("SolarEUV no-neut", :dirichlet, 1, false, SolarEUVConductance(; sun_dir = (1.0, 0.0, 0.0))),
                ("Auroral tanh_sqrt", :dirichlet, 1, true, AuroralConductance(MoenBrekkeEUVConductance(); mode = :tanh_sqrt)),
                ("Auroral saturating Neumann", :neumann, 1, true, AuroralConductance(SolarEUVConductance(); mode = :saturating)),
            )
            cfg = IonosphereConfig(
                ;
                n_theta_hem = nth_hem, n_phi = np, low_lat_bc = bc,
                n_smooth_fac = nsm, neutralize_fac = neut, conductance = cond,
                tol = 1.0e-12, max_iter = 1000,
            )
            sol = IonosphereSolver(cfg; r_iono = 1.017, dipole_moment = (0.0, 0.0, -5.0))
            loss_p(p) = dot(w_loss, solve_ionosphere(sol, p[1] .* m1 .+ p[2] .* m2))
            p0 = [1.2, -0.7]
            g_fwd = ForwardDiff.gradient(loss_p, p0)
            g_fd = _fd_grad(loss_p, p0)
            @test isapprox(g_fwd, g_fd; rtol = 1.0e-6, atol = 1.0e-12)

            # Verify ChainRulesCore rrule matches ForwardDiff on the full matrix jr -> phi!
            jr0 = p0[1] .* m1 .+ p0[2] .* m2
            phi_rr, pb = rrule(solve_ionosphere, sol, jr0)
            @test phi_rr ≈ solve_ionosphere(sol, jr0)
            _, _, bar_jr = pb(w_loss)
            @test isapprox(dot(bar_jr, m1), g_fwd[1]; rtol = 1.0e-8)
            @test isapprox(dot(bar_jr, m2), g_fwd[2]; rtol = 1.0e-8)

            # Verify ChainRulesCore frule matches ForwardDiff & adjoint identity <w, dphi> == <bar_jr, djr>
            djr = 0.7 .* m1 .- 0.3 .* m2
            phi_fr, dphi_fr = frule((NoTangent(), NoTangent(), djr), solve_ionosphere, sol, jr0)
            @test phi_fr ≈ phi_rr
            dphi_ad = ForwardDiff.derivative(s -> solve_ionosphere(sol, jr0 .+ s .* djr), 0.0)
            @test isapprox(dphi_fr, dphi_ad; rtol = 1.0e-8, atol = 1.0e-12)
            @test isapprox(dot(w_loss, dphi_fr), dot(bar_jr, djr); rtol = 1.0e-8)

            # ZeroTangent fast return in rrule & frule
            @test pb(ZeroTangent()) == (NoTangent(), NoTangent(), ZeroTangent())
            @test frule((NoTangent(), NoTangent(), ZeroTangent()), solve_ionosphere, sol, jr0)[2] === ZeroTangent()
        end

        # 2. Regression: Jr == 0 must STILL produce exact nonzero ∂Φ/∂Jr (no b_norm == 0 wipeout!)
        sol_z = IonosphereSolver(base_cfg; r_iono = 1.017, dipole_moment = (0.0, 0.0, -5.0))
        g_at_zero = ForwardDiff.gradient(p -> dot(w_loss, solve_ionosphere(sol_z, p[1] .* m1 .+ p[2] .* m2)), [0.0, 0.0])
        g_at_zero_fd = _fd_grad(p -> dot(w_loss, solve_ionosphere(sol_z, p[1] .* m1 .+ p[2] .* m2)), [0.0, 0.0])
        @test norm(g_at_zero) > 1.0e-10
        @test isapprox(g_at_zero, g_at_zero_fd; rtol = 1.0e-7)

        # 3. Regression: warm-started solve_ionosphere! must produce exact tangent even when primal converges in 0 iters
        function warm_start_loss(p)
            T = eltype(p)
            sol_w = IonosphereSolver(base_cfg; r_iono = 1.017, dipole_moment = (0.0, 0.0, -5.0), FT = T)
            jr_p = p[1] .* m1 .+ p[2] .* m2
            # First solve seeds sol_w.phi_solved with primal solution
            solve_ionosphere!(sol_w, m1)
            # Second solve starts at identical primal when p == [1, 0], testing warm-start tangent convergence!
            solve_ionosphere!(sol_w, jr_p)
            return dot(w_loss, sol_w.phi_pot)
        end
        g_warm_exact = [
            dot(w_loss, solve_ionosphere(sol_z, m1)),
            dot(w_loss, solve_ionosphere(sol_z, m2)),
        ]
        @test isapprox(ForwardDiff.gradient(warm_start_loss, [1.0, 0.0]), g_warm_exact; rtol = 1.0e-10)

        # 4. ForwardDiff w.r.t. conductance parameters, dipole geometry & CustomConductance time t
        function param_loss(p)
            cond = AuroralConductance(
                MoenBrekkeEUVConductance(; f107 = p[1], sigma_P_night = p[2], sun_dir = (1.0, 0.0, 0.0));
                sigma_P_max = p[3], hall_ratio = p[4], fac_scale = p[5], mode = :tanh_sqrt,
            )
            cfg = IonosphereConfig(
                ;
                n_theta_hem = nth_hem, n_phi = np,
                conductance = cond, sigma_parallel = p[6],
                tol = 1.0e-12, max_iter = 1000,
            )
            phi = solve_ionosphere(cfg, m1; r_iono = p[7], dipole_moment = (p[8], 0.0, -5.0))
            return dot(w_loss, phi)
        end
        p_sys = [150.0, 2.5, 12.0, 1.4, 1.0e-6, 800.0, 1.017, 0.3]
        @test isapprox(
            ForwardDiff.gradient(param_loss, p_sys),
            _fd_grad(param_loss, p_sys);
            rtol = 1.0e-5,
        )

        # CustomConductance with time dependence t
        cfg_t = IonosphereConfig(
            ;
            n_theta_hem = nth_hem, n_phi = np,
            conductance = CustomConductance((th, ph, t) -> (4.0 + 0.5 * t + sin(th), 2.0 * cos(ph) * (1.0 + 0.2 * t))),
            tol = 1.0e-12, max_iter = 1000,
        )
        sol_t = IonosphereSolver(cfg_t; r_iono = 1.0, dipole_moment = (0.0, 0.0, -5.0))
        f_time(t) = dot(w_loss, solve_ionosphere(sol_t, m1; t = t))
        @test isapprox(
            ForwardDiff.derivative(f_time, 1.5),
            (f_time(1.5 + 1.0e-6) - f_time(1.5 - 1.0e-6)) / 2.0e-6;
            rtol = 1.0e-6,
        )

        # 5. End-to-end differentiable pipeline: jr -> solve_ionosphere -> ionosphere_field_view -> E & u_ExB
        x_q = SVector(0.5, 0.4, 2.0)
        b_q = dipole_B0(base_sol.frame, x_q)
        function e_from_jr(p)
            phi = solve_ionosphere(base_sol, p[1] .* m1 .+ p[2] .* m2)
            vf = ionosphere_field_view(base_sol, phi)
            return collect(eval_ionosphere_E(vf, x_q; B0 = b_q))
        end
        @test isapprox(
            ForwardDiff.jacobian(e_from_jr, [1.2, -0.4]),
            _fd_jac(e_from_jr, [1.2, -0.4]);
            rtol = 1.0e-6,
        )

        # 6. ChainRulesCore rrule for ionosphere_field_view(solver, phi_pot)
        phi_v0 = solve_ionosphere(base_sol, m1 .+ 0.5 .* m2)
        w_dth = [sin(0.3 * i + 0.5 * j) for i in 1:base_sol.n_theta, j in 1:base_sol.n_phi]
        w_dph = [cos(0.6 * i - 0.2 * j) for i in 1:base_sol.n_theta, j in 1:base_sol.n_phi]
        w_pgN = SVector(0.7, -0.4)
        w_pgS = SVector(-0.3, 0.9)
        vf_rr, pb_vf = rrule(ionosphere_field_view, base_sol, phi_v0)
        dv = Tangent{typeof(vf_rr)}(
            ; dphi_dtheta = w_dth, dphi_dphi = w_dph, pole_grad_N = w_pgN, pole_grad_S = w_pgS,
        )
        _, _, bar_phi_rr = pb_vf(dv)
        bar_phi_fd = ForwardDiff.gradient(
            phi -> begin
                v = ionosphere_field_view(base_sol, phi)
                dot(w_dth, v.dphi_dtheta) + dot(w_dph, v.dphi_dphi) +
                    dot(w_pgN, v.pole_grad_N) + dot(w_pgS, v.pole_grad_S)
            end,
            phi_v0,
        )
        @test isapprox(bar_phi_rr, bar_phi_fd; rtol = 1.0e-12, atol = 1.0e-12)

        # 7. Interleaved rrule calls with dynamic AuroralConductance must not corrupt earlier pullbacks
        cfg_dyn = IonosphereConfig(
            ;
            n_theta_hem = nth_hem, n_phi = np,
            conductance = AuroralConductance(MoenBrekkeEUVConductance(); mode = :tanh_sqrt),
            sigma_parallel = 1000.0, n_smooth_fac = 1, tol = 1.0e-12, max_iter = 1000,
        )
        sol_dyn = IonosphereSolver(cfg_dyn; r_iono = 1.017, dipole_moment = (0.0, 0.0, -5.0))
        jr_1 = 1.1 .* m1 .+ 0.3 .* m2
        jr_2 = 2.5 .* m1 .- 0.8 .* m2
        _, pb1 = rrule(solve_ionosphere, sol_dyn, jr_1)
        _, pb2 = rrule(solve_ionosphere, sol_dyn, jr_2)
        _, _, g1_rr = pb1(w_loss)
        _, _, g2_rr = pb2(w_loss)
        g1_fd = ForwardDiff.derivative(s -> dot(w_loss, solve_ionosphere(sol_dyn, jr_1 .+ s .* m1)), 0.0)
        g2_fd = ForwardDiff.derivative(s -> dot(w_loss, solve_ionosphere(sol_dyn, jr_2 .+ s .* m2)), 0.0)
        @test isapprox(dot(g1_rr, m1), g1_fd; rtol = 1.0e-8)
        @test isapprox(dot(g2_rr, m2), g2_fd; rtol = 1.0e-8)

        # 8. Second derivatives (ForwardDiff.hessian) through the 2D PDE solver (nested Dual!)
        function hess_loss(p)
            cond = AuroralConductance(
                UniformConductance(p[1], 2.0);
                sigma_P_max = p[2], fac_scale = 1.0e-6, mode = :saturating,
            )
            cfg = IonosphereConfig(; n_theta_hem = 7, n_phi = 12, conductance = cond, tol = 1.0e-12)
            sol_h = IonosphereSolver(cfg; r_iono = 1.0, dipole_moment = (0.0, 0.0, -5.0))
            jr_h = [1.0e-6 * sin(sol_h.theta[i]) * sin(sol_h.phi[j]) for i in 1:sol_h.n_theta, j in 1:sol_h.n_phi]
            phi = solve_ionosphere(sol_h, jr_h)
            return sum(abs2, phi)
        end
        p_h = [5.0, 10.0]
        H_ad = ForwardDiff.hessian(hess_loss, p_h)
        H_fd = _fd_jac(p -> ForwardDiff.gradient(hess_loss, p), p_h; h = 1.0e-5)
        @test isapprox(H_ad, H_fd; rtol = 1.0e-5)

        # 9. Float32 ForwardDiff & ChainRulesCore rrule
        cfg32_ad = IonosphereConfig(; n_theta_hem = 7, n_phi = 12, tol = 1.0f-5, FT = Float32)
        sol32_ad = IonosphereSolver(cfg32_ad; r_iono = 1.0f0, dipole_moment = (0.0f0, 0.0f0, -5.0f0))
        jr32_ad = [1.0f-3 * sin(sol32_ad.theta[i]) * sin(sol32_ad.phi[j]) for i in 1:sol32_ad.n_theta, j in 1:sol32_ad.n_phi]
        w32 = [Float32(cos(0.4 * i + 0.7 * j)) for i in 1:sol32_ad.n_theta, j in 1:sol32_ad.n_phi]
        g32_fwd = ForwardDiff.derivative(s -> dot(w32, solve_ionosphere(sol32_ad, s .* jr32_ad)), 1.0f0)
        _, pb32 = rrule(solve_ionosphere, sol32_ad, jr32_ad)
        _, _, bar32 = pb32(w32)
        @test g32_fwd isa Float32
        @test bar32 isa Matrix{Float32}
        @test isapprox(dot(bar32, jr32_ad), g32_fwd; rtol = 1.0f-4)
    end

    @testset "M2C: Twilight EUV, Robinson/Hardy/OVATION Conductances, Multipole, Dynamo, Conjugate & Diagnostics" begin
        # 1. Twilight EUV smooth terminator transition & ForwardDiff across cos(chi) == 0
        tw_sol = SolarEUVConductance(; sigma_P_day = 10.0, sigma_H_day = 15.0, sigma_P_night = 1.0, twilight_deg = 15.0)
        @test tw_sol.sun_dir == SVector(1.0, 0.0, 0.0)
        tw_mb = MoenBrekkeEUVConductance(; f107 = 150.0, twilight_deg = 15.0)
        @test tw_mb.sun_dir == SVector(1.0, 0.0, 0.0)
        f_tw_s(c) = evaluate_conductance(tw_sol, 0.5 * pi, 0.0, SVector(c, sqrt(1.0 - c^2), 0.0), 0.0)[1]
        f_tw_m(c) = evaluate_conductance(tw_mb, 0.5 * pi, 0.0, SVector(c, sqrt(1.0 - c^2), 0.0), 0.0)[1]
        @test isapprox(ForwardDiff.derivative(f_tw_s, 0.0), (f_tw_s(1.0e-6) - f_tw_s(-1.0e-6)) / 2.0e-6; rtol = 1.0e-6)
        @test isapprox(ForwardDiff.derivative(f_tw_m, 0.0), (f_tw_m(1.0e-6) - f_tw_m(-1.0e-6)) / 2.0e-6; rtol = 1.0e-6)
        @test f_tw_s(0.0) > 1.0

        # 2. Knight precipitation, RobinsonConductance (ForwardDiff + ChainRulesCore), Hardy, OVATION, Custom(uses_jr=true)
        e0_k, fe_k = knight_precipitation(2.0e-6; E0_bg = 0.5, dE_scale = 4.0, fac_scale = 1.0e-6)
        @test e0_k > 0.5 && fe_k > 0.0
        @test knight_precipitation(-1.0e-6)[2] == 0.0

        rob = RobinsonConductance(MoenBrekkeEUVConductance(; twilight_deg = 10.0))
        sp_r, sh_r = evaluate_conductance(rob, 0.4, 0.5, SVector(-1.0, 0.0, 0.0), 0.0; jr_outward = 1.5e-6)
        sp_rn, _ = evaluate_conductance(rob, 0.4, 0.5, SVector(-1.0, 0.0, 0.0), 0.0; jr_outward = -1.5e-6)
        @test sp_r > sp_rn && sh_r > 0.0

        hardy_lo = HardyConductance(UniformConductance(1.0, 0.5); kp = 1.0)
        hardy_hi = HardyConductance(UniformConductance(1.0, 0.5); kp = 6.0)
        sp_hl = evaluate_conductance(hardy_lo, deg2rad(25.0), pi, SVector(-1.0, 0.0, 0.0), 0.0)[1]
        sp_hh = evaluate_conductance(hardy_hi, deg2rad(28.0), pi, SVector(-1.0, 0.0, 0.0), 0.0)[1]
        @test sp_hh > sp_hl > 1.0

        ov_lo = OvationConductance(UniformConductance(1.0, 0.5); coupling = 1000.0)
        ov_hi = OvationConductance(UniformConductance(1.0, 0.5); coupling = 15000.0)
        @test evaluate_conductance(ov_hi, deg2rad(23.0), pi, SVector(-1.0, 0.0, 0.0), 0.0)[1] >
            evaluate_conductance(ov_lo, deg2rad(20.0), pi, SVector(-1.0, 0.0, 0.0), 0.0)[1]

        cust_jr = CustomConductance((th, ph, t, jr) -> (3.0 + max(0.0, jr * 1.0e6), 1.5 + 0.5 * cos(ph)); uses_jr = true)
        @test evaluate_conductance(cust_jr, 0.5, 0.0, SVector(1.0, 0.0, 0.0), 0.0; jr_outward = 2.0e-6)[1] ≈ 5.0

        # AD check on RobinsonConductance PDE solve (ForwardDiff + ChainRulesCore rrule/frule)
        cfg_rob = IonosphereConfig(; n_theta_hem = 9, n_phi = 16, conductance = rob, n_smooth_fac = 1, tol = 1.0e-12)
        sol_rob = IonosphereSolver(cfg_rob; r_iono = 1.017, dipole_moment = (0.0, 0.0, -5.0))
        jr_rob = [1.5e-6 * sin(sol_rob.theta[i])^2 * sin(sol_rob.phi[j]) for i in 1:sol_rob.n_theta, j in 1:sol_rob.n_phi]
        w_rob = [cos(0.3 * i + 0.5 * j) for i in 1:sol_rob.n_theta, j in 1:sol_rob.n_phi]
        g_rob_fwd = ForwardDiff.gradient(
            p -> dot(w_rob, solve_ionosphere(sol_rob, p[1] .* jr_rob .+ p[2] .* abs.(jr_rob))),
            [1.0, 0.3],
        )
        g_rob_fd = _fd_grad(
            p -> dot(w_rob, solve_ionosphere(sol_rob, p[1] .* jr_rob .+ p[2] .* abs.(jr_rob))),
            [1.0, 0.3],
        )
        @test isapprox(g_rob_fwd, g_rob_fd; rtol = 1.0e-6)
        jr_r0 = 1.0 .* jr_rob .+ 0.3 .* abs.(jr_rob)
        _, pb_rob = rrule(solve_ionosphere, sol_rob, jr_r0)
        _, _, bar_rob = pb_rob(w_rob)
        @test isapprox(dot(bar_rob, jr_rob), g_rob_fwd[1]; rtol = 1.0e-6)
        @test isapprox(dot(bar_rob, abs.(jr_rob)), g_rob_fwd[2]; rtol = 1.0e-6)

        # 3. DipoleFieldModel & MultipoleFieldModel / IGRFFieldModel parity & quadrupole tracing
        frame_mp = build_dipole_frame((0.2, -0.3, -3.0); center = (0.1, 0.05, -0.05), r_iono = 1.02)
        dm_model = DipoleFieldModel(frame_mp)
        mp_dip = MultipoleFieldModel((0.2, -0.3, -3.0); r_ref = 1.0, r_iono = 1.02, center = (0.1, 0.05, -0.05))
        for xq in (SVector(1.5, 0.7, 2.2), SVector(0.1, 0.05, 2.5), SVector(-1.2, 0.9, -1.8))
            @test isapprox(eval_B0(dm_model, xq), eval_B0(mp_dip, xq); rtol = 1.0e-12)
        end
        # Higher-order lmax = 2 IGRF-like multipole with non-zero quadrupole + RK4 mapping & E ⋅ B0 == 0
        g_q = [0.0, 0.0, 0.25, -0.1, 0.05] # g10, g11, g20, g21, g22
        g_q[1] = -3.0; g_q[2] = 0.2
        h_q = [0.0, -0.15, 0.0, 0.08, -0.04]
        mp_quad = IGRFFieldModel(; r_ref = 1.0, r_iono = 1.02, lmax = 2, g = g_q, h = h_q)
        x_q3 = SVector(1.3, 0.6, 2.0)
        hit, x_foot, arc = trace_field_line_to_radius(mp_quad, x_q3, 1.02)
        @test hit && arc > 0.0 && isapprox(norm(x_foot), 1.02; rtol = 1.0e-12)

        cfg_q = IonosphereConfig(; n_theta_hem = 17, n_phi = 32, conductance = UniformConductance(5.0, 2.0))
        sol_q = IonosphereSolver(cfg_q; r_iono = 1.02, dipole_moment = (0.2, -0.15, -3.0))
        jr_q = [1.0e-4 * sin(sol_q.theta[i]) * sin(sol_q.phi[j]) for i in 1:sol_q.n_theta, j in 1:sol_q.n_phi]
        @test solve_ionosphere!(sol_q, jr_q)
        e_mp = eval_ionosphere_E(ionosphere_field_view(sol_q), x_q3; field_model = mp_quad)
        b_mp = eval_B0(mp_quad, x_q3)
        @test norm(e_mp) > 0.0
        @test abs(dot(e_mp, b_mp)) / (norm(e_mp) * norm(b_mp)) < 1.0e-13
        u_mp = eval_ionosphere_u_exb(ionosphere_field_view(sol_q), x_q3, b_mp; field_model = mp_quad)
        @test abs(dot(u_mp, b_mp)) / (norm(u_mp) * norm(b_mp)) < 1.0e-13

        # 4. Neutral-wind dynamo (non-zero Φ from zero Jr + ForwardDiff)
        cfg_dyn_w = IonosphereConfig(; n_theta_hem = 17, n_phi = 32, conductance = UniformConductance(5.0, 2.0), tol = 1.0e-11)
        sol_dyn_w = IonosphereSolver(cfg_dyn_w; r_iono = 1.0, dipole_moment = (0.0, 0.0, -3.0))
        jr_zero = zeros(sol_dyn_w.n_theta, sol_dyn_w.n_phi)
        nw_arr = zeros(2, sol_dyn_w.n_theta, sol_dyn_w.n_phi)
        for j in 1:sol_dyn_w.n_phi, i in 1:sol_dyn_w.n_theta
            nw_arr[1, i, j] = 50.0 * sin(sol_dyn_w.theta[i]) * cos(sol_dyn_w.phi[j])
            nw_arr[2, i, j] = -30.0 * sin(2 * sol_dyn_w.theta[i]) * sin(sol_dyn_w.phi[j])
        end
        phi_wind = solve_ionosphere(sol_dyn_w, jr_zero; neutral_wind = nw_arr)
        @test maximum(abs, phi_wind) > 1.0
        dphi_w = ForwardDiff.derivative(a -> sum(abs2, solve_ionosphere(sol_dyn_w, jr_zero; neutral_wind = a .* nw_arr)), 1.0)
        fd_w = (
            sum(abs2, solve_ionosphere(sol_dyn_w, jr_zero; neutral_wind = (1.0 + 1.0e-6) .* nw_arr)) -
                sum(abs2, solve_ionosphere(sol_dyn_w, jr_zero; neutral_wind = (1.0 - 1.0e-6) .* nw_arr))
        ) / 2.0e-6
        @test isapprox(dphi_w, fd_w; rtol = 1.0e-6)

        # 5. Conjugate closed-field-line hemisphere coupling (asymmetric conductance & FAC -> Phi_N == Phi_S on closed rows)
        cfg_cc = IonosphereConfig(
            ;
            n_theta_hem = 17, n_phi = 32,
            lat_boundary_deg = 20.0,
            low_lat_bc = :dirichlet,
            conductance = SolarEUVConductance(; sigma_P_day = 8.0, sigma_H_day = 10.0, sigma_P_night = 2.0, sun_dir = (0.7, 0.0, 0.7)),
            conjugate_coupling = true,
            ocb_lat_deg = 70.0,
            neutralize_fac = false,
            tol = 1.0e-11,
        )
        sol_cc = IonosphereSolver(cfg_cc; r_iono = 1.0, dipole_moment = (0.0, 0.0, -5.0))
        jr_cc = zeros(sol_cc.n_theta, sol_cc.n_phi)
        # Inject ONLY in North closed zone! Should transmit to South closed zone identically
        for j in 1:sol_cc.n_phi, i in (sol_cc.i_min_N):(sol_cc.i_max_N)
            lat = 90.0 - rad2deg(sol_cc.theta[i])
            if lat < 70.0
                jr_cc[i, j] = 1.0e-4 * sin(sol_cc.theta[i])^2 * sin(sol_cc.phi[j])
            end
        end
        @test solve_ionosphere!(sol_cc, jr_cc)
        max_asym_closed = 0.0
        for i in (sol_cc.i_min_N):(sol_cc.i_max_N)
            lat = 90.0 - rad2deg(sol_cc.theta[i])
            iS = sol_cc.n_theta + 1 - i
            if lat < 70.0
                for j in 1:sol_cc.n_phi
                    max_asym_closed = max(max_asym_closed, abs(sol_cc.phi_pot[i, j] - sol_cc.phi_pot[iS, j]))
                end
            end
        end
        @test max_asym_closed < 1.0e-12
        @test maximum(abs, @view sol_cc.phi_pot[(sol_cc.i_min_S):(sol_cc.i_max_S), :]) > 1.0e-7

        # 6. Horizontal sheet current, Joule heating (Q_J >= 0), and Biot-Savart ground ΔB
        j_th, j_ph = compute_horizontal_current(sol_cc)
        @test maximum(abs, j_th) > 0.0 && maximum(abs, j_ph) > 0.0
        q_j = compute_joule_heating(sol_cc)
        @test all(>=(0.0), q_j)
        jh_tot = integrated_joule_heating(sol_cc)
        @test jh_tot.north > 0.0 && jh_tot.south > 0.0 && jh_tot.total ≈ jh_tot.north + jh_tot.south
        db_g = compute_ionosphere_ground_dB(sol_cc, SVector(0.5, 0.3, 0.7))
        @test all(isfinite, db_g) && norm(db_g) > 0.0
    end
end
