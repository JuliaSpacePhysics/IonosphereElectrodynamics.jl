# ==============================================================================
# Ionosphere Magnetic Field Models (Dipole + Spherical-Harmonic Multipole/IGRF)
# ==============================================================================

"""
    AbstractIonosphereFieldModel{FT <: Real}

Abstract supertype for 3D internal planetary magnetic field models used to map potentials
and convection velocities between the magnetosphere and ionospheric shell (`DipoleFieldModel`,
`MultipoleFieldModel` / `IGRFFieldModel`).
"""
abstract type AbstractIonosphereFieldModel{FT <: Real} end

"""
    DipoleFieldModel(frame::DipoleFrame) <: AbstractIonosphereFieldModel

Wrapper around [`DipoleFrame`](@ref) implementing [`eval_B0`](@ref),
[`map_to_ionosphere`](@ref), [`map_with_jacobian`](@ref), and
[`map_fac_sample_point`](@ref) analytically.
"""
struct DipoleFieldModel{FT <: Real} <: AbstractIonosphereFieldModel{FT}
    frame::DipoleFrame{FT}
end

"""
    MultipoleFieldModel(; r_ref = 1.0, r_iono = r_ref, center = (0, 0, 0), lmax, g, h, rot = ..., FT = nothing)
    MultipoleFieldModel(dipole_moment; r_ref = 1.0, r_iono = 1.0, center = (0, 0, 0), ...)

Internal spherical-harmonic multipole magnetic field model (alias `IGRFFieldModel`) with
Gauss coefficients ``g_l^m, h_l^m`` in Schmidt quasi-normalization up to degree `lmax`:
```math
V(r, \\theta, \\phi) = r_{\\text{ref}} \\sum_{l=1}^{l_{\\max}} \\left(\\frac{r_{\\text{ref}}}{r}\\right)^{l+1}
\\sum_{m=0}^{l} (g_l^m \\cos m\\phi + h_l^m \\sin m\\phi) S_l^m(\\cos\\theta), \\quad
\\mathbf{B}_0 = -\\nabla V.
```
Triangular coefficient indexing for ``1 \\le l \\le l_{\\max}, 0 \\le m \\le l`` uses
`k = div(l * (l + 1), 2) + m` (so length ``\\ge l_{\\max}(l_{\\max}+3)/2``, starting with
`(1, 0) => 1`, `(1, 1) => 2`, `(2, 0) => 3`, ...). Alternatively `g` and `h` may be
length `(lmax+1)*(lmax+2)÷2 - 1` or `(lmax, lmax+1)` matrices indexed by `[l, m + 1]`.
"""
struct MultipoleFieldModel{FT <: Real, Vg <: AbstractVector{FT}, Vh <: AbstractVector{FT}} <:
    AbstractIonosphereFieldModel{FT}
    center::SVector{3, FT}
    rot::SMatrix{3, 3, FT, 9}
    r_ref::FT
    r_iono::FT
    lmax::Int
    g::Vg
    h::Vh
end

"""
    IGRFFieldModel

Alias for [`MultipoleFieldModel`](@ref) representing Earth's International Geomagnetic
Reference Field or any planetary internal spherical-harmonic expansion.
"""
const IGRFFieldModel = MultipoleFieldModel

@inline _mp_idx(l::Int, m::Int) = (l * (l + 1)) ÷ 2 + m

function _pack_gauss_coeffs(arr::AbstractVector{<:Real}, lmax::Int, ::Type{T}, name::AbstractString) where {T}
    n_req = (lmax * (lmax + 3)) ÷ 2
    length(arr) == n_req || throw(
        DimensionMismatch("$name vector length $(length(arr)) != expected $n_req for lmax = $lmax"),
    )
    return T[T(v) for v in arr]
end

function _pack_gauss_coeffs(mat::AbstractMatrix{<:Real}, lmax::Int, ::Type{T}, name::AbstractString) where {T}
    size(mat, 1) >= lmax && size(mat, 2) >= lmax + 1 || throw(
        DimensionMismatch("$name matrix size $(size(mat)) too small for lmax = $lmax"),
    )
    n_req = (lmax * (lmax + 3)) ÷ 2
    out = Vector{T}(undef, n_req)
    @inbounds for l in 1:lmax, m in 0:l
        out[_mp_idx(l, m)] = T(mat[l, m + 1])
    end
    return out
end

function MultipoleFieldModel(
        ;
        r_ref::Real = 1.0,
        r_iono::Real = r_ref,
        center::_Vec3Input = (0.0, 0.0, 0.0),
        lmax::Integer,
        g,
        h = nothing,
        rot::Union{Nothing, SMatrix{3, 3, <:Real, 9}, AbstractMatrix{<:Real}} = nothing,
        FT::Union{Nothing, Type{<:Real}} = nothing,
    )
    lm = Int(lmax)
    lm >= 1 || throw(ArgumentError("MultipoleFieldModel requires lmax >= 1 (got $lm)"))
    h_in = h === nothing ? zeros(eltype(g), size(g)) : h
    T = FT === nothing ? float(promote_type(typeof(r_ref), typeof(r_iono), eltype(center), eltype(g), eltype(h_in))) : FT
    rr = T(r_ref)
    ri = T(r_iono)
    (isfinite(rr) && rr > zero(T)) || throw(ArgumentError("r_ref must be finite and > 0"))
    (isfinite(ri) && ri > zero(T)) || throw(ArgumentError("r_iono must be finite and > 0"))
    ctr = _coerce_vec3(center, "center", T)
    rot_m = if rot === nothing
        SMatrix{3, 3, T, 9}(
            one(T), zero(T), zero(T),
            zero(T), one(T), zero(T),
            zero(T), zero(T), one(T),
        )
    else
        SMatrix{3, 3, T, 9}(T.(rot))
    end
    gv = _pack_gauss_coeffs(g, lm, T, "g")
    hv = _pack_gauss_coeffs(h_in, lm, T, "h")
    return MultipoleFieldModel{T, typeof(gv), typeof(hv)}(ctr, rot_m, rr, ri, lm, gv, hv)
end

function MultipoleFieldModel(
        dipole_moment::_Vec3Input;
        r_ref::Real = 1.0,
        r_iono::Real = 1.0,
        center::_Vec3Input = (0.0, 0.0, 0.0),
        FT::Union{Nothing, Type{<:Real}} = nothing,
    )
    T = _infer_ft(FT, dipole_moment, r_ref, r_iono, center)
    rr = T(r_ref)
    inv_r3 = inv(rr * rr * rr)
    mv = _coerce_vec3(dipole_moment, "dipole_moment", T)
    g = T[mv[3] * inv_r3, mv[1] * inv_r3]
    h = T[zero(T), mv[2] * inv_r3]
    return MultipoleFieldModel(; r_ref = rr, r_iono = T(r_iono), center = center, lmax = 1, g = g, h = h, FT = T)
end

"""
    eval_B0(model::AbstractIonosphereFieldModel, x_sim; r_min = eps(...)) -> SVector{3}

Evaluate the 3D background magnetic field ``\\mathbf{B}_0(\\mathbf{x})`` at simulation
position `x_sim` in simulation coordinates.
"""
@inline eval_B0(m::DipoleFieldModel, x_sim::_Vec3Input; r_min::Union{_Default, Real} = _DEFAULT) =
    dipole_B0(m.frame, x_sim; r_min = r_min)

@inline @muladd function eval_B0(
        m::MultipoleFieldModel{FT},
        x_sim::_Vec3Input;
        r_min::Union{_Default, Real} = _DEFAULT,
    ) where {FT <: Real}
    xs = _as_svec3(x_sim)
    T0 = float(promote_type(FT, eltype(xs)))
    r_min_raw = _val_or(r_min, max(T0(m.r_ref) * T0(1.0e-6), _eps(T0)))
    T = float(promote_type(T0, typeof(r_min_raw)))
    dr_sim = SVector{3, T}(
        xs[1] - m.center[1],
        xs[2] - m.center[2],
        xs[3] - m.center[3],
    )
    rot_m = SMatrix{3, 3, T, 9}(m.rot)
    x_loc = rot_m * dr_sim
    x, y, z = x_loc[1], x_loc[2], x_loc[3]
    rho2 = x * x + y * y
    r2 = rho2 + z * z
    r_min_t = T(r_min_raw)
    if r2 <= r_min_t * r_min_t
        r2 = r_min_t * r_min_t
        z = r_min_t
        x = zero(T)
        y = zero(T)
        rho2 = zero(T)
    end
    r = sqrt(r2)
    inv_r = inv(r)
    u = clamp(z * inv_r, -one(T), one(T)) # cos(theta)
    s2 = max(zero(T), one(T) - u * u)
    s = sqrt(s2)                          # sin(theta)

    sT = _scalar_float_type(T)
    if rho2 > T(max(floatmin(sT), sT(1.0e-24))) * r2
        inv_rho = inv(sqrt(rho2))
        cphi1 = x * inv_rho
        sphi1 = y * inv_rho
    else
        cphi1 = one(T)
        sphi1 = zero(T)
    end

    ratio = T(m.r_ref) * inv_r
    ratio_pow = ratio * ratio # (r_ref / r)^2; multiplied per l so (r_ref/r)^(l+2)

    Br = zero(T)
    Bth = zero(T)
    Bph = zero(T)

    lmax = m.lmax
    gv = m.g
    hv = m.h

    # m = 0 zonal harmonics (no sin(theta) singularity)
    let p_m2 = one(T), p_m1 = u, dp_m2 = zero(T), dp_m1 = -s, r_fac = ratio_pow * ratio
        @inbounds for l in 1:lmax
            if l == 1
                pl0 = p_m1
                dpl0 = dp_m1
            else
                inv_l = inv(T(l))
                pl0 = (T(2 * l - 1) * u * p_m1 - T(l - 1) * p_m2) * inv_l
                dpl0 = (T(2 * l - 1) * (u * dp_m1 - s * p_m1) - T(l - 1) * dp_m2) * inv_l
                p_m2, p_m1 = p_m1, pl0
                dp_m2, dp_m1 = dp_m1, dpl0
            end
            g0 = T(gv[_mp_idx(l, 0)])
            Br += r_fac * T(l + 1) * g0 * pl0
            Bth -= r_fac * g0 * dpl0
            r_fac *= ratio
        end
    end

    # m = 1..lmax tesseral & sectorial harmonics using factored q_l^m = S_l^m / sin(theta)
    c_mm = one(T) # c_1 = 1 for Schmidt quasi-normalization
    cmphi = cphi1
    smphi = sphi1
    pow_s_mm1 = one(T) # sin(theta)^(m - 1)
    r_m_pow = ratio_pow * ratio # (r_ref / r)^(m + 2) for l = m >= 1
    for m in 1:lmax
        if m > 1
            c_mm *= sqrt(T(2 * m - 1) / T(2 * m))
            pow_s_mm1 *= s
            c_next = cmphi * cphi1 - smphi * sphi1
            s_next = smphi * cphi1 + cmphi * sphi1
            cmphi, smphi = c_next, s_next
            r_m_pow *= ratio
        end
        q_mm = c_mm * pow_s_mm1
        dq_dth_mm = T(m) * u * q_mm # d(S_m^m)/dtheta

        q_m2 = zero(T)
        q_m1 = q_mm
        ds_m2 = zero(T)
        ds_m1 = dq_dth_mm
        r_fac = r_m_pow

        @inbounds for l in m:lmax
            if l == m
                qlm = q_mm
                dslm = dq_dth_mm
            else
                a_lm = sqrt(T((l - 1) * (l - 1) - m * m))
                inv_blm = inv(sqrt(T(l * l - m * m)))
                qlm = (T(2 * l - 1) * u * q_m1 - a_lm * q_m2) * inv_blm
                dslm = (T(2 * l - 1) * (u * ds_m1 - s2 * q_m1) - a_lm * ds_m2) * inv_blm
                q_m2, q_m1 = q_m1, qlm
                ds_m2, ds_m1 = ds_m1, dslm
            end
            idx = _mp_idx(l, m)
            glm = T(gv[idx])
            hlm = T(hv[idx])
            ang = glm * cmphi + hlm * smphi
            dang = glm * smphi - hlm * cmphi
            Br += r_fac * T(l + 1) * (s * qlm) * ang
            Bth -= r_fac * dslm * ang
            Bph += r_fac * (T(m) * qlm) * dang
            r_fac *= ratio
        end
    end

    Bx = (s * cphi1) * Br + (u * cphi1) * Bth - sphi1 * Bph
    By = (s * sphi1) * Br + (u * sphi1) * Bth + cphi1 * Bph
    Bz = u * Br - s * Bth
    return transpose(rot_m) * SVector{3, T}(Bx, By, Bz)
end

@inline @muladd function _rk4_trace_dir(
        m::AbstractIonosphereFieldModel,
        x0::SVector{3, T},
        r_target::T,
        ds::T,
        sgn::T,
        max_steps::Int,
    ) where {T <: Real}
    x = x0
    r_prev = _safe_norm_v3(x - SVector{3, T}(m.center))
    r_max = max(r_target * T(100), r_prev * T(10))

    @inbounds for step in 1:max_steps
        b1 = SVector{3, T}(eval_B0(m, x))
        n1 = _safe_norm_v3(b1)
        n1 <= _tiny(T) && return (false, x, T(Inf))
        k1 = (sgn / n1) * b1

        x2 = x + (T(0.5) * ds) * k1
        b2 = SVector{3, T}(eval_B0(m, x2))
        n2 = _safe_norm_v3(b2)
        n2 <= _tiny(T) && return (false, x, T(Inf))
        k2 = (sgn / n2) * b2

        x3 = x + (T(0.5) * ds) * k2
        b3 = SVector{3, T}(eval_B0(m, x3))
        n3 = _safe_norm_v3(b3)
        n3 <= _tiny(T) && return (false, x, T(Inf))
        k3 = (sgn / n3) * b3

        x4 = x + ds * k3
        b4 = SVector{3, T}(eval_B0(m, x4))
        n4 = _safe_norm_v3(b4)
        n4 <= _tiny(T) && return (false, x, T(Inf))
        k4 = (sgn / n4) * b4

        x_next = x + (ds / T(6)) * (k1 + T(2) * k2 + T(2) * k3 + k4)
        r_next = _safe_norm_v3(x_next - SVector{3, T}(m.center))

        if (r_prev >= r_target && r_next <= r_target) || (r_prev <= r_target && r_next >= r_target)
            denom = r_prev - r_next
            frac = abs(denom) > _tiny(T) ? clamp((r_prev - r_target) / denom, zero(T), one(T)) : zero(T)
            xc = x + frac * (x_next - x)
            dc = xc - SVector{3, T}(m.center)
            rc = _safe_norm_v3(dc)
            x_surf = rc > _tiny(T) ? (SVector{3, T}(m.center) + (r_target / rc) * dc) : xc
            arc = (T(step - 1) + frac) * ds
            return (true, x_surf, arc)
        end
        r_next > r_max && return (false, x_next, T(Inf))
        x = x_next
        r_prev = r_next
    end
    return (false, x, T(Inf))
end

@inline function _safe_norm_v3(v::SVector{3, T}) where {T <: Real}
    n2 = v[1] * v[1] + v[2] * v[2] + v[3] * v[3]
    return n2 > zero(T) ? sqrt(n2) : zero(T)
end

"""
    trace_field_line_to_radius(
        model::AbstractIonosphereFieldModel,
        x_sim,
        r_target;
        step_size = nothing,
        max_steps = 2000,
    ) -> (hit::Bool, x_target_sim::SVector{3}, arc_length)

Trace along both directions ``\\pm\\hat{\\mathbf{B}}_0`` from simulation position `x_sim`
until the magnetic field line intersects sphere `r = r_target` around the model center,
returning the shorter-arc footpoint.
"""
function trace_field_line_to_radius(
        model::AbstractIonosphereFieldModel{FT},
        x_sim::_Vec3Input,
        r_target::Real;
        step_size::Union{Nothing, Real} = nothing,
        max_steps::Integer = 2000,
    ) where {FT <: Real}
    xs = _as_svec3(x_sim)
    T = float(promote_type(FT, eltype(xs), typeof(r_target), step_size === nothing ? FT : typeof(step_size)))
    x0 = SVector{3, T}(xs)
    rt = T(r_target)
    r_iono_ref = T(model isa DipoleFieldModel ? model.frame.r_iono : model.r_iono)
    ds = step_size === nothing ? T(0.05) * r_iono_ref : T(step_size)
    ok_p, xp, ap = _rk4_trace_dir(model, x0, rt, ds, one(T), Int(max_steps))
    ok_m, xm, am = _rk4_trace_dir(model, x0, rt, ds, -one(T), Int(max_steps))
    if ok_p && ok_m
        return ap <= am ? (true, xp, ap) : (true, xm, am)
    elseif ok_p
        return (true, xp, ap)
    elseif ok_m
        return (true, xm, am)
    end
    return (false, x0, T(Inf))
end

@inline function _sph_angles(x_loc::SVector{3, T}) where {T <: Real}
    r = _safe_norm_v3(x_loc)
    pi_t = _pi(T)
    if r <= _tiny(T)
        return (zero(T), zero(T))
    end
    cos_th = clamp(x_loc[3] / r, -one(T), one(T))
    th = acos(cos_th)
    a = atan(x_loc[2], x_loc[1])
    ph = (a < zero(T) ? a + T(2) * pi_t : a) + zero(T)
    return (th, ph)
end

"""
    map_to_ionosphere(model::AbstractIonosphereFieldModel, x_sim) -> (i_hem, x_map_loc, theta_map, phi_map)

Map 3D simulation position `x_sim` along `model`'s magnetic field line to its ionospheric
shell (`i_hem = +1` north, `-1` south, `0` closed/unmapped).
"""
@inline function map_to_ionosphere(m::DipoleFieldModel, x_sim::_Vec3Input)
    xs = _as_svec3(x_sim)
    x_smg = m.frame.rot * (xs - m.frame.center)
    return map_dipole_smg(x_smg, m.frame.r_iono)
end

function map_to_ionosphere(m::MultipoleFieldModel{FT}, x_sim::_Vec3Input) where {FT <: Real}
    xs = _as_svec3(x_sim)
    T = float(promote_type(FT, eltype(xs)))
    x0 = SVector{3, T}(xs)
    hit, x_foot_sim, _ = trace_field_line_to_radius(m, x0, T(m.r_iono))
    if !hit
        return (0, zero(SVector{3, T}), T(0.5) * _pi(T), zero(T))
    end
    rot_m = SMatrix{3, 3, T, 9}(m.rot)
    x_loc = rot_m * (x_foot_sim - SVector{3, T}(m.center))
    th, ph = _sph_angles(x_loc)
    i_hem = x_loc[3] >= zero(T) ? 1 : -1
    return (i_hem, x_loc, th, ph)
end

"""
    map_with_jacobian(model::AbstractIonosphereFieldModel, x_sim) -> (i_hem, x_map_loc, theta_map, phi_map, jac_sim)

Map simulation position `x_sim` along `model`'s field line to its ionospheric shell and
return the Jacobian ``\\partial(\\theta_m, \\phi_m) / \\partial \\mathbf{x}_{\\text{sim}}``
(projected orthogonal to ``\\mathbf{B}_0`` in multipole models).
"""
@inline function map_with_jacobian(m::DipoleFieldModel, x_sim::_Vec3Input)
    xs = _as_svec3(x_sim)
    x_smg = m.frame.rot * (xs - m.frame.center)
    ih, xm, th, ph, jac_smg = map_dipole_smg_with_jacobian(x_smg, m.frame.r_iono)
    return (ih, xm, th, ph, jac_smg * m.frame.rot)
end

function map_with_jacobian(m::MultipoleFieldModel{FT}, x_sim::_Vec3Input) where {FT <: Real}
    xs = _as_svec3(x_sim)
    T = float(promote_type(FT, eltype(xs)))
    x0 = SVector{3, T}(xs)
    ih, xm, th, ph = map_to_ionosphere(m, x0)
    z_jac = zero(SMatrix{2, 3, T, 6})
    ih == 0 && return (0, xm, th, ph, z_jac)

    r_rel = _safe_norm_v3(x0 - SVector{3, T}(m.center))
    h = max(T(1.0e-5) * max(r_rel, T(m.r_iono)), T(1.0e-6))
    inv_2h = inv(T(2) * h)

    cols = ntuple(3) do d
        dv = SVector{3, T}(d == 1 ? h : zero(T), d == 2 ? h : zero(T), d == 3 ? h : zero(T))
        ihp, _, thp, php = map_to_ionosphere(m, x0 + dv)
        ihm, _, thm, phm = map_to_ionosphere(m, x0 - dv)
        if ihp == 0 || ihm == 0
            return (zero(T), zero(T))
        end
        dth = (thp - thm) * inv_2h
        dph = atan(sin(php - phm), cos(php - phm)) * inv_2h
        return (dth, dph)
    end
    jac = SMatrix{2, 3, T, 6}(
        cols[1][1], cols[1][2],
        cols[2][1], cols[2][2],
        cols[3][1], cols[3][2],
    )
    # Enforce exact E ⋅ B0 == 0 in local tangent frame
    b0 = eval_B0(m, x0)
    b2 = b0[1] * b0[1] + b0[2] * b0[2] + b0[3] * b0[3]
    if b2 > _tiny(T)
        inv_b2 = inv(b2)
        g_th = SVector{3, T}(jac[1, 1], jac[1, 2], jac[1, 3])
        g_ph = SVector{3, T}(jac[2, 1], jac[2, 2], jac[2, 3])
        g_th -= (dot(g_th, b0) * inv_b2) * b0
        g_ph -= (dot(g_ph, b0) * inv_b2) * b0
        jac = SMatrix{2, 3, T, 6}(
            g_th[1], g_ph[1],
            g_th[2], g_ph[2],
            g_th[3], g_ph[3],
        )
    end
    return (ih, xm, th, ph, jac)
end

"""
    map_fac_sample_point(model::AbstractIonosphereFieldModel, theta_i, phi, r_fac)
        -> (valid, x_fac_sim, x_iono_sim, r_hat_iono, b_iono_mag, br_over_b_iono)

Map ionospheric footpoint `(theta_i, phi)` outward along `model`'s field line to radius `r_fac`.
"""
@inline map_fac_sample_point(m::DipoleFieldModel, theta_i::Real, phi::Real, r_fac::Real) =
    dipole_fac_sample_point(m.frame, theta_i, phi, r_fac)

function map_fac_sample_point(
        m::MultipoleFieldModel{FT}, theta_i::Real, phi::Real, r_fac::Real,
    ) where {FT <: Real}
    T = float(promote_type(FT, typeof(theta_i), typeof(phi), typeof(r_fac)))
    th = T(theta_i)
    ph = T(phi)
    st, ct = sincos(th)
    sp, cp = sincos(ph)
    r_hat_loc = SVector{3, T}(st * cp, st * sp, ct)
    rot_m = SMatrix{3, 3, T, 9}(m.rot)
    r_hat_sim = transpose(rot_m) * r_hat_loc
    ctr = SVector{3, T}(m.center)
    x_iono_sim = ctr + T(m.r_iono) * r_hat_sim
    b_io = eval_B0(m, x_iono_sim)
    b_mag = _safe_norm_v3(b_io)
    br_over_b = b_mag > _tiny(T) ? dot(b_io, r_hat_sim) / b_mag : zero(T)

    hit, x_fac_sim, _ = trace_field_line_to_radius(m, x_iono_sim, T(r_fac))
    if !hit
        z3 = zero(SVector{3, T})
        return (false, z3, x_iono_sim, r_hat_sim, b_mag, br_over_b)
    end
    return (true, x_fac_sim, x_iono_sim, r_hat_sim, b_mag, br_over_b)
end
