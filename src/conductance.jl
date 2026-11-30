# ==============================================================================
# Height-Integrated Ionospheric Conductance Models
# ==============================================================================

"""
    AbstractConductanceModel

Abstract supertype for height-integrated ionospheric Pedersen and Hall conductance
models ``(\\Sigma_P, \\Sigma_H)`` evaluated on a 2D spherical thin-shell ionosphere.
"""
abstract type AbstractConductanceModel end

@inline _conductance_eltype(::AbstractConductanceModel) = Union{}
@inline _is_static_conductance(::AbstractConductanceModel) = false

"""
    UniformConductance(sigma_P, sigma_H = zero(sigma_P); FT = nothing) <: AbstractConductanceModel

Spatially uniform height-integrated Pedersen conductance `sigma_P > 0` and Hall
conductance `sigma_H`. Element type `FT` is inferred from arguments when not specified
(defaulting to `Float64` for integer inputs).
"""
struct UniformConductance{FT <: Real} <: AbstractConductanceModel
    sigma_P::FT
    sigma_H::FT
    function UniformConductance{FT}(sigma_P::Real, sigma_H::Real) where {FT <: Real}
        (isfinite(sigma_P) && sigma_P > 0) ||
            throw(ArgumentError("sigma_P must be finite and strictly positive (got $sigma_P)"))
        isfinite(sigma_H) || throw(ArgumentError("sigma_H must be finite (got $sigma_H)"))
        return new{FT}(FT(sigma_P), FT(sigma_H))
    end
end

@inline _conductance_eltype(::UniformConductance{FT}) where {FT} = FT
@inline _is_static_conductance(::UniformConductance) = true

function UniformConductance(
        sigma_P::Real,
        sigma_H::Real = zero(sigma_P);
        FT::Union{Nothing, Type{<:Real}} = nothing,
    )
    T = _infer_ft(FT, sigma_P, sigma_H)
    return UniformConductance{T}(sigma_P, sigma_H)
end

"""
    SolarEUVConductance(;
        sigma_P_day = 10.0,
        sigma_H_day = 15.0,
        sigma_P_night = 1.0,
        sigma_H_night = 0.5,
        sun_dir = (1.0, 0.0, 0.0),
        exponent = 0.5,
        twilight_deg = 0.0,
        FT = nothing,
    ) <: AbstractConductanceModel

Dayside solar-EUV conductance model parameterized by solar zenith angle ``\\chi``
(``\\cos\\chi = \\hat{\\mathbf{r}} \\cdot \\hat{\\mathbf{s}}``):
```math
\\Sigma_P(\\chi) = \\sqrt{\\Sigma_{P,\\text{night}}^2 + (\\Sigma_{P,\\text{day}} c_{\\text{eff}}(\\chi)^\\alpha)^2}, \\quad
\\Sigma_H(\\chi) = \\sqrt{\\Sigma_{H,\\text{night}}^2 + (\\Sigma_{H,\\text{day}} c_{\\text{eff}}(\\chi)^\\alpha)^2}.
```
When `twilight_deg > 0` (e.g., `15.0` corresponding to terminator twilight up to ``\\sim 105^\\circ``),
``c_{\\text{eff}}(\\chi) = \\frac{1}{2}(\\cos\\chi + \\sqrt{\\cos^2\\chi + \\sin^2(\\text{twilight\\_deg})})``
provides a smooth, AD-differentiable transition across the terminator ``\\cos\\chi = 0``.
"""
struct SolarEUVConductance{FT <: Real} <: AbstractConductanceModel
    sigma_P_day::FT
    sigma_H_day::FT
    sigma_P_night::FT
    sigma_H_night::FT
    sun_dir::SVector{3, FT}
    exponent::FT
    twilight_eps::FT
end

@inline _conductance_eltype(::SolarEUVConductance{FT}) where {FT} = FT
@inline _is_static_conductance(::SolarEUVConductance) = true

function SolarEUVConductance(
        ;
        sigma_P_day::Union{_Default, Real} = _DEFAULT,
        sigma_H_day::Union{_Default, Real} = _DEFAULT,
        sigma_P_night::Union{_Default, Real} = _DEFAULT,
        sigma_H_night::Union{_Default, Real} = _DEFAULT,
        sun_dir::Union{_Default, _Vec3Input} = _DEFAULT,
        exponent::Union{_Default, Real} = _DEFAULT,
        twilight_deg::Union{_Default, Real} = _DEFAULT,
        FT::Union{Nothing, Type{<:Real}} = nothing,
    )
    T = _infer_ft(
        FT, sigma_P_day, sigma_H_day, sigma_P_night, sigma_H_night, sun_dir, exponent,
        twilight_deg,
    )
    sp_day = _val_or(sigma_P_day, T(10))
    sh_day = _val_or(sigma_H_day, T(15))
    sp_ngt = _val_or(sigma_P_night, one(T))
    sh_ngt = _val_or(sigma_H_night, T(0.5))
    s_raw = _val_or(sun_dir, (one(T), zero(T), zero(T)))
    exp_v = _val_or(exponent, T(0.5))
    tw_deg = _val_or(twilight_deg, zero(T))

    (isfinite(sp_day) && sp_day >= 0) ||
        throw(ArgumentError("sigma_P_day must be finite and >= 0 (got $sp_day)"))
    (isfinite(sh_day) && sh_day >= 0) ||
        throw(ArgumentError("sigma_H_day must be finite and >= 0 (got $sh_day)"))
    (isfinite(sp_ngt) && sp_ngt > 0) ||
        throw(ArgumentError("sigma_P_night must be finite and strictly positive (got $sp_ngt)"))
    (isfinite(sh_ngt) && sh_ngt >= 0) ||
        throw(ArgumentError("sigma_H_night must be finite and >= 0 (got $sh_ngt)"))
    (isfinite(exp_v) && exp_v > 0) ||
        throw(ArgumentError("exponent must be finite and > 0 (got $exp_v)"))
    (isfinite(tw_deg) && zero(T) <= tw_deg <= T(45)) ||
        throw(ArgumentError("twilight_deg must satisfy 0 <= twilight_deg <= 45 (got $tw_deg)"))
    length(s_raw) == 3 || throw(ArgumentError("sun_dir must have length 3"))
    i0 = firstindex(s_raw)
    s = SVector{3, T}(T(s_raw[i0]), T(s_raw[i0 + 1]), T(s_raw[i0 + 2]))
    sn = norm(s)
    sn > zero(T) || throw(ArgumentError("sun_dir must be a nonzero vector"))
    tw_eps = tw_deg > zero(T) ? sin(deg2rad(T(tw_deg))) : zero(T)
    return SolarEUVConductance{T}(
        T(sp_day), T(sh_day), T(sp_ngt), T(sh_ngt),
        s / sn, T(exp_v), tw_eps,
    )
end

"""
    MoenBrekkeEUVConductance(;
        f107 = 150.0,
        sigma_P_night = 1.0,
        sigma_H_night = 0.5,
        sun_dir = (1.0, 0.0, 0.0),
        twilight_deg = 0.0,
        FT = nothing,
    ) <: AbstractConductanceModel

Moen & Brekke (1993) solar-EUV ionospheric conductance model driven by the ``F_{10.7}``
radio flux index in SI units (Siemens), combined in quadrature with nightside floors and an
optional smooth twilight terminator width `twilight_deg`.
"""
struct MoenBrekkeEUVConductance{FT <: Real} <: AbstractConductanceModel
    f107::FT
    f107_ped::FT
    f107_hall::FT
    sigma_P_night::FT
    sigma_H_night::FT
    sun_dir::SVector{3, FT}
    twilight_eps::FT
end

@inline _conductance_eltype(::MoenBrekkeEUVConductance{FT}) where {FT} = FT
@inline _is_static_conductance(::MoenBrekkeEUVConductance) = true

function MoenBrekkeEUVConductance(
        ;
        f107::Union{_Default, Real} = _DEFAULT,
        sigma_P_night::Union{_Default, Real} = _DEFAULT,
        sigma_H_night::Union{_Default, Real} = _DEFAULT,
        sun_dir::Union{_Default, _Vec3Input} = _DEFAULT,
        twilight_deg::Union{_Default, Real} = _DEFAULT,
        FT::Union{Nothing, Type{<:Real}} = nothing,
    )
    T = _infer_ft(FT, f107, sigma_P_night, sigma_H_night, sun_dir, twilight_deg)
    sT = _scalar_float_type(T)
    f107_v = _val_or(f107, T(150))
    sp_ngt = _val_or(sigma_P_night, one(T))
    sh_ngt = _val_or(sigma_H_night, T(0.5))
    s_raw = _val_or(sun_dir, (one(T), zero(T), zero(T)))
    tw_deg = _val_or(twilight_deg, zero(T))

    (isfinite(f107_v) && f107_v >= 1) ||
        throw(ArgumentError("f107 must be finite and >= 1.0 (got $f107_v)"))
    (isfinite(sp_ngt) && sp_ngt > 0) ||
        throw(ArgumentError("sigma_P_night must be finite and strictly positive (got $sp_ngt)"))
    (isfinite(sh_ngt) && sh_ngt >= 0) ||
        throw(ArgumentError("sigma_H_night must be finite and >= 0 (got $sh_ngt)"))
    (isfinite(tw_deg) && zero(T) <= tw_deg <= T(45)) ||
        throw(ArgumentError("twilight_deg must satisfy 0 <= twilight_deg <= 45 (got $tw_deg)"))
    length(s_raw) == 3 || throw(ArgumentError("sun_dir must have length 3"))
    i0 = firstindex(s_raw)
    s = SVector{3, T}(T(s_raw[i0]), T(s_raw[i0 + 1]), T(s_raw[i0 + 2]))
    sn = norm(s)
    sn > zero(T) || throw(ArgumentError("sun_dir must be a nonzero vector"))
    f107_ft = T(f107_v)
    tw_eps = tw_deg > zero(T) ? sin(deg2rad(T(tw_deg))) : zero(T)
    return MoenBrekkeEUVConductance{T}(
        f107_ft,
        T(f107_ft^sT(0.49)),
        T(f107_ft^sT(0.53)),
        T(sp_ngt),
        T(sh_ngt),
        s / sn,
        tw_eps,
    )
end

"""
    AuroralConductance(
        base::AbstractConductanceModel;
        sigma_P_max = 15.0,
        hall_ratio = 1.5,
        fac_scale = 1.0e-6,
        mode = :tanh_sqrt,
        FT = nothing,
    ) <: AbstractConductanceModel

Dynamic upward-FAC auroral precipitation conductance wrapper around any `base`
[`AbstractConductanceModel`](@ref). Enhances ``(\\Sigma_P, \\Sigma_H)`` in quadrature
where outward radial FAC ``J_{\\text{up}} = \\max(0, J_r^{\\text{outward}}) > 0``:
- `mode = :tanh_sqrt` (FLEKS/RIM): ``\\Delta\\Sigma_P = \\Sigma_{P,\\max}\\tanh(\\sqrt{J_{\\text{up}}/J_0})``.
- `mode = :saturating`: ``\\Delta\\Sigma_P = \\Sigma_{P,\\max} J_{\\text{up}} / (J_{\\text{up}} + J_0)``.
"""
struct AuroralConductance{FT <: Real, B <: AbstractConductanceModel} <: AbstractConductanceModel
    base::B
    sigma_P_max::FT
    hall_ratio::FT
    fac_scale::FT
    inv_fac_scale::FT
    mode::Symbol
end

@inline _conductance_eltype(m::AuroralConductance{FT}) where {FT} =
    promote_type(FT, _conductance_eltype(m.base))

AuroralConductance{FT, B}(
    base::B, sigma_P_max::FT, hall_ratio::FT, fac_scale::FT, mode::Symbol,
) where {FT <: Real, B <: AbstractConductanceModel} =
    AuroralConductance{FT, B}(base, sigma_P_max, hall_ratio, fac_scale, inv(fac_scale), mode)

function AuroralConductance(
        base::B;
        sigma_P_max::Union{_Default, Real} = _DEFAULT,
        hall_ratio::Union{_Default, Real} = _DEFAULT,
        fac_scale::Union{_Default, Real} = _DEFAULT,
        mode::Symbol = :tanh_sqrt,
        FT::Union{Nothing, Type{<:Real}} = nothing,
    ) where {B <: AbstractConductanceModel}
    T = _infer_ft(FT, _conductance_eltype(base), sigma_P_max, hall_ratio, fac_scale)
    sT = _scalar_float_type(T)
    sp_max = _val_or(sigma_P_max, T(15))
    h_rat = _val_or(hall_ratio, T(1.5))
    f_scl = _val_or(fac_scale, T(sT(1.0e-6)))

    (isfinite(sp_max) && sp_max >= 0) ||
        throw(ArgumentError("sigma_P_max must be finite and >= 0 (got $sp_max)"))
    (isfinite(h_rat) && h_rat >= 0) ||
        throw(ArgumentError("hall_ratio must be finite and >= 0 (got $h_rat)"))
    (isfinite(f_scl) && f_scl > 0) ||
        throw(ArgumentError("fac_scale must be finite and > 0 (got $f_scl)"))
    mode in (:tanh_sqrt, :saturating) ||
        throw(ArgumentError("mode must be :tanh_sqrt or :saturating (got $mode)"))
    fs = T(f_scl)
    return AuroralConductance{T, B}(
        base, T(sp_max), T(h_rat), fs, inv(fs), mode,
    )
end

"""
    knight_precipitation(
        jr_up::Real;
        E0_bg = 0.5,
        dE_scale = 5.0,
        fac_scale = 1.0e-6,
        flux_scale = 1.0,
    ) -> Tuple{T, T}

Compute auroral electron mean precipitating energy `E0_keV` [keV] and downward energy flux
`flux_mWm2` [mW/m²] from upward field-aligned current `jr_up` using a smooth Knight (1973)
current–voltage relation:
```math
E_0 = E_{0,\\text{bg}} + \\Delta E \\frac{u}{1 + 0.1 u}, \\quad
F_E = \\text{flux\\_scale} \\cdot u \\cdot E_0, \\quad
u = \\frac{\\max(0, J_\\text{up})}{\\text{fac\\_scale}}.
```
"""
@inline @muladd function knight_precipitation(
        jr_up::Real;
        E0_bg::Real = 0.5,
        dE_scale::Real = 5.0,
        fac_scale::Real = 1.0e-6,
        flux_scale::Real = 1.0,
    )
    T = float(promote_type(typeof(jr_up), typeof(E0_bg), typeof(dE_scale), typeof(fac_scale), typeof(flux_scale)))
    jr = T(jr_up)
    ebg = T(E0_bg)
    if jr <= zero(T)
        return (ebg, zero(T))
    end
    u = jr / T(fac_scale)
    e0 = ebg + T(dE_scale) * (u / (one(T) + T(0.1) * u))
    fe = T(flux_scale) * u * e0
    return (e0, fe)
end

"""
    RobinsonConductance(
        base::AbstractConductanceModel;
        E0_bg = 0.5,
        dE_scale = 5.0,
        fac_scale = 1.0e-6,
        flux_scale = 1.0,
        FT = nothing,
    ) <: AbstractConductanceModel

Dynamic upward-FAC auroral conductance wrapper using Knight (1973) electron precipitation
and the empirical Robinson et al. (1987) Pedersen and Hall formulas combined in quadrature
with `base`:
```math
\\Sigma_{P,\\text{rob}} = \\frac{40 E_0}{16 + E_0^2} \\sqrt{F_E}, \\quad
\\Sigma_{H,\\text{rob}} = 0.45 E_0^{0.85} \\Sigma_{P,\\text{rob}}.
```
"""
struct RobinsonConductance{FT <: Real, B <: AbstractConductanceModel} <: AbstractConductanceModel
    base::B
    E0_bg::FT
    dE_scale::FT
    fac_scale::FT
    inv_fac_scale::FT
    flux_scale::FT
end

@inline _conductance_eltype(m::RobinsonConductance{FT}) where {FT} =
    promote_type(FT, _conductance_eltype(m.base))

RobinsonConductance{FT, B}(
    base::B, E0_bg::FT, dE_scale::FT, fac_scale::FT, flux_scale::FT,
) where {FT <: Real, B <: AbstractConductanceModel} =
    RobinsonConductance{FT, B}(base, E0_bg, dE_scale, fac_scale, inv(fac_scale), flux_scale)

function RobinsonConductance(
        base::B;
        E0_bg::Union{_Default, Real} = _DEFAULT,
        dE_scale::Union{_Default, Real} = _DEFAULT,
        fac_scale::Union{_Default, Real} = _DEFAULT,
        flux_scale::Union{_Default, Real} = _DEFAULT,
        FT::Union{Nothing, Type{<:Real}} = nothing,
    ) where {B <: AbstractConductanceModel}
    T = _infer_ft(FT, _conductance_eltype(base), E0_bg, dE_scale, fac_scale, flux_scale)
    sT = _scalar_float_type(T)
    e0 = _val_or(E0_bg, T(sT(0.5)))
    de = _val_or(dE_scale, T(5))
    fs = _val_or(fac_scale, T(sT(1.0e-6)))
    flx = _val_or(flux_scale, one(T))
    (isfinite(e0) && e0 > 0) || throw(ArgumentError("E0_bg must be > 0"))
    (isfinite(de) && de >= 0) || throw(ArgumentError("dE_scale must be >= 0"))
    (isfinite(fs) && fs > 0) || throw(ArgumentError("fac_scale must be > 0"))
    (isfinite(flx) && flx >= 0) || throw(ArgumentError("flux_scale must be >= 0"))
    fs_t = T(fs)
    return RobinsonConductance{T, B}(base, T(e0), T(de), fs_t, inv(fs_t), T(flx))
end

"""
    HardyConductance(
        base::AbstractConductanceModel;
        kp = 3.0,
        sun_dir = (1.0, 0.0, 0.0),
        scale = 1.0,
        FT = nothing,
    ) <: AbstractConductanceModel

Kp-driven Hardy et al. (1987) statistical auroral oval conductance model superimposed in
quadrature onto `base`.
"""
struct HardyConductance{FT <: Real, B <: AbstractConductanceModel} <: AbstractConductanceModel
    base::B
    kp::FT
    phi_sun::FT
    scale::FT
    theta_oval::FT
    inv_sigma2::FT
    sigma_P_peak::FT
    sigma_H_peak::FT
end

@inline _conductance_eltype(m::HardyConductance{FT}) where {FT} =
    promote_type(FT, _conductance_eltype(m.base))
@inline _is_static_conductance(m::HardyConductance) = _is_static_conductance(m.base)

function HardyConductance(
        base::B;
        kp::Union{_Default, Real} = _DEFAULT,
        sun_dir::Union{_Default, _Vec3Input} = _DEFAULT,
        scale::Union{_Default, Real} = _DEFAULT,
        FT::Union{Nothing, Type{<:Real}} = nothing,
    ) where {B <: AbstractConductanceModel}
    T = _infer_ft(FT, _conductance_eltype(base), kp, sun_dir, scale)
    sT = _scalar_float_type(T)
    kp_v = _val_or(kp, T(3))
    scl_v = _val_or(scale, one(T))
    s_raw = _val_or(sun_dir, (one(T), zero(T), zero(T)))
    (isfinite(kp_v) && zero(T) <= kp_v <= T(9)) ||
        throw(ArgumentError("kp must satisfy 0 <= kp <= 9 (got $kp_v)"))
    (isfinite(scl_v) && scl_v >= 0) || throw(ArgumentError("scale must be >= 0"))
    sv = _as_svec3(s_raw)
    phi_sun = atan(T(sv[2]), T(sv[1]))
    kp_t = T(kp_v)
    th_ov = deg2rad(T(17) + T(sT(1.8)) * kp_t)
    sig_th = deg2rad(T(sT(3.5)) + T(sT(0.4)) * kp_t)
    sp_pk = T(scl_v) * (T(sT(1.5)) + T(sT(1.6)) * kp_t)
    sh_pk = T(scl_v) * (T(2) + T(3) * kp_t)
    return HardyConductance{T, B}(
        base, kp_t, phi_sun, T(scl_v), th_ov, inv(sig_th * sig_th), sp_pk, sh_pk,
    )
end

"""
    OvationConductance(
        base::AbstractConductanceModel;
        coupling = 4421.0,
        coupling_ref = 4421.0,
        sun_dir = (1.0, 0.0, 0.0),
        scale = 1.0,
        FT = nothing,
    ) <: AbstractConductanceModel

Newell / OVATION-Prime auroral conductance model driven by the solar-wind magnetospheric
coupling function ``d\\Phi_{\\text{MP}}/dt``, superimposed in quadrature onto `base`.
"""
struct OvationConductance{FT <: Real, B <: AbstractConductanceModel} <: AbstractConductanceModel
    base::B
    coupling::FT
    coupling_ref::FT
    phi_sun::FT
    scale::FT
    theta_oval::FT
    inv_sigma2::FT
    sigma_P_peak::FT
    sigma_H_peak::FT
end

@inline _conductance_eltype(m::OvationConductance{FT}) where {FT} =
    promote_type(FT, _conductance_eltype(m.base))
@inline _is_static_conductance(m::OvationConductance) = _is_static_conductance(m.base)

function OvationConductance(
        base::B;
        coupling::Union{_Default, Real} = _DEFAULT,
        coupling_ref::Union{_Default, Real} = _DEFAULT,
        sun_dir::Union{_Default, _Vec3Input} = _DEFAULT,
        scale::Union{_Default, Real} = _DEFAULT,
        FT::Union{Nothing, Type{<:Real}} = nothing,
    ) where {B <: AbstractConductanceModel}
    T = _infer_ft(FT, _conductance_eltype(base), coupling, coupling_ref, sun_dir, scale)
    sT = _scalar_float_type(T)
    c_v = _val_or(coupling, T(4421))
    cref_v = _val_or(coupling_ref, T(4421))
    scl_v = _val_or(scale, one(T))
    s_raw = _val_or(sun_dir, (one(T), zero(T), zero(T)))
    (isfinite(c_v) && c_v >= 0) || throw(ArgumentError("coupling must be >= 0"))
    (isfinite(cref_v) && cref_v > 0) || throw(ArgumentError("coupling_ref must be > 0"))
    (isfinite(scl_v) && scl_v >= 0) || throw(ArgumentError("scale must be >= 0"))
    sv = _as_svec3(s_raw)
    phi_sun = atan(T(sv[2]), T(sv[1]))
    c_norm = T(c_v) / T(cref_v)
    c_pow = sqrt(max(c_norm, zero(T)))
    th_ov = deg2rad(clamp(T(18) + T(3) * c_pow, T(15), T(32)))
    sig_th = deg2rad(clamp(T(4) + T(sT(0.8)) * c_pow, T(3), T(9)))
    sp_pk = T(scl_v) * (T(sT(6.5)) * c_pow)
    sh_pk = T(scl_v) * (T(11) * c_pow)
    return OvationConductance{T, B}(
        base, T(c_v), T(cref_v), phi_sun, T(scl_v), th_ov, inv(sig_th * sig_th), sp_pk, sh_pk,
    )
end

"""
    CustomConductance(fn; uses_jr = false) <: AbstractConductanceModel

User-supplied conductance callback. When `uses_jr = false` (default), `fn(theta, phi, t)`
returns `(sigma_P, sigma_H)`. When `uses_jr = true`, `fn(theta, phi, t, jr_outward)`
receives outward radial FAC `jr_outward` as well. `sigma_P` must be finite and strictly
positive everywhere.
"""
struct CustomConductance{F} <: AbstractConductanceModel
    fn::F
    uses_jr::Bool
end

CustomConductance(fn; uses_jr::Bool = false) = CustomConductance{typeof(fn)}(fn, uses_jr)

"""
    evaluate_conductance(
        model::AbstractConductanceModel,
        theta::Real,
        phi::Real,
        r_hat,
        t::Real;
        jr_outward::Real = 0,
    ) -> Tuple{T, T}

Evaluate height-integrated Pedersen and Hall conductances `(sigma_P, sigma_H)` for
`model` at dipole colatitude `theta`, longitude `phi`, simulation-frame unit radial
vector `r_hat` (`SVector{3}`, `AbstractVector`, or `NTuple{3}`), simulation time `t`,
and optional outward FAC `jr_outward`.
"""
@inline function evaluate_conductance(
        m::UniformConductance{FT},
        theta::Real,
        phi::Real,
        r_hat::_Vec3Input,
        t::Real;
        jr_outward::Real = zero(FT),
    ) where {FT <: Real}
    return (m.sigma_P, m.sigma_H)
end

@inline @muladd function _euv_cos_sza(c::T, eps::T) where {T <: Real}
    eps <= zero(T) && return c > zero(T) ? c : zero(T)
    return T(0.5) * (c + sqrt(c * c + eps * eps))
end

@inline @muladd function evaluate_conductance(
        m::SolarEUVConductance{FT},
        theta::Real,
        phi::Real,
        r_hat::_Vec3Input,
        t::Real;
        jr_outward::Real = zero(FT),
    ) where {FT <: Real}
    rh = _as_svec3(r_hat)
    T = float(promote_type(FT, eltype(rh)))
    c = dot(rh, m.sun_dir)
    if m.twilight_eps > zero(FT) || c > zero(T)
        ceff = _euv_cos_sza(c, T(m.twilight_eps))
        f = ceff^m.exponent
        sp_d = m.sigma_P_day * f
        sh_d = m.sigma_H_day * f
        sp = sqrt(m.sigma_P_night * m.sigma_P_night + sp_d * sp_d)
        sh2 = m.sigma_H_night * m.sigma_H_night + sh_d * sh_d
        sh = sh2 > zero(T) ? sqrt(sh2) : T(m.sigma_H_night)
        return (T(sp), T(sh))
    end
    return (T(m.sigma_P_night), T(m.sigma_H_night))
end

@inline @muladd function evaluate_conductance(
        m::MoenBrekkeEUVConductance{FT},
        theta::Real,
        phi::Real,
        r_hat::_Vec3Input,
        t::Real;
        jr_outward::Real = zero(FT),
    ) where {FT <: Real}
    rh = _as_svec3(r_hat)
    T = float(promote_type(FT, eltype(rh)))
    sT = _scalar_float_type(T)
    c = dot(rh, m.sun_dir)
    if m.twilight_eps > zero(FT) || c > zero(T)
        ceff = _euv_cos_sza(c, T(m.twilight_eps))
        sc = sqrt(ceff)
        sp_euv = m.f107_ped * (sT(0.34) * ceff + sT(0.93) * sc)
        sh_euv = m.f107_hall * (sT(0.81) * ceff + sT(0.54) * sc)
        return (
            T(sqrt(m.sigma_P_night * m.sigma_P_night + sp_euv * sp_euv)),
            T(sqrt(m.sigma_H_night * m.sigma_H_night + sh_euv * sh_euv)),
        )
    end
    return (T(m.sigma_P_night), T(m.sigma_H_night))
end

@inline @muladd function evaluate_conductance(
        m::AuroralConductance{FT},
        theta::Real,
        phi::Real,
        r_hat::_Vec3Input,
        t::Real;
        jr_outward::Real = zero(FT),
    ) where {FT <: Real}
    sp_base, sh_base = evaluate_conductance(
        m.base, theta, phi, r_hat, t; jr_outward = jr_outward,
    )
    T = float(promote_type(FT, typeof(sp_base), typeof(sh_base), typeof(jr_outward)))
    sp = T(sp_base)
    sh = T(sh_base)
    jr = T(jr_outward)
    if jr > zero(T) && m.sigma_P_max > zero(T)
        ratio = jr * m.inv_fac_scale
        f_aur = m.mode === :tanh_sqrt ? tanh(sqrt(ratio)) : (ratio / (ratio + one(T)))
        sp_aur = m.sigma_P_max * f_aur
        sh_aur = m.hall_ratio * sp_aur
        sp = sqrt(sp * sp + sp_aur * sp_aur)
        sh2 = sh * sh + sh_aur * sh_aur
        sh = sh2 > zero(T) ? sqrt(sh2) : sh
    end
    return (sp, sh)
end

@inline @muladd function evaluate_conductance(
        m::RobinsonConductance{FT},
        theta::Real,
        phi::Real,
        r_hat::_Vec3Input,
        t::Real;
        jr_outward::Real = zero(FT),
    ) where {FT <: Real}
    sp_base, sh_base = evaluate_conductance(
        m.base, theta, phi, r_hat, t; jr_outward = jr_outward,
    )
    T = float(promote_type(FT, typeof(sp_base), typeof(sh_base), typeof(jr_outward)))
    sp = T(sp_base)
    sh = T(sh_base)
    jr = T(jr_outward)
    if jr > zero(T) && m.flux_scale > zero(FT)
        e0, fe = knight_precipitation(
            jr; E0_bg = m.E0_bg, dE_scale = m.dE_scale,
            fac_scale = m.fac_scale, flux_scale = m.flux_scale,
        )
        sfe = sqrt(fe)
        sp_rob = (T(40) * e0 / (T(16) + e0 * e0)) * sfe
        sh_rob = (T(0.45) * e0^T(0.85)) * sp_rob
        sp = sqrt(sp * sp + sp_rob * sp_rob)
        sh2 = sh * sh + sh_rob * sh_rob
        sh = sh2 > zero(T) ? sqrt(sh2) : sh
    end
    return (sp, sh)
end

@inline @muladd function _oval_gauss(
        th_center::FT, inv_sig2::FT, phi_sun::FT, sp_pk::FT, sh_pk::FT,
        theta::Real, phi::Real, ::Type{T},
    ) where {FT <: Real, T <: Real}
    pi_t = _pi(T)
    th = T(theta)
    th_hem = th <= T(0.5) * pi_t ? th : (pi_t - th)
    ph = T(phi) - T(phi_sun)
    th_target = T(th_center) - deg2rad(T(2)) * cos(ph)
    dth = th_hem - th_target
    az = T(0.7) + T(0.3) * (T(0.5) * (one(T) - cos(ph)))
    w = exp(-T(0.5) * dth * dth * T(inv_sig2)) * az
    return (T(sp_pk) * w, T(sh_pk) * w)
end

@inline @muladd function evaluate_conductance(
        m::Union{HardyConductance{FT}, OvationConductance{FT}},
        theta::Real,
        phi::Real,
        r_hat::_Vec3Input,
        t::Real;
        jr_outward::Real = zero(FT),
    ) where {FT <: Real}
    sp_base, sh_base = evaluate_conductance(
        m.base, theta, phi, r_hat, t; jr_outward = jr_outward,
    )
    T = float(promote_type(FT, typeof(sp_base), typeof(sh_base), typeof(theta), typeof(phi)))
    sp_aur, sh_aur = _oval_gauss(
        m.theta_oval, m.inv_sigma2, m.phi_sun, m.sigma_P_peak, m.sigma_H_peak,
        theta, phi, T,
    )
    sp = sqrt(T(sp_base) * T(sp_base) + sp_aur * sp_aur)
    sh2 = T(sh_base) * T(sh_base) + sh_aur * sh_aur
    sh = sh2 > zero(T) ? sqrt(sh2) : T(sh_base)
    return (sp, sh)
end

@inline function evaluate_conductance(
        m::CustomConductance,
        theta::Real,
        phi::Real,
        r_hat::_Vec3Input,
        t::Real;
        jr_outward::Real = 0,
    )
    sp, sh = m.uses_jr ? m.fn(theta, phi, t, jr_outward) : m.fn(theta, phi, t)
    T = float(promote_type(typeof(sp), typeof(sh)))
    sp_f = T(sp)
    sh_f = T(sh)
    (isfinite(sp_f) && sp_f > zero(T)) ||
        throw(ArgumentError("CustomConductance returned invalid sigma_P = $sp (must be finite and > 0)"))
    isfinite(sh_f) ||
        throw(ArgumentError("CustomConductance returned non-finite sigma_H = $sh"))
    return (sp_f, sh_f)
end

"""
    electron_mobility_tensor(sigma_p::Real, sigma_h::Real, b_hat; sigma_0::Real = sigma_p) -> SMatrix{3,3}

Construct the anisotropic 3D conductance/mobility tensor
`sigma_0 b bᵀ + sigma_p (I - b bᵀ) + sigma_h (b ×)`. Accepts any length-3 `SVector`,
`AbstractVector`, or `NTuple` for `b_hat` and promotes across generic `Real` types.
"""
@inline @muladd function electron_mobility_tensor(
        sigma_p::Real,
        sigma_h::Real,
        b_hat::_Vec3Input;
        sigma_0::Real = sigma_p,
    )
    bh = _as_svec3(b_hat)
    T = float(promote_type(typeof(sigma_p), typeof(sigma_h), typeof(sigma_0), eltype(bh)))
    bx, by, bz = T(bh[1]), T(bh[2]), T(bh[3])
    sp = T(sigma_p)
    sh = T(sigma_h)
    s0 = T(sigma_0)
    ds = s0 - sp
    return SMatrix{3, 3, T, 9}(
        sp + ds * bx * bx, ds * bx * by + sh * bz, ds * bx * bz - sh * by,
        ds * by * bx - sh * bz, sp + ds * by * by, ds * by * bz + sh * bx,
        ds * bz * bx + sh * by, ds * bz * by - sh * bx, sp + ds * bz * bz,
    )
end
