module IonosphereElectrodynamicsAdaptExt

using Adapt: Adapt
using IonosphereElectrodynamics: IonosphereFieldView

function Adapt.adapt_structure(to, v::IonosphereFieldView{FT}) where {FT}
    dth_dev = Adapt.adapt(to, v.dphi_dtheta)
    dph_dev = Adapt.adapt(to, v.dphi_dphi)
    return IonosphereFieldView{FT, typeof(dth_dev)}(
        v.frame,
        v.n_theta,
        v.n_phi,
        v.dtheta,
        v.dphi,
        v.inv_dtheta,
        v.inv_dphi,
        v.lat_boundary_rad,
        v.omega_corot,
        dth_dev,
        dph_dev,
        v.pole_grad_N,
        v.pole_grad_S,
    )
end

end # module IonosphereElectrodynamicsAdaptExt
