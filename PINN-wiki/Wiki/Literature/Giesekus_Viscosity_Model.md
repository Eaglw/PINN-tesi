# Viscosity Model Based on Giesekus Equation (Sun Kyoung Kim, 2024)

- **Author**: Sun Kyoung Kim (2024)
- **Source**: `PINN-wiki/Reference/Viscosity model based on Giesekus equation.md`

## Summary
Introduces a generalized shear viscosity model derived from the Giesekus differential constitutive equation, offering greater flexibility than Cross or Carreau models in capturing the inflection point of shear-thinning curves for viscoelastic fluids (e.g., linear polystyrene).

## Key Methodology
- **Derived Model**: Based on the Giesekus mobility parameter $\alpha$.
- **Parameters**: $\eta_0$ (zero-shear viscosity), $\eta_\infty$ (infinite-shear viscosity), $n$ (power-law index), $\lambda$ (characteristic time), $\alpha$ (mobility parameter), $a$ (Yasuda-type curvature parameter).
- **Validation**: Fitted against linear polystyrene and MWCNT-filled polypropylene data.

## Key Findings
- **Mobility Parameter ($\alpha$)**: Controls the inflection shape of the viscosity curve.
- **Versatility**: Matches experimental data where Carreau overestimates and Cross underestimates at the inflection point, working for both polymeric liquids and particulate slurries.

## Related
- [[Viscoelasticity]]
- [[Fluid_Dynamics]]
- [[Thakur_et_al_ViscoelasticNet]]
