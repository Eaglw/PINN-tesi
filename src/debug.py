import torch


def test_random_points(model, physics, data, num_points: int = 10) -> None:
    """Compare tau_xx predictions against ground truth on random sample points."""
    print(f"\n{'=' * 60}\nTEST {num_points} PUNTI CASUALI (Stress tau_xx)\n{'=' * 60}")
    model.eval()
    _dtype = next(model.parameters()).dtype

    with torch.set_grad_enabled(True):
        idx_rand = torch.randperm(data["coords"].shape[0])[:num_points]
        xi = data["coords"][idx_rand].to(_dtype).clone().requires_grad_(True)
        _, _, _, tau_p = physics.get_velocity(model, xi, create_graph=False)
        tau_xx_pred = tau_p[:, 0].detach().cpu().numpy()
        tau_xx_true = data["tau_xx"][idx_rand].view(-1).cpu().numpy()
        for i in range(num_points):
            print(f"Point {i + 1:2d}: COMSOL = {tau_xx_true[i]:.4f} | PINN = {tau_xx_pred[i]:.4f}")


def debug_physics_magnitudes(model, physics, data, num_points: int = 2000) -> None:
    """Print magnitudes of individual terms in constitutive and momentum PDEs."""
    print(f"\n{'=' * 60}\nTEST MAGNITUDO TERMINI PDE (Su {num_points} punti)\n{'=' * 60}")
    model.eval()
    _dtype = next(model.parameters()).dtype

    with torch.set_grad_enabled(True):
        idx_diag = torch.randperm(data["coords"].shape[0])[:num_points]
        x = data["coords"][idx_diag].to(_dtype).clone().requires_grad_(True)
        u, v, p, tau = physics.get_velocity(model, x, create_graph=True)
        tau_xx, tau_xy, tau_yy = tau[:, 0:1], tau[:, 1:2], tau[:, 2:3]

        gu = physics._grad(u, x, create_graph=True)
        u_x, u_y = gu[:, 0:1], gu[:, 1:2]
        gv = physics._grad(v, x, create_graph=True)
        v_x, v_y = gv[:, 0:1], -u_x
        gp = physics._grad(p, x, create_graph=True)
        p_x, p_y = gp[:, 0:1], gp[:, 1:2]

        g_ux = physics._grad(u_x, x, create_graph=True)
        g_uy = physics._grad(u_y, x, create_graph=True)
        u_xx, u_yy = g_ux[:, 0:1], g_uy[:, 1:2]
        v_xx, v_yy = physics._grad(v_x, x, create_graph=True)[:, 0:1], -g_uy[:, 0:1]

        g_txx = physics._grad(tau_xx, x, create_graph=True)
        g_txy = physics._grad(tau_xy, x, create_graph=True)
        g_tyy = physics._grad(tau_yy, x, create_graph=True)

        upper_xx = u * g_txx[:, 0:1] + v * g_txx[:, 1:2] - 2 * u_x * tau_xx - 2 * u_y * tau_xy
        upper_yy = u * g_tyy[:, 0:1] + v * g_tyy[:, 1:2] - 2 * v_x * tau_xy - 2 * v_y * tau_yy
        upper_xy = u * g_txy[:, 0:1] + v * g_txy[:, 1:2] - u_x * tau_xy - u_y * tau_yy - tau_xx * v_x - tau_xy * v_y

        Re, Wi, mu_s_nd, mu_p_nd, _, _ = physics._nondim()
        div_tau_x, div_tau_y = g_txx[:, 0:1] + g_txy[:, 1:2], g_txy[:, 0:1] + g_tyy[:, 1:2]

        print("--- EQUAZIONE COSTITUTIVA ---")
        for name, tau_c, up_c, src_c in (
            ("xx", tau_xx, upper_xx, -2.0 * mu_p_nd * u_x),
            ("yy", tau_yy, upper_yy, -2.0 * mu_p_nd * v_y),
            ("xy", tau_xy, upper_xy, -mu_p_nd * (u_y + v_x)),
        ):
            print(f" Componente {name}:")
            print(f"  tau term mean:    {tau_c.abs().mean().item():.6f}")
            print(f"  Wi*upper mean:    {(Wi * up_c).abs().mean().item():.6f}")
            print(f"  source term mean: {src_c.abs().mean().item():.6f}\n" + "-" * 30)

        print("--- EQUAZIONE MOMENTUM ---")
        print(
            f" Asse X -> div_tau: {div_tau_x.abs().mean().item():.6f} | grad_p: {p_x.abs().mean().item():.6f} | "
            f"visc: {(mu_s_nd * (u_xx + u_yy)).abs().mean().item():.6f} | adv: {(Re * (u * u_x + v * u_y)).abs().mean().item():.6f}"
        )
        print(
            f" Asse Y -> div_tau: {div_tau_y.abs().mean().item():.6f} | grad_p: {p_y.abs().mean().item():.6f} | "
            f"visc: {(mu_s_nd * (v_xx + v_yy)).abs().mean().item():.6f} | adv: {(Re * (u * v_x + v * v_y)).abs().mean().item():.6f}"
        )


def diagnose_identifiability(model, physics, coords, num_points: int = 2000) -> dict:
    """Compute and report Leray identifiability ratio rho_id at the start of Phase 2."""
    print(f"\n{'=' * 60}\nDIAGNOSTICA PREVENTIVA IDENTIFICABILITA' LERAY (rho_id)\n{'=' * 60}")
    model.eval()
    x_sample = coords[torch.randperm(coords.shape[0])[:num_points]] if coords.shape[0] > num_points else coords
    metrics = physics.compute_identifiability_index(model, x_sample, return_dict=True)
    rho_id = metrics["rho_id"]
    if rho_id >= 0.20:
        status = "BEN IDENTIFICABILE (rho_id >= 0.20)"
    elif rho_id >= 0.02:
        status = "MARGINALE / MAL CONDIZIONATO (0.02 <= rho_id < 0.20)"
    else:
        status = "STRUTTURALMENTE NON IDENTIFICABILE (rho_id < 0.02)"
    print(f"  Rapporto di Leray rho_id = {rho_id:.4f}  [{status}]")
    print(f"  ||Delta u|| = {metrics['a_norm']:.4e} | ||P_perp Delta u|| = {metrics['a_perp_norm']:.4e}")
    print("=" * 60)
    return metrics
