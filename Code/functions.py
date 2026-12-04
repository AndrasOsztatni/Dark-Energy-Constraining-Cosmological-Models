import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import integrate, optimize

from constants import C_LIGHT, H0_LINSPACE, OMEGA_LINSPACE, ALPHA_LINSPACE, OMEGA_DGP_LINSPACE

def generalized_E(z: np.ndarray, omega_m: float, alpha: float)->np.ndarray:
    if alpha==0:
        omega_lambda = 1.0 - omega_m
        return np.sqrt(omega_m * (1.0 + z) ** 3 + omega_lambda)
    z = np.asarray(z, dtype=float)
    c_term = omega_m * (1.0 + z) ** 3
    om_rc = 1.0 - omega_m
    
    u0 = np.sqrt(c_term + max(om_rc, 0.0))

    f = lambda u: u**2 - u**alpha * om_rc - c_term
    fprime = lambda u: 2.0 * u - alpha * om_rc * (u ** (alpha - 1.0))
    return optimize.newton(f, u0, fprime=fprime, tol=1e-12, maxiter=50)

def generalized_hubble_parameter(z: np.ndarray, omega_m: float, alpha: float, h0: float)->np.ndarray:
    return h0 * generalized_E(z, omega_m, alpha)


def luminosity_distance(z: np.ndarray, omega_m: float, h0: float, alpha: float, c: float = C_LIGHT) -> np.ndarray:
    sort_idx = np.argsort(z)
    z_sorted = z[sort_idx]
    z_with_zero = np.insert(z_sorted, 0, 0.0)
    h_z = generalized_hubble_parameter(z_with_zero, omega_m, alpha, h0)
    integral_sorted = integrate.cumulative_trapezoid(1.0 / h_z, z_with_zero, initial=0.0)[1:]
    d_l_sorted = c * (1.0 + z_sorted) * integral_sorted
    d_l = np.empty_like(d_l_sorted)
    d_l[sort_idx] = d_l_sorted
    return d_l


def distance_modulus(d_l: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = 5.0 * np.log10(d_l) + 25.0
    mu[~np.isfinite(mu)] = np.nan
    return mu


def processing_data(filepath: str = "SCPUnion2.1_mu_vs_z.txt") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(filepath, delimiter="\t")
    z_obs = df["Redshift"].values
    mu_obs = df["Modulus"].values
    mu_err = df["Mod_err"].values

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(
        x=z_obs,
        y=mu_obs,
        yerr=mu_err,
        fmt="o",
        color="tab:blue",
        ecolor="gray",
        elinewidth=1.0,
        capsize=3,
        linestyle="None",
        label="Observations",
    )
    ax.set_xlabel("Redshift ($z$)", fontsize=12)
    ax.set_ylabel(r"Distance Modulus ($\mu$)", fontsize=12)
    ax.set_title("Union 2.1 Dataset Redshift vs. Distance Modulus with Errors", fontsize=14)
    ax.legend(frameon=True)
    ax.grid(True)
    fig.savefig("Union2.1dataset.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)
    return z_obs, mu_obs, mu_err


def compute_chi_2(z_i: np.ndarray, mu_i: np.ndarray, sigma: np.ndarray, om: float, h0: float) -> float:
    d_l_th = luminosity_distance(z_i, om, h0, 0)
    valid = (d_l_th > 0) & (sigma > 0) & np.isfinite(d_l_th)
    if not np.any(valid):
        return np.inf
    mu_th = 5.0 * np.log10(d_l_th[valid]) + 25.0
    residuals = (mu_i[valid] - mu_th) / sigma[valid]
    return float(np.sum(residuals**2))



def D_L_no_H0(z: np.ndarray, omega_m: float, alpha: float, c: float = C_LIGHT) -> np.ndarray:
    sort_idx = np.argsort(z)
    z_sorted = z[sort_idx]
    z_with_zero = np.insert(z_sorted, 0, 0.0)
    E_z = generalized_E(z_with_zero, omega_m, alpha)
    integral_sorted = integrate.cumulative_trapezoid(1.0 / E_z, z_with_zero, initial=0.0)[1:]
    D_l_sorted = c * (1.0 + z_sorted) * integral_sorted
    D_l = np.empty_like(D_l_sorted)
    D_l[sort_idx] = D_l_sorted
    return D_l


def marginalized_chi2(
    z_i: np.ndarray,
    mu_i: np.ndarray,
    sigma: np.ndarray,
    om: float,
    alpha: float, 
    flat_prior_in_H0: bool = True,
) -> float:
    D_l = D_L_no_H0(z_i, om, alpha)
    valid = (D_l > 0) & (sigma > 0) & np.isfinite(D_l)
    delta = mu_i[valid] - 5.0 * np.log10(D_l[valid])
    inv_var = 1.0 / (sigma[valid] ** 2)
    A = np.sum((delta**2) * inv_var)
    B = np.sum(delta * inv_var)
    C = np.sum(inv_var)
    jacobian = (np.log(10.0) / 5.0) if flat_prior_in_H0 else 0.0
    return float(A - ((B - jacobian) ** 2) / C)


def union_chi2(
    z_obs: np.ndarray,
    mu_obs: np.ndarray,
    mu_err: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    Om_grid, H0_grid = np.meshgrid(OMEGA_LINSPACE, H0_LINSPACE)
    Chi2_grid = np.zeros_like(Om_grid)
    chi_min, om_min, h0_min = np.inf, 0.0, 0.0

    for i in range(H0_LINSPACE.shape[0]):
        for j in range(OMEGA_LINSPACE.shape[0]):
            Chi2_grid[i, j] = compute_chi_2(z_obs, mu_obs, mu_err, Om_grid[i, j], H0_grid[i, j])
            if Chi2_grid[i, j] < chi_min:
                chi_min = Chi2_grid[i, j]
                om_min = OMEGA_LINSPACE[j]
                h0_min = H0_LINSPACE[i]

    print(om_min, h0_min)
    fig, ax = plt.subplots(figsize=(8, 6))
    contour = ax.contourf(Om_grid, H0_grid, Chi2_grid, levels=100, cmap="viridis")
    specific_levels = [chi_min + 2.30, chi_min + 6.18, chi_min + 11.83]
    line_contours = ax.contour(
        Om_grid,
        H0_grid,
        Chi2_grid,
        levels=specific_levels,
        colors="white",
        linestyles=["-", "--", ":"],
        linewidths=1.5,
    )
    ax.clabel(
        line_contours,
        inline=True,
        fontsize=10,
        fmt={
            specific_levels[0]: r"$1\sigma$",
            specific_levels[1]: r"$2\sigma$",
            specific_levels[2]: r"$3\sigma$",
        },
    )
    cbar = fig.colorbar(contour)
    cbar.set_label(r"$\chi^2$", fontsize=12)
    ax.set_xlabel(r"Matter Density ($\Omega_m$)", fontsize=12)
    ax.set_ylabel(r"Hubble Constant ($H_0$) [km/s/Mpc]", fontsize=12)
    ax.set_title(r"$\chi^2$ Contour Plot for Cosmological Parameters", fontsize=14)
    ax.scatter([om_min], [h0_min], marker="*")
    fig.tight_layout()
    fig.savefig("Chi2_contour_plot.pdf", format="pdf")
    plt.close(fig)
    return Om_grid, H0_grid, Chi2_grid, chi_min, om_min, h0_min


def union_marginalized_chi2(
    z_obs: np.ndarray,
    mu_obs: np.ndarray,
    mu_err: np.ndarray,
    alpha: float
) -> tuple[float, float, float, float]:
    chi2_marg = np.array([marginalized_chi2(z_obs, mu_obs, mu_err, om, alpha) for om in OMEGA_LINSPACE])

    res = optimize.minimize_scalar(
        lambda om: marginalized_chi2(z_obs, mu_obs, mu_err, om, alpha),
        bounds=(0.01, 0.99),
        method="bounded",
    )
    om_best = float(res.x)
    chi2_min = float(res.fun)

    delta_fn = lambda om: marginalized_chi2(z_obs, mu_obs, mu_err, om, alpha) - (chi2_min + 1.0)
    om_low = float(optimize.brentq(delta_fn, 0.001, om_best))
    om_high = float(optimize.brentq(delta_fn, om_best, 0.999))
    err_minus = om_best - om_low
    err_plus = om_high - om_best

    print(
        f"Marginalized Omega_m = {om_best:.4f} +{err_plus:.4f} / -{err_minus:.4f} "
        f"(1-sigma: [{om_low:.4f}, {om_high:.4f}])"
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(OMEGA_LINSPACE, chi2_marg, lw=2.0, label=r"Marginalized $\tilde{\chi}^2(\Omega_m)$")
    ax.axhline(
        chi2_min + 1.0,
        color="tab:orange",
        linestyle="--",
        lw=1.5,
        label=rf"$\Delta\chi^2 = 1$ ($\tilde{{\chi}}^2 = {chi2_min + 1.0:.2f}$)",
    )
    ax.axvline(
        om_best,
        color="red",
        linestyle=":",
        lw=1.5,
        label=rf"Best fit $\Omega_m = {om_best:.4f}^{{+{err_plus:.4f}}}_{{-{err_minus:.4f}}}$",
    )
    ax.axvline(om_low, color="gray", linestyle="--", lw=1.0)
    ax.axvline(om_high, color="gray", linestyle="--", lw=1.0)
    ax.axvspan(
        om_low,
        om_high,
        color="tab:orange",
        alpha=0.15,
        label=rf"$1\sigma$ interval: $[{om_low:.4f},\,{om_high:.4f}]$",
    )
    ax.scatter([om_best], [chi2_min], color="red", zorder=5)
    ax.scatter([om_low, om_high], [chi2_min + 1.0, chi2_min + 1.0], color="tab:orange", zorder=5)
    ax.set_xlabel(r"Matter Density ($\Omega_m$)", fontsize=12)
    ax.set_ylabel(r"Marginalized $\tilde{\chi}^2(\Omega_m)$", fontsize=12)
    ax.set_title(r"Marginalized $\chi^2$ vs. $\Omega_m$ ($1\sigma$ Confidence Interval)", fontsize=14)
    ax.legend(frameon=True)
    ax.grid(True)
    fig.savefig("Marginalized_chi2.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)
    return om_best, err_minus, err_plus, chi2_min

def union_marginalized_chi2_dgp(
    z_obs: np.ndarray,
    mu_obs: np.ndarray,
    mu_err: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    Om_grid, Alpha_grid = np.meshgrid(OMEGA_DGP_LINSPACE, ALPHA_LINSPACE)
    Chi2_grid = np.zeros_like(Om_grid)

    for i in range(ALPHA_LINSPACE.shape[0]):
        for j in range(OMEGA_DGP_LINSPACE.shape[0]):
            Chi2_grid[i, j] = marginalized_chi2(
                z_obs, mu_obs, mu_err, Om_grid[i, j], Alpha_grid[i, j]
            )

    min_idx = np.unravel_index(np.argmin(Chi2_grid), Chi2_grid.shape)
    chi_min = float(Chi2_grid[min_idx])
    om_min = float(Om_grid[min_idx])
    alpha_min = float(Alpha_grid[min_idx])

    mask_1sigma = Chi2_grid <= (chi_min + 1.0)
    om_err_plus = np.max(Om_grid[mask_1sigma]) - om_min
    om_err_minus = om_min - np.min(Om_grid[mask_1sigma])
    alpha_err_plus = np.max(Alpha_grid[mask_1sigma]) - alpha_min
    alpha_err_minus = alpha_min - np.min(Alpha_grid[mask_1sigma])

    print(
        f"DGP Best fit (chi2_min = {chi_min:.2f}): "
        f"Omega_m = {om_min:.3f} +{om_err_plus:.3f} / -{om_err_minus:.3f}, "
        f"alpha = {alpha_min:.3f} +{alpha_err_plus:.3f} / -{alpha_err_minus:.3f}"
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    contour = ax.contourf(Om_grid, Alpha_grid, Chi2_grid, levels=50, cmap="viridis")
    levels = [chi_min + 2.30, chi_min + 6.18, chi_min + 11.83]
    cs = ax.contour(
        Om_grid,
        Alpha_grid,
        Chi2_grid,
        levels=levels,
        colors="white",
        linestyles=["-", "--", ":"],
        linewidths=1.5,
    )
    ax.clabel(
        cs,
        inline=True,
        fontsize=10,
        fmt={levels[0]: r"$1\sigma$", levels[1]: r"$2\sigma$", levels[2]: r"$3\sigma$"},
    )
    ax.axhline(0.0, color="cyan", linestyle="--", lw=1.0, label=r"$\Lambda$CDM ($\alpha = 0$)")
    ax.axhline(1.0, color="orange", linestyle="--", lw=1.0, label=r"DGP ($\alpha = 1$)")
    ax.scatter(
        [om_min],
        [alpha_min],
        color="yellow",
        edgecolors="black",
        s=120,
        marker="*",
        zorder=10,
        label=rf"Min $\tilde{{\chi}}^2$ ($\Omega_m={om_min:.2f}, \alpha={alpha_min:.2f}$)",
    )
    cbar = fig.colorbar(contour, ax=ax)
    cbar.set_label(r"Marginalized $\tilde{\chi}^2(\Omega_m, \alpha)$", fontsize=12)
    ax.set_xlabel(r"Matter Density ($\Omega_m$)", fontsize=12)
    ax.set_ylabel(r"DGP Parameter ($\alpha$)", fontsize=12)
    ax.set_title(r"Marginalized $\chi^2$ Contour Plot over $(\Omega_m, \alpha)$", fontsize=14)
    ax.legend(frameon=True)
    fig.savefig("DGP_marginalized_chi2_contour.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)

    return Om_grid, Alpha_grid, Chi2_grid, chi_min, om_min, alpha_min


