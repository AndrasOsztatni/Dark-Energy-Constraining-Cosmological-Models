import matplotlib.pyplot as plt
import numpy as np

from constants import H0, OMEGA_M_VALUES, Z_GRID, ALPHA_VALUES
from functions import (
    distance_modulus,
    luminosity_distance,
    processing_data,
    union_chi2,
    union_marginalized_chi2,
    generalized_hubble_parameter,
    union_marginalized_chi2_dgp
)


def main():
    plt.style.use(
        "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    for omega_m in OMEGA_M_VALUES:
        ax.plot(Z_GRID, generalized_hubble_parameter(Z_GRID, omega_m, 0.0 ,H0), label=rf"$\Omega_m = {omega_m}$")
    ax.set_xlabel("Redshift ($z$)", fontsize=12)
    ax.set_ylabel("Hubble Parameter $H(z)$ [km/s/Mpc]", fontsize=12)
    ax.set_title("Hubble Parameter vs. Redshift", fontsize=14)
    ax.legend(frameon=True)
    fig.savefig("Hubble_Parameter_depending_on_Redshift.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    d_l_results = []
    for omega_m in OMEGA_M_VALUES:
        d_l = luminosity_distance(Z_GRID, omega_m, H0, 0)
        d_l_results.append(d_l)
        ax.plot(Z_GRID, d_l, label=rf"$\Omega_m = {omega_m}$")
    ax.set_xlabel("Redshift ($z$)", fontsize=12)
    ax.set_ylabel("Luminosity Distance $d_L$ [Mpc]", fontsize=12)
    ax.set_title("Luminosity Distance vs. Redshift", fontsize=14)
    ax.legend(frameon=True)
    fig.savefig("Luminosity_distance.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, omega_m in enumerate(OMEGA_M_VALUES):
        mu = distance_modulus(d_l_results[i])
        ax.plot(Z_GRID, mu, label=rf"$\Omega_m = {omega_m}$")
    ax.set_xlabel("Redshift ($z$)", fontsize=12)
    ax.set_ylabel(r"Distance Modulus $\mu$", fontsize=12)
    ax.set_title("Distance Modulus vs. Redshift", fontsize=14)
    ax.legend(frameon=True)
    fig.savefig("Distance_modulus.pdf", bbox_inches="tight")
    plt.close(fig)

    z_obs, mu_obs, mu_err = processing_data()
    Om_grid, H0_grid, Chi2_grid, chi_min, om_min, h0_min = union_chi2(z_obs, mu_obs, mu_err)
    union_marginalized_chi2(z_obs, mu_obs, mu_err, 0.0)

    fig = plt.figure(figsize=(10, 7))
    ax3d = fig.add_subplot(111, projection="3d", computed_zorder=False)
    surf = ax3d.plot_surface(
        Om_grid,
        H0_grid,
        Chi2_grid,
        cmap="viridis",
        edgecolor="none",
        alpha=0.85,
        antialiased=True,
        zorder=1,
    )
    cbar3d = fig.colorbar(surf, ax=ax3d, shrink=0.6, pad=0.1)
    cbar3d.set_label(r"$\chi^2$", fontsize=12)
    z_offset = 0.03 * (np.max(Chi2_grid) - chi_min)
    ax3d.scatter(
        [om_min],
        [h0_min],
        [chi_min + z_offset],
        edgecolor="black",
        s=150,
        marker="*",
        zorder=10,
        depthshade=False,
        alpha=1.0,
        label=rf"Min $\chi^2 = {chi_min:.1f}$ ($\Omega_m={om_min:.2f}, H_0={h0_min:.1f}$)",
    )
    ax3d.set_xlabel(r"Matter Density ($\Omega_m$)", fontsize=11, labelpad=10)
    ax3d.set_ylabel(r"Hubble Constant ($H_0$) [km/s/Mpc]", fontsize=11, labelpad=10)
    ax3d.set_zlabel(r"$\chi^2$", fontsize=11, labelpad=10)
    ax3d.set_title(r"3D $\chi^2$ Surface over $(\Omega_m, H_0)$", fontsize=14)
    ax3d.view_init(elev=15, azim=5)
    ax3d.legend(loc="upper left")
    fig.savefig("Chi2_3D_surface.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)

    d_l_bestfit = luminosity_distance(Z_GRID, om_min, h0_min, 0)
    mu_bestfit = distance_modulus(d_l_bestfit)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(
        z_obs,
        mu_obs,
        yerr=mu_err,
        fmt="o",
        color="tab:blue",
        ecolor="gray",
        elinewidth=1.0,
        capsize=3,
        linestyle="None",
        label="Observations",
        zorder=1,
    )
    ax.plot(
        Z_GRID,
        mu_bestfit,
        label=rf"Best Fit: $\Omega_m = {om_min:.5f}, H_0 = {h0_min:.5f}$",
        color="red",
        zorder=10,
    )
    ax.set_xlabel(r"Redshift $(z)$", fontsize=12)
    ax.set_ylabel(r"Distance Modulus $(\mu)$", fontsize=12)
    ax.set_title("Union 2.1 Dataset Redshift vs. Distance Modulus with Errors and Best Fit", fontsize=14)
    ax.legend(frameon=True)
    ax.grid(True)
    fig.savefig("Union2.1dataset_w_bestfit.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for alpha in ALPHA_VALUES:
        ax.plot(Z_GRID, generalized_hubble_parameter(Z_GRID, OMEGA_M_VALUES[1], alpha, H0), label=rf"$\alpha = {alpha}$")
    ax.set_xlabel("Redshift ($z$)", fontsize=12)
    ax.set_ylabel("DGP Hubble Parameter $H(z)$ [km/s/Mpc]", fontsize=12)
    ax.set_title("Hubble Parameter vs. Redshift in DGP Cosmology", fontsize=14)
    ax.legend(frameon=True)
    fig.savefig("DGP_Hubble_Parameter_depending_on_Redshift.pdf", bbox_inches="tight")
    plt.close(fig)

    Om_grid, Alpha_grid, Chi2_grid, chi_min, om_min, alpha_min = union_marginalized_chi2_dgp(z_obs, mu_obs, mu_err)
    print("All plots successfully generated and saved as PDFs!")


if __name__ == "__main__":
    main()