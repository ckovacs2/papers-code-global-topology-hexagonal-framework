import numpy as np
from models import AbstractPersistenceModel
import matplotlib.pyplot as plt
from plotters import fs_x, fs_y
from models import SSFModel, SSFRunResult, ConfigModel
from collections.abc import Mapping
from shape_construction import  _construct_reference
from pathlib import Path

def _addifier(config: ConfigModel, grid_size:int, scaled:bool) -> Path:
    ssf_dir = config.data_dir / "ssfs"
    ssf_dir.mkdir(exist_ok=True, parents=True)

    trial_string = f"trial={config.trial}"
    grid_size_string = f"grid_size={grid_size}"
    scaled_string = f"scaled={scaled}"
    noise_string=  f"noise={config.noise_level:.1e}"
    apply_noise_to_string = f"applyto={config.apply_noise_to:.2f}"
    return ssf_dir / f"ssf_{trial_string}_{grid_size_string}_{noise_string}_{apply_noise_to_string}_{scaled_string}.npz"


def _save_ssf_result_npz(file_path: Path, model: SSFRunResult) -> None:
    def _coerce_ssf_model(entry: SSFModel | dict) -> SSFModel:
        if isinstance(entry, SSFModel):
            return entry
        if isinstance(entry, dict):
            return SSFModel(**entry)
        raise TypeError(f"Unsupported SSF model type: {type(entry)}")

    payload: dict[str, np.ndarray] = {}
    distances = model.distances
    ssf_models = model.ssf_models or {"twisted": {}, "untwisted": {}}

    angles = np.array(sorted(distances.keys()), dtype=float)
    payload["angles"] = angles

    for i, angle in enumerate(angles):
        key = f"a{i}"
        angle_f = float(angle)
        payload[f"dist_{key}"] = np.array(distances[angle_f], dtype=float)

        for kind in ("twisted", "untwisted"):
            current = _coerce_ssf_model(ssf_models[kind][angle_f])
            payload[f"{kind}_{key}_S"] = current.S
            payload[f"{kind}_{key}_kx"] = current.kx
            payload[f"{kind}_{key}_ky"] = current.ky
            payload[f"{kind}_{key}_Lx"] = np.array(current.Lx, dtype=float)
            payload[f"{kind}_{key}_Ly"] = np.array(current.Ly, dtype=float)
            payload[f"{kind}_{key}_grid_size"] = np.array(current.grid_size, dtype=int)

    np.savez_compressed(file=file_path, **payload) #type:ignore


def _load_ssf_result_npz(file_path: Path) -> SSFRunResult:
    with np.load(file_path, allow_pickle=False) as npz:
        angles = npz["angles"].astype(float)
        distances: dict[float, float] = {}
        twisted: dict[float, SSFModel] = {}
        untwisted: dict[float, SSFModel] = {}

        for i, angle in enumerate(angles):
            key = f"a{i}"
            angle_f = float(angle)
            distances[angle_f] = float(npz[f"dist_{key}"])

            for kind, bucket in (("twisted", twisted), ("untwisted", untwisted)):
                bucket[angle_f] = SSFModel(
                    S=npz[f"{kind}_{key}_S"],
                    kx=npz[f"{kind}_{key}_kx"],
                    ky=npz[f"{kind}_{key}_ky"],
                    Lx=float(npz[f"{kind}_{key}_Lx"]),
                    Ly=float(npz[f"{kind}_{key}_Ly"]),
                    grid_size=int(npz[f"{kind}_{key}_grid_size"]),
                )

    return SSFRunResult(
        distances=distances,
        ssf_models={"twisted": twisted, "untwisted": untwisted},
    )

def static_structure_factor(
    points, 
    n=1024,
    subtract_mean=True, 
    bounds=None, 
    L=None,
    return_kvecs=False
): 
    pts = np.asarray(points, dtype=float) 
    if pts.ndim != 2 or pts.shape[1] != 2: 
        raise ValueError("points must have shape (N, 2)") 
    if bounds is not None and L is not None:
        raise ValueError("Pass either bounds or L, not both.")
    
    if bounds is not None:
        xmin, xmax, ymin, ymax = bounds
        Lx = xmax-xmin
        Ly = ymax-ymin

    elif L is not None:
        xmin, xmax = -L, L
        ymin, ymax = -L, L
        Lx = Ly = 2*L
    else:
        xmin, ymin = pts.min(axis=0)
        xmax, ymax = pts.max(axis=0)
        if xmax==xmin: xmax=xmin + 1.
        if ymax==ymin: ymax=ymin + 1.

        Lx=xmax-xmin
        Ly=ymax-ymin
        if Lx==0:
            Lx=1.
            xmax = xmin + Lx
        if Ly==0:
            Ly =1. 
            ymax=ymin+Ly
        
    # Map points to grid indices 
    x = pts[:, 0] 
    y = pts[:, 1] 
    ix = np.floor((x - xmin) / Lx * n).astype(int) 
    iy = np.floor((y - ymin) / Ly * n).astype(int) 
    
    # Keep points inside bounds 
    mask = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n) 
    ix = ix[mask]
    iy = iy[mask] 
    
    # Density grid 
    rho = np.zeros((n, n), dtype=float) 
    np.add.at(rho, (ix, iy), 1.0) 
    if subtract_mean: 
        rho -= rho.mean() 
        
    # FFT and power spectrum
    rho_k = np.fft.fftn(rho) 
    power = np.abs(rho_k)**2 
    
    # Normalization: match S(k) = (1/N) |sum exp(ik r)|^2 approximately. 
    # Grid/FFT introduces scaling factors; this normalization is practical and stable for comparisons. 
    N = max(len(ix), 1) 
    S = power / (N ** 2)
    # Build k axes in radians per unit length
    dx = Lx / n
    dy = Ly / n

    kx = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(n, d=dy)
    # Center k=0
    S = np.fft.fftshift(S)
    kx = np.fft.fftshift(kx)
    ky = np.fft.fftshift(ky)

    if return_kvecs:
        return kx, ky, S, (Lx, Ly)
    return S

def _get_ssf_vector(S:np.ndarray, kx:np.ndarray, ky:np.ndarray, Lx:float, Ly:float):
    Svec = np.log1p(S)
    untwisted_QX, untwisted_QY = np.meshgrid(kx,ky, indexing='ij')
    mask = np.sqrt(untwisted_QX**2 + untwisted_QY**2) > (2 * np.pi / max(Lx, Ly))
    Svec = Svec[mask]
    Svec /= np.linalg.norm(Svec)
    return Svec

def _run_same_scale(
    moires: dict[float, np.ndarray],
    grid_size: int,
    bounds: list[float] | None = None,
    L: float | None = None,
    enforce_common_grid:bool = True,
    plot_ssfs:bool = False
) -> SSFRunResult:
        
    returns: dict[float, SSFModel] = {}
    dists: dict[float, float] = {}
    zeros: dict[float, SSFModel] = {}
    run_bounds = bounds
    run_L = L
    if enforce_common_grid and run_bounds is None:
        all_pts = np.vstack([np.asarray(m, dtype=float) for m in moires.values()])
        xmin, ymin = all_pts.min(axis=0)
        xmax, ymax = all_pts.max(axis=0)
        if xmax == xmin:
            xmax = xmin + 1.0
        if ymax == ymin:
            ymax = ymin + 1.0
        run_bounds = [xmin, xmax, ymin, ymax]
        # Once explicit bounds are set, L should not be used.
        run_L = None

    untwisted_points = moires[0]
    u_kx, u_ky, u_S, (u_Lx, u_Ly) = static_structure_factor(
        points=untwisted_points,
        n=grid_size,
        L=run_L,
        bounds=run_bounds,
        return_kvecs=True
    )
    u_Svec = _get_ssf_vector(u_S, u_kx, u_ky, u_Lx, u_Ly)

    for angle, moire in moires.items():
        if angle == 0:
            continue

        t_kx, t_ky, t_S, (t_Lx, t_Ly) = static_structure_factor(
            points=moire,
            n=grid_size,
            L=run_L,
            bounds=run_bounds,
            return_kvecs=True
        )

        if plot_ssfs:
            fig, ax = plt.subplots(1, 2, figsize = (2*fs_x, fs_y), sharex=True, sharey=True)
            im = ax[0].imshow(u_S, aspect="auto", cmap="hot")
            ax[0].set_title("Untwisted")
            plt.colorbar(im, ax=ax[0])

            im = ax[1].imshow(t_S, aspect="auto", cmap="hot")
            ax[1].set_title(f"Twisted at {angle}")
            plt.colorbar(im, ax=ax[1])
            plt.show()

        t_Svec = _get_ssf_vector(t_S, t_kx, t_ky, t_Lx, t_Ly)

        zeros[angle] = SSFModel(
            S=u_S,
            kx=u_kx,
            ky=u_ky,
            Lx=u_Lx,
            Ly=u_Ly,
            grid_size=grid_size
        )

        returns[angle] = SSFModel(
            S=t_S,
            kx=t_kx,
            ky=t_ky,
            Lx=t_Lx,
            Ly=t_Ly,
            grid_size=grid_size
        )

        dist = np.linalg.norm(u_Svec - t_Svec).item()
        dists[angle] = dist

    return SSFRunResult(
        distances=dists, 
        ssf_models={
            "twisted": returns, 
            "untwisted": zeros
        }
    )

def _run_scale_to_same_size(
    moires: dict[float, np.ndarray],
    grid_size: int,
    L_dict: dict[float, float],
    bond_length: float,
    config: ConfigModel,
    plot_ssfs: bool = False,
    overwrite:bool = False
) -> SSFRunResult:
    returns: dict[float, SSFModel] = dict()

    file_path = _addifier(config, grid_size, scaled=True)
    if file_path.exists() and not overwrite:
        print(f"{file_path} exists. Loading now...")
        return _load_ssf_result_npz(file_path)
        
    print(f"{file_path} does not exist. Running now...")
    dists: dict[float, float] = {}
    zeros: dict[float, SSFModel] = {}
    for angle, moire in moires.items():
        if angle == 0:
            continue

        L = L_dict[angle]

        t_kx, t_ky, t_S, (t_Lx, t_Ly) = static_structure_factor(
            points=moire,
            n=grid_size,
            L=L,
            return_kvecs=True
        )

        t_Svec = _get_ssf_vector(t_S, t_kx, t_ky, t_Lx, t_Ly)            
        # construct reference based on the L
        ref_moire = _construct_reference(L, bond_length=bond_length)
        u_kx, u_ky, u_S, (u_Lx, u_Ly) = static_structure_factor(
            points=ref_moire,
            n=grid_size,
            L=L,
            return_kvecs=True
        )

        u_Svec = _get_ssf_vector(u_S, u_kx, u_ky, u_Lx, u_Ly)

        returns[angle] = SSFModel(
            S=t_S, kx=t_kx, ky=t_ky,
            Lx=t_Lx, Ly=t_Ly,
            grid_size=grid_size
        )

        zeros[angle] = SSFModel(
            S=u_S, kx=u_kx, ky=u_ky,
            Lx=u_Lx, Ly=u_Ly,
            grid_size=grid_size
        )

        if plot_ssfs:
            fig, ax = plt.subplots(1, 2, figsize = (2*fs_x, fs_y), sharex=True, sharey=True)
            im = ax[0].imshow(u_S, aspect="auto", cmap="hot")
            ax[0].set_title("Untwisted")
            plt.colorbar(im, ax=ax[0])

            im = ax[1].imshow(t_S, aspect="auto", cmap="hot")
            ax[1].set_title(f"Twisted at {angle}")
            plt.colorbar(im, ax=ax[1])
            plt.show()
        
        dist = np.linalg.norm(u_Svec - t_Svec).item()
        dists[angle] = dist

    model = SSFRunResult(
        distances=dists,
        ssf_models={"twisted": returns, "untwisted": zeros}
    )

    print(f"Saving {file_path} now...\n")
    _save_ssf_result_npz(file_path, model)

    return model

def _run_once(
    moires: dict[float, np.ndarray],
    grid_size: int,
    bond_length:float,
    L_dict: dict[float, float],
    config: ConfigModel,
    bounds: list[float] | None = None,
    enforce_common_grid:bool = True,
    plot_ssfs: bool = False,
    scale_to_same_size:bool = False,
    overwrite:bool = False
) -> SSFRunResult:
    if not moires: raise ValueError("moires is empty")
    
    
    if scale_to_same_size:
        return _run_scale_to_same_size(
            moires=moires,
            grid_size=grid_size,
            L_dict=L_dict,
            plot_ssfs=plot_ssfs,
            bond_length=bond_length,
            config=config,
            overwrite=overwrite
        )
    else:
        return _run_same_scale(
            moires=moires,
            grid_size=grid_size,
            bounds=bounds,
            enforce_common_grid=enforce_common_grid,
            plot_ssfs=plot_ssfs
        )

def calculate_ssf_across_angles(
    pipelines: Mapping[int, AbstractPersistenceModel],
    config: dict[int, ConfigModel],
    grid_size: int = 256,
    plot_ssfs: bool = False,
    bounds:list[float] | None = None,
    enforce_common_grid: bool = True,
    scale_to_same_size:bool = False,
    overwrite:bool = False
) -> dict[int, SSFRunResult]:

    ssf_dict = {
        trial: _run_once(
            moires=pipeline.moires,
            grid_size=grid_size,
            L_dict=pipeline.L_dict,
            plot_ssfs=plot_ssfs,
            bounds=bounds,
            enforce_common_grid=enforce_common_grid,
            bond_length=pipeline.bond_length,
            scale_to_same_size=scale_to_same_size,
            config=config[trial],
            overwrite=overwrite
        )
        for trial, pipeline in pipelines.items()
    }
    return ssf_dict
