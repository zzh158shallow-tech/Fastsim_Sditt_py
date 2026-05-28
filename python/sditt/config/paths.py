from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    """Filesystem locations used by the first-stage Python readers."""

    root: Path
    matlab_dir: Path
    profile_dir: Path
    portable_dir: Path | None = None

    @classmethod
    def from_repo_root(cls, root: str | Path | None = None, *, use_portable: bool = True) -> "ProjectPaths":
        repo_root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
        repo_root = repo_root.resolve()
        portable_dir = repo_root / "python" / "data" / "portable"
        if use_portable and (portable_dir / "manifest.json").exists():
            return cls(
                root=repo_root,
                matlab_dir=portable_dir,
                profile_dir=portable_dir / "WRProfile-07(009)-1_18",
                portable_dir=portable_dir,
            )
        matlab_dir = repo_root / "SDITT-RW-FT-250728"
        return cls(
            root=repo_root,
            matlab_dir=matlab_dir,
            profile_dir=matlab_dir / "WRProfile-07(009)-1_18",
            portable_dir=portable_dir,
        )

    @property
    def modal_turnout_mat(self) -> Path:
        if self._using_portable:
            return self.matlab_dir / "mat" / "Mat_FT_S8b.npz"
        return self.matlab_dir / "Mat_FT_S8b.mat"

    @property
    def rail_pro_mat(self) -> Path:
        if self._using_portable:
            return self.matlab_dir / "mat" / "RailPro.npz"
        return self.matlab_dir / "RailPro.mat"

    @property
    def baseplate_pro_mat(self) -> Path:
        if self._using_portable:
            return self.matlab_dir / "mat" / "BaseplatePro.npz"
        return self.matlab_dir / "BaseplatePro.mat"

    @property
    def default_vehicle_parameters(self) -> Path:
        if self._using_portable:
            return self.matlab_dir / "vehicle" / "Par_Vehicle_CRH380A_v6.json"
        return self.matlab_dir / "Par_Vehicle_CRH380A_v6.m"

    @property
    def wheel_profile_dir(self) -> Path:
        return self.profile_dir / "wheel"

    @property
    def turnout_mileage_dir(self) -> Path:
        return self.profile_dir / "07(009)-Mileage"

    @property
    def _using_portable(self) -> bool:
        return self.portable_dir is not None and self.matlab_dir == self.portable_dir
