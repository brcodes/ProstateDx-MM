"""Synthetic bpMRI phantoms and fixture writers (MHA and DICOM). Unit tests use only these.

A phantom is defined analytically in LPS physical space (mm): an elliptic-cylinder "body", an
ellipsoid "gland" and a spherical "lesion". Each sequence samples it on its own grid, so
geometry variants (oblique slices, mismatched fields of view, off-center glands, different
spacings) fall out naturally. Variants covered (CLAUDE.md WS2):

* multi-b-value DWI (``dwi_b_values``), with or without an acquired HBV (``hbv_present``);
* vendor ADC units (``adc_units``: 1e-6 mm^2/s like PI-CAI, 1e-3 mm^2/s, or mm^2/s);
* mismatched fields of view (``dwi_fov_scale``, ``dwi_center_offset_mm``);
* mis-ordered slices (the DICOM writer's ``shuffle`` option);
* vendor-specific b-value tags (standard, Siemens, GE, Philips).

Signal model: T2 = constant per tissue; DWI S(b) = S0 * exp(-b * ADC); ADC per tissue. Noise is
multiplicative Gaussian from a seeded generator, and values are rounded to integers (as a
scanner stores them) unless the ADC unit forces floats.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import numpy as np
import SimpleITK as sitk

from prostatedx.io.study import RawStudy

AdcUnit = Literal["1e-6 mm2/s", "1e-3 mm2/s", "mm2/s"]
BValueTag = Literal["standard", "siemens", "ge", "philips"]

#: Scale from canonical ADC units (1e-6 mm^2/s, PI-CAI) to each vendor unit.
ADC_UNIT_SCALE: dict[str, float] = {"1e-6 mm2/s": 1.0, "1e-3 mm2/s": 1e-3, "mm2/s": 1e-6}
#: A fake PI-CAI-style key that is not in any official fold.
SYNTHETIC_KEY = "999990_1999990"

# tissue classes
_BG, _BODY, _GLAND, _LESION = 0, 1, 2, 3
_T2 = np.array([0.0, 300.0, 500.0, 250.0])
_S0 = np.array([0.0, 800.0, 900.0, 1000.0])
_ADC_1E6 = np.array([0.0, 1800.0, 1300.0, 700.0])  # canonical units, 1e-6 mm^2/s


@dataclass(frozen=True)
class Grid:
    """An image grid. Sizes and spacings in SimpleITK (x, y, z) order; mm; LPS."""

    size_xyz: tuple[int, int, int]
    spacing_xyz: tuple[float, float, float]
    origin: tuple[float, float, float]
    direction: tuple[float, ...]  # 9 values, row-major 3x3, columns = axis directions

    def empty(self, pixel_type: int = sitk.sitkFloat32) -> sitk.Image:
        """A zero image on this grid."""
        img = sitk.Image(list(self.size_xyz), pixel_type)
        img.SetSpacing(self.spacing_xyz)
        img.SetOrigin(self.origin)
        img.SetDirection(self.direction)
        return img

    def physical_coords(self) -> np.ndarray:
        """LPS coordinates (mm) of every voxel centre, shape (z, y, x, 3)."""
        nx, ny, nz = self.size_xyz
        sx, sy, sz = self.spacing_xyz
        k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
        idx = np.stack([i * sx, j * sy, k * sz], axis=-1).astype(np.float64)
        d = np.asarray(self.direction, dtype=np.float64).reshape(3, 3)
        out: np.ndarray = np.asarray(self.origin) + idx @ d.T
        return out


def rotation(z_deg: float = 0.0, x_deg: float = 0.0) -> tuple[float, ...]:
    """Direction matrix (row-major) = Rz(z_deg) @ Rx(x_deg). x_deg tilts the slices."""
    cz, sz_ = math.cos(math.radians(z_deg)), math.sin(math.radians(z_deg))
    cx, sx_ = math.cos(math.radians(x_deg)), math.sin(math.radians(x_deg))
    rz = np.array([[cz, -sz_, 0], [sz_, cz, 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, cx, -sx_], [0, sx_, cx]])
    # rounding drops denormal/1e-17 entries that make ITK treat the matrix as non-orthonormal
    return tuple(round(float(v), 12) + 0.0 for v in (rz @ rx).ravel())


def centered_grid(
    center_mm: Sequence[float],
    size_xyz: Sequence[int],
    spacing_xyz: Sequence[float],
    direction: Sequence[float] = (1, 0, 0, 0, 1, 0, 0, 0, 1),
) -> Grid:
    """A grid whose geometric centre is ``center_mm``."""
    d = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    half = (np.asarray(size_xyz) - 1) * np.asarray(spacing_xyz) / 2.0
    origin = np.asarray(center_mm, dtype=np.float64) - d @ half
    return Grid(
        size_xyz=(int(size_xyz[0]), int(size_xyz[1]), int(size_xyz[2])),
        spacing_xyz=(float(spacing_xyz[0]), float(spacing_xyz[1]), float(spacing_xyz[2])),
        origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        direction=tuple(float(v) for v in direction),
    )


@dataclass(frozen=True)
class PhantomSpec:
    """Parameters of a synthetic study. Physical units are mm and s/mm^2."""

    seed: int = 0
    key: str = SYNTHETIC_KEY
    gland_center_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gland_radii_mm: tuple[float, float, float] = (22.0, 18.0, 15.0)  # x, y, z (~25 mL)
    lesion_offset_mm: tuple[float, float, float] = (8.0, 6.0, 0.0)  # from the gland centre
    lesion_radius_mm: float = 5.0
    body_radii_mm: tuple[float, float] = (90.0, 70.0)  # elliptic cylinder along z
    noise_sd: float = 0.02  # multiplicative
    # T2W grid (centred on the scanner isocentre, not on the gland)
    t2w_size_xyz: tuple[int, int, int] = (192, 192, 24)
    t2w_spacing_xyz: tuple[float, float, float] = (0.6, 0.6, 3.0)
    t2w_rotation_z_deg: float = 0.0
    t2w_tilt_x_deg: float = 0.0
    # DWI/ADC grid
    dwi_size_xyz: tuple[int, int, int] = (64, 64, 20)
    dwi_spacing_xyz: tuple[float, float, float] = (2.0, 2.0, 3.6)
    dwi_fov_scale: float = 1.0  # < 1 shrinks the DWI field of view (mismatched FOV)
    dwi_center_offset_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    dwi_b_values: tuple[float, ...] = (50.0, 400.0, 800.0)
    hbv_present: bool = True  # acquired / scanner-computed b=1400 image
    hbv_b_value: float = 1400.0
    adc_units: AdcUnit = "1e-6 mm2/s"
    manufacturer: str = "SIEMENS"
    field_strength_t: float = 3.0

    def with_(self, **changes: object) -> PhantomSpec:
        """Return a copy with fields changed."""
        return replace(self, **changes)  # type: ignore[arg-type]


@dataclass
class SyntheticStudy:
    """A rendered phantom: images on their own grids plus ground-truth masks on the T2W grid."""

    spec: PhantomSpec
    t2w: sitk.Image
    adc: sitk.Image
    hbv: sitk.Image | None
    dwi: dict[float, sitk.Image]
    gland: sitk.Image  # uint8, T2W grid
    lesion: sitk.Image  # uint8, T2W grid
    meta: dict[str, object] = field(default_factory=dict)

    def raw(self) -> RawStudy:
        """The study as the MHA reader would return it."""
        return RawStudy(
            key=self.spec.key,
            t2w=self.t2w,
            adc=self.adc,
            hbv=self.hbv,
            source="synthetic",
            meta={"manufacturer": self.spec.manufacturer, "hbv_source": "acquired"},
        )


def _tissue(spec: PhantomSpec, xyz: np.ndarray) -> np.ndarray:
    gc = np.asarray(spec.gland_center_mm)
    rel = xyz - gc
    gl = ((rel / np.asarray(spec.gland_radii_mm)) ** 2).sum(-1) <= 1.0
    body = ((xyz[..., :2] / np.asarray(spec.body_radii_mm)) ** 2).sum(-1) <= 1.0
    les_c = gc + np.asarray(spec.lesion_offset_mm)
    les = ((xyz - les_c) ** 2).sum(-1) <= spec.lesion_radius_mm**2
    t = np.full(xyz.shape[:-1], _BG, dtype=np.int8)
    t[body] = _BODY
    t[body & gl] = _GLAND
    t[body & gl & les] = _LESION
    return t


def _image(arr: np.ndarray, grid: Grid) -> sitk.Image:
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(grid.spacing_xyz)
    img.SetOrigin(grid.origin)
    img.SetDirection(grid.direction)
    return img


def make_phantom(spec: PhantomSpec | None = None) -> SyntheticStudy:
    """Render a synthetic study (deterministic for a given ``spec``)."""
    spec = spec or PhantomSpec()
    rng = np.random.default_rng(spec.seed)

    def noisy(x: np.ndarray) -> np.ndarray:
        out: np.ndarray = x * (1.0 + spec.noise_sd * rng.standard_normal(x.shape))
        return out

    t2_grid = centered_grid(
        (0.0, 0.0, 0.0),
        spec.t2w_size_xyz,
        spec.t2w_spacing_xyz,
        rotation(spec.t2w_rotation_z_deg, spec.t2w_tilt_x_deg),
    )
    t_t2 = _tissue(spec, t2_grid.physical_coords())
    t2 = np.rint(noisy(_T2[t_t2])).astype(np.float32)

    dwi_size = tuple(
        max(2, round(n * spec.dwi_fov_scale)) if i < 2 else n
        for i, n in enumerate(spec.dwi_size_xyz)
    )
    dwi_grid = centered_grid(
        spec.dwi_center_offset_mm,
        dwi_size,
        spec.dwi_spacing_xyz,
        rotation(spec.t2w_rotation_z_deg, spec.t2w_tilt_x_deg),
    )
    t_dwi = _tissue(spec, dwi_grid.physical_coords())
    adc_canon = np.rint(noisy(_ADC_1E6[t_dwi]))
    adc_vendor = (adc_canon * ADC_UNIT_SCALE[spec.adc_units]).astype(np.float32)

    def dwi_at(b: float) -> np.ndarray:
        s = _S0[t_dwi] * np.exp(-b * _ADC_1E6[t_dwi] * 1e-6)
        return np.rint(noisy(s)).astype(np.float32)

    dwi = {float(b): _image(dwi_at(b), dwi_grid) for b in spec.dwi_b_values}
    hbv = _image(dwi_at(spec.hbv_b_value), dwi_grid) if spec.hbv_present else None

    return SyntheticStudy(
        spec=spec,
        t2w=_image(t2, t2_grid),
        adc=_image(adc_vendor, dwi_grid),
        hbv=hbv,
        dwi=dwi,
        gland=_image((t_t2 >= _GLAND).astype(np.uint8), t2_grid),
        lesion=_image((t_t2 == _LESION).astype(np.uint8), t2_grid),
        meta={"gland_volume_ml": 4.0 / 3.0 * math.pi * float(np.prod(spec.gland_radii_mm)) / 1e3},
    )


# ----------------------------------------------------------------------------- MHA writer


def write_picai_layout(
    study: SyntheticStudy, images_dir: Path, gland_dir: Path | None = None
) -> dict[str, Path]:
    """Write a study in the PI-CAI archive layout.

    ``<images_dir>/<patient_id>/<key>_{t2w,adc,hbv}.mha`` and, if ``gland_dir`` is given,
    ``<gland_dir>/<key>.nii.gz`` (the Bosma22b whole-gland mask layout).
    """
    pid = study.spec.key.split("_")[0]
    out: dict[str, Path] = {}
    images: Mapping[str, sitk.Image | None] = {"t2w": study.t2w, "adc": study.adc, "hbv": study.hbv}
    for seq, img in images.items():
        if img is None:
            continue
        p = images_dir / pid / f"{study.spec.key}_{seq}.mha"
        p.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(img, str(p), useCompression=True)
        out[seq] = p
    if gland_dir is not None:
        gland_dir.mkdir(parents=True, exist_ok=True)
        p = gland_dir / f"{study.spec.key}.nii.gz"
        sitk.WriteImage(study.gland, str(p), useCompression=True)
        out["gland"] = p
    return out


# --------------------------------------------------------------------------- DICOM writer


def _uid(*parts: object) -> str:
    from pydicom.uid import generate_uid

    return str(generate_uid(entropy_srcs=[str(p) for p in parts]))


def write_dicom_series(
    volumes: Sequence[tuple[float | None, sitk.Image]],
    out_dir: Path,
    *,
    series_description: str,
    study_uid: str,
    series_number: int,
    image_type: Sequence[str] = ("ORIGINAL", "PRIMARY", "M", "ND"),
    manufacturer: str = "SIEMENS",
    field_strength_t: float = 3.0,
    b_value_tag: BValueTag = "standard",
    rescale_slope: float = 1.0,
    shuffle: bool = False,
    seed: int = 0,
) -> list[Path]:
    """Write one MR series (one or more same-grid volumes, e.g. b-values) as DICOM files.

    Stored pixel values are ``round(value / rescale_slope)`` as int16, so non-integer inputs
    (e.g. ADC in mm^2/s) need a small ``rescale_slope``. With ``shuffle`` the file names and
    InstanceNumbers are permuted, so readers must sort by ImagePositionPatient.
    Identifiers are synthetic (PatientName ``Synthetic^Phantom``).
    """
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage

    out_dir.mkdir(parents=True, exist_ok=True)
    series_uid = _uid(study_uid, series_number, series_description)
    for_uid = _uid(study_uid, "frame-of-reference")
    slices: list[tuple[float | None, int, sitk.Image]] = []
    for b, vol in volumes:
        for k in range(vol.GetSize()[2]):
            slices.append((b, k, vol))
    order = list(range(len(slices)))
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    paths: list[Path] = []
    for file_no, s_idx in enumerate(order):
        b, k, vol = slices[s_idx]
        d = np.asarray(vol.GetDirection()).reshape(3, 3)
        sx, sy, sz = vol.GetSpacing()
        ipp = np.asarray(vol.GetOrigin()) + d[:, 2] * k * sz
        arr = sitk.GetArrayViewFromImage(vol)[k]
        stored = np.rint(np.asarray(arr, dtype=np.float64) / rescale_slope).astype(np.int16)

        ds = Dataset()
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = _uid(series_uid, s_idx)
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = for_uid
        ds.Modality = "MR"
        ds.PatientName = "Synthetic^Phantom"
        ds.PatientID = "SYNTHETIC"
        ds.PatientAge = "065Y"
        ds.StudyDate = "20000101"
        ds.Manufacturer = manufacturer
        ds.MagneticFieldStrength = field_strength_t
        ds.SeriesDescription = series_description
        ds.SeriesNumber = series_number
        ds.ImageType = list(image_type)
        ds.InstanceNumber = file_no + 1
        ds.ImagePositionPatient = [f"{v:.6f}" for v in ipp]
        ds.ImageOrientationPatient = [f"{v:.8f}" for v in (*d[:, 0], *d[:, 1])]
        ds.PixelSpacing = [f"{sy:.6f}", f"{sx:.6f}"]  # row spacing (y), column spacing (x)
        ds.SliceThickness = f"{sz:.6f}"
        ds.SpacingBetweenSlices = f"{sz:.6f}"
        ds.Rows, ds.Columns = int(arr.shape[0]), int(arr.shape[1])
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 16, 15
        ds.PixelRepresentation = 1
        ds.RescaleSlope = f"{rescale_slope:.10g}"
        ds.RescaleIntercept = "0"
        ds.PixelData = stored.tobytes()
        if b is not None:
            if b_value_tag == "standard":
                ds.add_new((0x0018, 0x9087), "FD", float(b))
            elif b_value_tag == "siemens":
                ds.add_new((0x0019, 0x0010), "LO", "SIEMENS MR HEADER")
                ds.add_new((0x0019, 0x100C), "IS", str(int(b)))
            elif b_value_tag == "ge":
                ds.add_new((0x0043, 0x0010), "LO", "GEMS_PARM_01")
                ds.add_new((0x0043, 0x1039), "IS", [str(1_000_000_000 + int(b)), "0", "0", "0"])
            else:  # philips
                ds.add_new((0x2001, 0x0010), "LO", "Philips Imaging DD 001")
                ds.add_new((0x2001, 0x1003), "FL", float(b))

        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.file_meta = meta
        p = out_dir / f"IM{file_no:04d}.dcm"
        pydicom.dcmwrite(p, ds, enforce_file_format=True)
        paths.append(p)
    return paths


#: ProstateX-style series descriptions (see configs/sequence_maps/prostatex.yaml).
PROSTATEX_DESCRIPTIONS: dict[str, str] = {
    "t2w": "t2_tse_tra",
    "adc": "ep2d_diff_tra_DYNDIST_ADC",
    "hbv": "ep2d_diff_tra_DYNDISTCALC_BVAL",
    "dwi": "ep2d_diff_tra_DYNDIST",
}


def write_dicom_study(
    study: SyntheticStudy,
    out_dir: Path,
    *,
    descriptions: Mapping[str, str] = PROSTATEX_DESCRIPTIONS,
    shuffle: bool = False,
    b_value_tag: BValueTag = "standard",
    include_dwi: bool = True,
) -> Path:
    """Write a synthetic study as a DICOM study (one sub-folder per series). Returns out_dir."""
    spec = study.spec
    study_uid = _uid("study", spec.seed, spec.key)
    common = {
        "study_uid": study_uid,
        "manufacturer": spec.manufacturer,
        "field_strength_t": spec.field_strength_t,
        "shuffle": shuffle,
        "seed": spec.seed,
        "b_value_tag": b_value_tag,
    }
    write_dicom_series(
        [(None, study.t2w)],
        out_dir / "s1",
        series_description=descriptions["t2w"],
        series_number=1,
        **common,  # type: ignore[arg-type]
    )
    adc_slope = ADC_UNIT_SCALE[spec.adc_units]
    write_dicom_series(
        [(None, study.adc)],
        out_dir / "s2",
        series_description=descriptions["adc"],
        series_number=2,
        image_type=("DERIVED", "PRIMARY", "ADC", "ADC"),
        rescale_slope=adc_slope,
        **common,  # type: ignore[arg-type]
    )
    if study.hbv is not None:
        write_dicom_series(
            [(spec.hbv_b_value, study.hbv)],
            out_dir / "s3",
            series_description=descriptions["hbv"],
            series_number=3,
            image_type=("DERIVED", "PRIMARY", "DIFFUSION", "CALC_BVALUE"),
            **common,  # type: ignore[arg-type]
        )
    if include_dwi and study.dwi:
        write_dicom_series(
            sorted(study.dwi.items()),
            out_dir / "s4",
            series_description=descriptions["dwi"],
            series_number=4,
            image_type=("ORIGINAL", "PRIMARY", "DIFFUSION", "NONE"),
            **common,  # type: ignore[arg-type]
        )
    return out_dir
