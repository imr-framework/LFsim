"""Same-contrast T2w degradation pilot. Run from the LFsim checkout.

Requires NumPy, SciPy and NiBabel. Uses LFsim's existing Kea .3d reader.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from keaDataProcessing import readKSpace
from scipy import ndimage


def load_volume(path):
    image = nib.as_closest_canonical(nib.load(path))
    if image.ndim != 3 or min(image.shape) < 2:
        raise ValueError(f"Expected a single 3D NIfTI: {path}")
    if image.header.get_xyzt_units()[0] != "mm":
        raise ValueError(f"Expected millimetre units in NIfTI header: {path}")
    if not int(image.header["sform_code"] or image.header["qform_code"]):
        raise ValueError(f"Expected a coded NIfTI affine: {path}")
    data = image.get_fdata(dtype=np.float32)
    spacing = nib.affines.voxel_sizes(image.affine)
    if not np.isfinite(data).all() or np.min(data) < 0 or not np.all(spacing > 0):
        raise ValueError(f"Expected finite, nonnegative magnitude data: {path}")
    return image, data, spacing


def degrade(image, data, spacing, resolution, *, psf_scale=1.0):
    if not np.isfinite(psf_scale) or psf_scale < 0:
        raise ValueError("PSF multiplier must be finite and nonnegative.")
    ratio = resolution / spacing
    # Approximate the additional acquisition blur using Gaussian variance
    # subtraction, with source and target spacing as nominal FWHM proxies.
    sigma = psf_scale * np.sqrt(np.maximum(ratio**2 - 1, 0)) / np.sqrt(8 * np.log(2))
    filtered = ndimage.gaussian_filter(data, sigma, mode="nearest")
    shape = np.maximum(1, np.floor(np.asarray(data.shape) / ratio + 0.5)).astype(int)
    offset = (np.asarray(data.shape) - 1 - ratio * (shape - 1)) / 2
    native = ndimage.affine_transform(
        filtered,
        np.diag(ratio),
        offset,
        output_shape=tuple(shape),
        order=1,
        mode="constant",
        cval=0,
    )
    transform = np.eye(4)
    transform[:3, :3] = np.diag(ratio)
    transform[:3, 3] = offset
    return native, image.affine @ transform, sigma * spacing


def report_sampling(
    source_shape, spacing, output_shape, resolution, sigma_mm, psf_scale
):
    record = {
        "axis_order": "canonical source voxel axes",
        "source_shape": list(source_shape),
        "source_spacing_mm": spacing.tolist(),
        "output_shape": list(output_shape),
        "output_spacing_mm": resolution.tolist(),
        "sampling_factors": (resolution / spacing).tolist(),
        "interpolation": "linear (order 1), center-aligned affine, zero outside source",
        "psf_scale": psf_scale,
        "added_gaussian_sigma_mm": sigma_mm.tolist(),
        "added_gaussian_fwhm_mm": (sigma_mm * np.sqrt(8 * np.log(2))).tolist(),
    }
    print("LFsim sampling: " + json.dumps(record), file=sys.stderr, flush=True)
    return record


def noise_power(root):
    directory = root / "noise_niv"
    files = sorted((directory if directory.is_dir() else root).glob("*.3d"))
    if len(files) < 2:
        raise ValueError(
            "Expected at least two repeated Kea .3d files in noise_niv or the noise directory."
        )
    # Nonoverlapping differences cancel repeatable signal. With two repeats
    # one squared difference is available per bin, so smooth the power map.
    power = None
    for first, second in zip(files[::2], files[1::2]):
        a, b = readKSpace(str(first)), readKSpace(str(second))
        if a is None or b is None or a.ndim != 3 or a.shape != b.shape:
            raise ValueError("Expected matching, 3D complex Kea repetitions.")
        if power is not None and a.shape != power.shape:
            raise ValueError("All Kea repeat pairs must have the same matrix.")
        pair = np.abs(a - b) ** 2 / 2
        power = pair if power is None else power + pair
    power = ndimage.gaussian_filter(power / (len(files) // 2), 1)
    if not np.isfinite(power).all() or power.mean() <= 0:
        raise ValueError("Kea repeat differences yielded invalid or zero noise power.")
    return power / power.mean(), files[: 2 * (len(files) // 2)]


def signal_proxy(volume):
    positive = volume[volume > 0]
    if not positive.size:
        raise ValueError("Magnitude image has no positive signal.")
    return float(np.percentile(positive, 95))


def reference_sigma(reference, mask):
    if mask is None:
        # Use only in-plane borders; acquired end slices can contain anatomy.
        mask = np.zeros(reference.shape, dtype=bool)
        for axis in (0, 1):
            width = max(1, reference.shape[axis] // 10)
            edge = np.arange(reference.shape[axis])
            border = (edge < width) | (edge >= reference.shape[axis] - width)
            mask |= border[:, None, None] if axis == 0 else border[None, :, None]
    samples = reference[mask & (reference > 0)]
    if samples.size < 100:
        raise ValueError(
            "Too few nonzero air voxels. Supply --noise-mask on the reference grid."
        )
    # Median of a Rayleigh distribution = quadrature sigma * sqrt(2 ln 2).
    sigma = float(np.median(samples) / np.sqrt(2 * np.log(2)))
    return sigma, int(samples.size)


def apply_noise(clean, power, sigma, seed):
    # Resample the spectral shape in normalized centered k-space coordinates.
    # This pilot assumes Kea read/phase1/phase2 order matches output axes.
    coords = [
        (np.arange(n) - n // 2) * m / n + m // 2
        for m, n in zip(power.shape, clean.shape)
    ]
    target = ndimage.affine_transform(
        power,
        np.diag(np.asarray(power.shape) / clean.shape),
        [c[0] for c in coords],
        output_shape=clean.shape,
        order=1,
        mode="nearest",
    )
    target /= target.mean()
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape)
    noise = np.fft.ifftn(np.fft.ifftshift(white * np.sqrt(target)), norm="ortho")
    return np.abs(clean + sigma * noise).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, type=Path, help="3 T T2w magnitude NIfTI"
    )
    parser.add_argument(
        "--reference", required=True, type=Path, help="64 mT T2w magnitude NIfTI"
    )
    parser.add_argument(
        "--noise-dir", required=True, type=Path, help="LFsim 6_data_for_noise"
    )
    parser.add_argument(
        "--resolution",
        required=True,
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Output voxel spacing in mm along canonical source voxel axes",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New output directory"
    )
    parser.add_argument(
        "--noise-mask", type=Path, help="Optional binary air mask on the reference grid"
    )
    parser.add_argument(
        "--psf-scale",
        type=float,
        default=1.0,
        help="Multiplier on added Gaussian PSF width (1 preserves baseline; 0 disables added blur)",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        resolution = np.asarray(args.resolution)
        if not np.all(np.isfinite(resolution) & (resolution > 0)) or args.seed < 0:
            raise ValueError(
                "Resolution must be positive and finite, and seed nonnegative."
            )
        if args.output.exists():
            raise FileExistsError(f"Choose a new output directory: {args.output}")
        source_image, source, spacing = load_volume(args.source)
        reference_image, reference, reference_spacing = load_volume(args.reference)
        mask = None
        if args.noise_mask:
            mask_image, mask_values, _ = load_volume(args.noise_mask)
            if (
                mask_image.shape != reference_image.shape
                or not np.allclose(
                    mask_image.affine, reference_image.affine, atol=1e-4, rtol=0
                )
                or not np.isin(mask_values, (0, 1)).all()
            ):
                raise ValueError(
                    "Noise mask must be binary and match reference shape and affine."
                )
            mask = mask_values > 0
        clean, affine, sigma_mm = degrade(
            source_image, source, spacing, resolution, psf_scale=args.psf_scale
        )
        sampling = report_sampling(
            source.shape, spacing, clean.shape, resolution, sigma_mm, args.psf_scale
        )
        measured_sigma, count = reference_sigma(reference, mask)
        apparent_snr = signal_proxy(reference) / measured_sigma
        sigma = signal_proxy(clean) / apparent_snr
        power, files = noise_power(args.noise_dir)
        simulated = apply_noise(clean, power, sigma, args.seed)
        args.output.mkdir(parents=True)
        for name, data in (("resolution_only", clean), ("simulated_t2w", simulated)):
            image = nib.Nifti1Image(data, affine)
            image.set_sform(affine, code=2)
            image.header.set_xyzt_units("mm")
            nib.save(image, args.output / f"{name}.nii.gz")
        record = {
            "model": "lfsim-same-contrast-pilot-v1",
            "source": str(args.source.resolve()),
            "reference": str(args.reference.resolve()),
            "noise_files": [str(path.resolve()) for path in files],
            "seed": args.seed,
            "output_shape": list(clean.shape),
            "output_affine_ras_mm": affine.tolist(),
            "output_spacing_mm": resolution.tolist(),
            "reference_spacing_mm": reference_spacing.tolist(),
            "added_gaussian_fwhm_mm": sampling["added_gaussian_fwhm_mm"],
            "sampling": sampling,
            "grid": "canonical source orientation and center, no registration",
            "noise_model": "Kea repeat-difference spectral shape, independent complex Gaussian bins",
            "noise_axis_assumption": "Kea read/phase1/phase2 map to output voxel axes 0/1/2",
            "reference_noise_region": str(args.noise_mask)
            if args.noise_mask
            else "in-plane 10% border",
            "reference_noise_voxels": count,
            "reference_apparent_snr": apparent_snr,
            "apparent_snr_definition": "95th percentile of positive voxels divided by Rayleigh air sigma",
            "simulated_quadrature_sigma": sigma,
        }
        (args.output / "simulation.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )
    except (ValueError, OSError, struct.error) as exc:
        parser.exit(1, f"LFsim: {exc}\n")
    print(
        f"Saved {args.output} | {clean.shape} | reference apparent SNR {apparent_snr:.2f}"
    )


if __name__ == "__main__":
    main()
