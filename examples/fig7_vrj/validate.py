"""Check the continuous-coupling ensemble against physical identities and its shared initial sample."""

import csv
import sys
from pathlib import Path

import h5py
import numpy as np

folder = Path(sys.argv[1])
initial = {}
times = np.arange(601)
fields = ["brownian", "gravity_still", "ayala_total", "turbulence_increment", "total"]
classes = ["aitken", "droplet", "cross"]
rows, counts, wet, lwc, large, small, flags = [], [], [], [], [], [], []
shares = {k: [] for k in classes}
increments, large_wet = [], []
close = dry_error = spectrum_error = 0.0
with h5py.File(folder / "activation_coagulation_comparison.h5") as f:
    assert set(f["cases"]) == {"activation_only", "activation_with_coagulation"}
    for key, case in f["cases"].items():
        a = case.attrs
        control = key == "activation_only"
        assert "dt_split" not in a
        assert ("disabled" if control else "VariableRateJump") in str(
            a["coagulation_process"]
        )
        assert a["n_sim"] == 1000 and a["supersaturation"] == 0.005 and a["saveat"] == 1
        volume = a["volume"]
        assert volume == 1000 / 850e6 and a["aitken_concentration"] == 680e6
        assert a["accumulation_concentration"] == 170e6
        assert len(case["replicates"]) == 20
        for name, rep in case["replicates"].items():
            index = int(name.removeprefix("replicate_"))
            assert 1 <= index <= 20
            assert rep.attrs["initial_seed"] == 2026072200
            assert rep.attrs["process_seed"] == 2026072200 + index
            r = rep["datasets"]
            np.testing.assert_array_equal(r["time"][:], times)
            n, events = r["active_particles"][:], r["event_times"][:]
            assert np.all(np.diff(events) > 0) and np.all(
                (events > 0) & (events <= 600)
            )
            np.testing.assert_array_equal(
                n, 1000 - np.searchsorted(events, times, side="left")
            )
            assert n[-1] >= 1 and n[0] == 1000
            d, dry = r["diameter_samples"][:], r["dry_diameter_samples"][:]
            for field, x in [("diameter_samples", d), ("dry_diameter_samples", dry)]:
                np.testing.assert_array_equal(x[0], initial.setdefault(field, x[0].copy()))
                np.testing.assert_array_equal(
                    np.isfinite(x), np.arange(1000)[None, :] < n[:, None]
                )
                assert np.all(x[np.isfinite(x)] > 0)
            assert (
                np.nanmax(d) < r["bin_edges"][-1] and np.nanmin(d) >= r["bin_edges"][0]
            )
            delta = r["size_distribution_raw"][:] @ np.diff(np.log10(r["bin_edges"][:]))
            spectrum_error = max(spectrum_error, np.max(abs(delta * volume - n)))
            ms = r["species_mass_concentration"][:]
            dry_error = max(dry_error, np.max(abs(ms[:, 0] / ms[0, 0] - 1)))
            water = np.nansum(d**3 - dry**3, axis=1) * np.pi * 1000 / (6 * volume)
            np.testing.assert_allclose(water, ms[:, 1], rtol=1e-10, atol=1e-18)
            act = d >= 2 * a["activation_radius"]
            np.testing.assert_array_equal(r["activation_flag_samples"][:] == 1, act)
            np.testing.assert_allclose(act.sum(1) / n, r["activation_fraction"][:])
            modes = [dry < 60e-9, dry >= 60e-9]
            ns = [mask.sum(1) for mask in modes]
            for label, mask, num in zip(classes, modes, ns):
                np.testing.assert_allclose(
                    r["number_concentration_" + label][:] * volume, num
                )
                frac = (act & mask).sum(1) / np.maximum(num, 1)
                np.testing.assert_allclose(r["activation_fraction_" + label][:], frac)
            rates = {}
            for label in [""] + classes:
                suffix = "_" + label if label else ""
                values = np.array([r["rate_" + field + suffix][:] for field in fields])
                rates[label] = values
                b, g, gt, inc, total = values
                assert np.isfinite(values).all() and (values[[0, 1, 2, 4]] >= 0).all()
                scale = np.maximum(total, 1e-300)
                close = max(
                    close,
                    np.max(abs((b + gt - total) / scale)),
                    np.max(abs((g + inc - gt) / scale)),
                )
                if control:
                    assert not values.any()
                elif label:
                    frac = np.divide(
                        values[[0, 1, 3]],
                        total,
                        out=np.full((3, 601), np.nan),
                        where=total > 0,
                    )
                    np.testing.assert_allclose(
                        frac[:, total > 0].sum(0), 1, atol=1e-10, rtol=0
                    )
                    shares[label].append(frac)
            np.testing.assert_allclose(
                sum(rates[k] for k in classes), rates[""], rtol=1e-12
            )
            if control:
                assert (n == 1000).all() and not events.size
                if name.endswith("001"):
                    print(
                        "control final wet mean (um), activation, LWC (g/m3)",
                        np.mean(d[-1]) * 1e6,
                        act[-1].mean(),
                        water[-1] * 1e3,
                    )
                continue
            for label, valid in zip(
                [""] + classes, [n > 1, ns[0] > 1, ns[1] > 1, (ns[0] * ns[1]) > 0]
            ):
                np.testing.assert_array_equal(rates[label][-1] > 0, valid)
            observed = np.flatnonzero(n == 1)
            grid = observed[0] if observed.size else np.inf
            end = events[-1] if observed.size else np.inf
            assert (
                (end < grid <= end + 1)
                if observed.size
                else np.isnan(rep.attrs["exhaustion_s"])
            )
            if observed.size:
                assert (
                    grid == rep.attrs["first_single_grid_s"]
                    and end == rep.attrs["exhaustion_s"]
                )
            rows.append(
                [
                    name,
                    rep.attrs["process_seed"],
                    events.size,
                    events[-1],
                    end if observed.size else ">600",
                    grid if observed.size else ">600",
                    rep.attrs["seconds"],
                    rep.attrs["steps"],
                    rep.attrs["rejected"],
                ]
            )
            counts.append(n)
            wet.append(d)
            large_wet.append(np.where(modes[1], d, np.nan))
            small.append(ns[0])
            large.append(ns[1])
            flags.append(act.sum(1) / n)
            lwc.append(water * 1e3)
            increments.append(rates["droplet"][3])
assert close < 1e-10 and dry_error < 1e-10 and spectrum_error < 1e-8
print(
    "maximum dry drift, closure error, spectrum error (particles)",
    dry_error,
    close,
    spectrum_error,
)
with open(folder / "times.csv", "w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(
        [
            "replicate",
            "seed",
            "events",
            "last_event_s",
            "exhaustion_s",
            "grid_s",
            "solve_seconds",
            "steps",
            "rejected",
        ]
    )
    writer.writerows(rows)
for j in (4, 5):
    ordered = np.sort([float(row[j]) if row[j] != ">600" else np.inf for row in rows])
    print(
        "exact" if j == 4 else "grid",
        ordered,
        "median",
        np.median(ordered),
        "central order statistics [6,15]",
        ordered[[5, 14]],
    )
n = np.array(counts)
results = {
    "time": times,
    "mean_n": n.mean(0),
    "n_gt1": (n > 1).sum(0),
    "small_cm3": np.mean(small, 0) / (volume * 1e6),
    "large_cm3": np.mean(large, 0) / (volume * 1e6),
    "activation": np.mean(flags, 0),
    "lwc_g_m3": np.mean(lwc, 0),
    "mean_max_um": np.nanmax(wet, axis=2).mean(0) * 1e6,
}
for k in classes:
    arr = np.array(shares[k])
    valid = np.isfinite(arr[:, 0]).sum(0)
    results[k + "_support"] = valid
    for name, vals in zip(["B", "G", "inc"], arr.transpose(1, 0, 2)):
        results[k + "_" + name] = np.nansum(vals, axis=0) / np.where(
            valid, valid, np.nan
        )
peak = np.nanargmax(results["droplet_inc"])
print(
    "large-pair turbulence peak",
    peak,
    results["droplet_inc"][peak],
    "minimum small Brownian share",
    np.nanmin(results["aitken_B"]),
)
near_equal = []
for run in large_wet:
    sizes = run[peak, np.isfinite(run[peak])]
    if len(sizes) > 1:
        i, j = np.triu_indices(len(sizes), 1)
        ratio = np.minimum(sizes[i], sizes[j]) / np.maximum(sizes[i], sizes[j])
        near_equal.append(np.mean(ratio >= 0.9))
print(
    "mean fraction of large-pair wet diameter ratios >= 0.9 at peak",
    np.mean(near_equal),
)
print(
    "last grid point with at least 10 eligible runs per class",
    {k: times[results[k + "_support"] >= 10][-1] for k in classes},
)
print(
    "peak among >=10 eligible runs",
    np.nanargmax(
        np.where(results["droplet_support"] >= 10, results["droplet_inc"], np.nan)
    ),
)
print("N at 500 s and 600 s", n[:, 500], n[:, -1])
print(
    "ensemble mean final diameter and global maximum diameter (um)",
    np.nanmean(wet, axis=2)[:, -1].mean() * 1e6,
    np.nanmax(wet) * 1e6,
)
resample = np.random.default_rng(2026072200).integers(20, size=(2000, 20))
avg = np.array(shares["droplet"])[:, 2, :]
# Resample whole runs, preserving their temporal dependence and missing denominators.
w = np.array([np.bincount(x, minlength=20) for x in resample])
den = w @ np.isfinite(avg)
curves = (w @ np.nan_to_num(avg)) / np.where(den, den, np.nan)
print(
    "bootstrap peak time and share, 2.5–97.5 percentiles",
    np.percentile(np.nanargmax(curves, axis=1), [2.5, 97.5]),
    np.percentile(np.nanmax(curves, axis=1), [2.5, 97.5]),
)
print(
    "mean large-pair increment at peak, 400 s", np.mean(increments, axis=0)[[peak, 400]]
)
print(*results)
for t in sorted({0, 10, 60, 100, peak, 200, 300, 400, 500, 550, 600}):
    print(*(f"{x[t]:.7g}" for x in results.values()))
np.savetxt(
    folder / "statistics.csv",
    np.column_stack(list(results.values())),
    delimiter=",",
    header=",".join(results),
    comments="",
)
np.savetxt(
    folder / "counts.csv",
    np.column_stack((times, n.T)),
    delimiter=",",
    fmt="%d",
    header="time," + ",".join(row[0] for row in rows),
    comments="",
)
