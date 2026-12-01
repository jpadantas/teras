"""
Real crewed traffic for the control window study: ADS-B tracks at KBTP.

TartanAviation (Patrikar et al., Scientific Data, CC BY 4.0) and its
predecessor TrajAir (Patrikar et al., ICRA 2022, CC BY 4.0) hold ADS-B tracks
of the general aviation traffic at Pittsburgh-Butler Regional Airport (KBTP),
a non-towered field with one runway 08/26. Download the raw KBTP archive of
one year with the TartanAviation downloader
(https://github.com/castacks/TartanAviation, adsb/download.py --option Sample
gives 2022), or a TrajAir block of seven days from
https://kilthub.cmu.edu/articles/dataset/TrajAir_A_General_Aviation_Trajectory_Dataset/14866251,
unzip it, then

    python studies/human-control-window/trajair_tracks.py <unzipped folder> [<more folders>]

writes results/<HCW_TRACKS>.npz (default trajair_tracks). Every raw CSV below the folders is read.

Frame: the same as the study's airfield. The origin is the threshold of
runway 08, x runs along the runway towards 26 and y to its left (north),
which is the side of the left-hand pattern of runway 08. Heights are above
the field: barometric altitudes are corrected with the altimeter setting of
the METAR stored on each row, and the field elevation is subtracted.

Each track is one aircraft without a gap longer than MAX_GAP_S, resampled to
1 s by linear interpolation and cut to the part that is airborne and within
MAX_RANGE_FT of the threshold.
"""
import calendar
import csv
import datetime as dt
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FT_PER_M = 1.0 / 0.3048
FIELD_ELEV_FT = 1248.0                      # KBTP field elevation
THR_08 = (40.774548, -79.959237)            # runway thresholds, as in the TrajAir code
THR_26 = (40.778630, -79.942803)
MAX_GAP_S = 10.0
MAX_RANGE_FT = 5.0 * 6076.12
MIN_HEIGHT_FT = 50.0                        # below this the aircraft is taken as on the ground
MIN_LEN_S = 60
MAX_ERROR_TRACKS = 3000                      # tracks drawn for the prediction errors
SMOOTH_S = int(os.environ.get("HCW_TRAJAIR_SMOOTH_S", "1"))   # velocity averaged over this many seconds
R_EARTH_FT = 6371000.0 * FT_PER_M


def _enu_ft(lat, lon):
    """East and north of the runway 08 threshold (ft), flat earth (error well below 1 ft here)."""
    n = np.radians(np.asarray(lat) - THR_08[0]) * R_EARTH_FT
    e = np.radians(np.asarray(lon) - THR_08[1]) * R_EARTH_FT * np.cos(np.radians(THR_08[0]))
    return e, n


_E26, _N26 = _enu_ft(*THR_26)
_ANG = np.arctan2(_N26, _E26)               # runway direction, counterclockwise from east


def runway_frame(lat, lon):
    e, n = _enu_ft(lat, lon)
    c, s = np.cos(_ANG), np.sin(_ANG)
    return c * e + s * n, -s * e + c * n


WEATHER = os.environ.get("HCW_WEATHER", "")   # TartanAviation weather/BTP.csv, for rows without a METAR


def _altimeter_table():
    """UTC times (s) and altimeter settings (inHg) of the KBTP METARs in HCW_WEATHER."""
    t, a = [], []
    if WEATHER:
        with open(WEATHER, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    a.append(float(r["alti"]))
                    t.append(calendar.timegm(dt.datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").timetuple()))
                except ValueError:
                    continue
    order = np.argsort(t)
    return np.asarray(t)[order], np.asarray(a)[order]


def _utc(date, time):
    """Seconds since 1970 (UTC) from TrajAir ("03/14/2021", "12:15:36.4") or TartanAviation
    ("[u'2022', u'01', u'01']", "[u'08', u'09', u'40.6']") fields."""
    if date.startswith("["):
        y, m, d = (int(float(v)) for v in re.findall(r"[\d.]+", date))
        hh, mm, ss = re.findall(r"[\d.]+", time)
    else:
        m, d, y = (int(v) for v in date.split("/"))
        hh, mm, ss = time.split(":")
    return calendar.timegm((y, m, d, int(hh), int(mm), 0)) + float(ss)


def read_rows(folder):
    alt_re = re.compile(r"\bA(\d{4})\b")
    wt, wa = _altimeter_table()
    for f in sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    if float(r.get("Range", 0.0)) > 12.0:      # km from the receiver, far outside the study area
                        continue
                    t = _utc(r["Date"], r["Time"])
                    alt = float(r["Altitude"])
                    lat, lon = float(r["Lat"]), float(r["Lon"])
                except (KeyError, ValueError, TypeError):
                    continue
                if r.get("AltisGNSS", "False") == "True":
                    h = alt - FIELD_ELEV_FT
                else:
                    a = alt_re.search(r.get("Metar") or "")
                    if a:
                        setting = int(a.group(1)) / 100.0
                    else:
                        k = np.searchsorted(wt, t) - 1      # latest METAR before the report
                        if k < 0 or t - wt[k] > 3 * 3600:
                            continue
                        setting = wa[k]
                    h = alt + (setting - 29.92) * 1000.0 - FIELD_ELEV_FT
                yield r["ID"], t, lat, lon, h


def tracks(folders):
    by_id = {}
    for folder in folders:
        for key, t, lat, lon, h in read_rows(folder):
            by_id.setdefault(key, []).append((t, lat, lon, h))
    out = []
    for key, pts in by_id.items():
        a = np.array(sorted(set(pts)))
        _, first = np.unique(a[:, 0].round(), return_index=True)   # one report per second
        a = a[first]
        x, y = runway_frame(a[:, 1], a[:, 2])
        t, h = a[:, 0], a[:, 3]
        for seg in np.split(np.arange(len(t)), np.where(np.diff(t) > MAX_GAP_S)[0] + 1):
            if len(seg) < 2:
                continue
            tt = np.arange(np.ceil(t[seg[0]]), np.floor(t[seg[-1]]) + 1.0)
            if len(tt) < MIN_LEN_S:
                continue
            xs, ys, zs = (np.interp(tt, t[seg], v[seg]) for v in (x, y, h))
            ok = (zs >= MIN_HEIGHT_FT) & (np.hypot(xs, ys) <= MAX_RANGE_FT)
            for run in np.split(np.arange(len(tt)), np.where(np.diff(ok.astype(int)) != 0)[0] + 1):
                if ok[run[0]] and len(run) >= MIN_LEN_S:
                    out.append(np.column_stack([tt[run] - tt[run[0]], xs[run], ys[run], zs[run]]))
    return out


TRACKS_FILE = os.path.join(HERE, "results", os.environ.get("HCW_TRACKS", "trajair_tracks") + ".npz")


RUNWAY_FT = float(np.hypot(_E26, _N26))
ROTATE_26 = os.environ.get("HCW_TRAJAIR_ROTATE_26", "1") == "1"


def pattern_seconds(trk):
    """Seconds on the left-hand pattern of runway 08 as the study flies it: downwind
    westbound north of the runway, or final eastbound west of the threshold."""
    x, y, h = trk[:, 1], trk[:, 2], trk[:, 3]
    vx = np.gradient(x)
    dw = (y > 2500) & (y < 7000) & (x > -9000) & (x < 8000) & (np.abs(h - 1000) < 500) & (vx < 0)
    fin = (x < 0) & (x > -15000) & (np.abs(y) < 1500) & (h < 1500) & (vx > 0)
    return int(dw.sum() + fin.sum())


def rotate_180(trk):
    """The same track seen from the other runway end (runway 26 traffic becomes runway 08 traffic)."""
    out = trk.copy()
    out[:, 1], out[:, 2] = RUNWAY_FT - trk[:, 1], -trk[:, 2]
    return out


def track_kind(trk):
    return "real pattern" if pattern_seconds(trk) >= 20 else "real other"


def load_tracks(path=TRACKS_FILE):
    """List of (n, 4) arrays: time (s, 1 s steps), x, y, height (ft).

    The simulated ownship always flies the pattern of runway 08, while KBTP also
    uses runway 26 with its pattern south of the runway. With HCW_TRAJAIR_ROTATE_26=1
    (default) a track that fits the runway 26 pattern better than the runway 08
    one is turned by 180 degrees about the runway, so that every pattern track
    flies the same pattern as the ownship. Other tracks are left as recorded.
    """
    f = np.load(path)
    trk = np.split(f["data"], np.cumsum(f["lengths"])[:-1])
    if ROTATE_26:
        trk = [r if pattern_seconds(r) > pattern_seconds(k) else k for k, r in ((k, rotate_180(k)) for k in trk)]
    return trk


def to_states(trk, start_s, n, dt):
    """``n`` AircraftState every ``dt`` s from ``start_s`` on one track (shorter if the track ends).

    The velocity is the central difference of the 1 s positions, so the
    tracking is as perfect as in the synthetic study, up to ADS-B noise.
    """
    from teras.traffic_pattern import AircraftState, FT_S_TO_KT
    vel = np.gradient(trk[:, 1:4], axis=0)
    if SMOOTH_S > 1:
        from scipy.ndimage import uniform_filter1d
        vel = uniform_filter1d(vel, SMOOTH_S, axis=0, mode="nearest")
    t = start_s + dt * np.arange(n)
    t = t[t <= trk[-1, 0]]
    p = np.column_stack([np.interp(t, trk[:, 0], trk[:, j]) for j in (1, 2, 3)])
    v = np.column_stack([np.interp(t, trk[:, 0], vel[:, j]) for j in range(3)])
    before = t < 0.0                        # before the track starts: straight back along the first velocity
    p[before] = trk[0, 1:4] + vel[0] * t[before, None]
    p[before, 2] = np.maximum(p[before, 2], 0.0)
    spd = np.hypot(v[:, 0], v[:, 1])
    hdg = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360.0
    return [AircraftState(x=p[i, 0], y=p[i, 1], z=p[i, 2], vx=v[i, 0], vy=v[i, 1], vz=v[i, 2],
                          speed_kt=spd[i] * FT_S_TO_KT, heading_deg=hdg[i], timestamp=i * dt)
            for i in range(len(t))]


def prediction_errors(dt=0.1):
    """Horizontal error of the straight-line and learned predictors on the real tracks."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    from teras.predictors import (HISTORY_LAGS_S, OUTPUT_TIMES_S, MLPTrajectoryPredictor,
                                  track_features, track_targets)
    model = MLPTrajectoryPredictor.load(os.path.join(HERE, "results", "intruder_mlp.npz"))
    t_out = np.asarray(OUTPUT_TIMES_S)
    step = int(round(1.0 / dt))
    X, Y, low = [], [], []
    allt = load_tracks()
    pick = np.random.default_rng(0).permutation(len(allt))[:MAX_ERROR_TRACKS]
    for trk in (allt[i] for i in sorted(pick)):
        tr = to_states(trk, 0.0, int(trk[-1, 0] / dt) + 1, dt)
        for i in range(int(max(HISTORY_LAGS_S) / dt), len(tr), step):
            y = track_targets(tr, i, dt)
            if y is None:
                break
            X.append(track_features(tr, i, dt))
            Y.append(y)
            low.append(tr[i].z < 1500.0 and np.hypot(tr[i].x, tr[i].y) < 2.0 * 6076.12)
    X, Y, low = np.array(X), np.array(Y), np.array(low)
    cv = (X[:, None, 3:6] * t_out[None, :, None]).reshape(len(X), -1)
    ml = model._forward(X)
    lines = [f"[{os.path.basename(TRACKS_FILE)}] {len(pick)} of {len(allt)} real tracks, {len(X)} samples "
             f"(one per second), velocity averaged over {SMOOTH_S} s",
             "  horizontal error, ADE over 2.5-45 s / FDE at 45 s (ft):"]
    for name, sel in (("all", np.ones(len(X), bool)), ("below 1500 ft within 2 NM", low)):
        e = {}
        for k, Yh in (("straight line", cv), ("learned", ml)):
            d = np.linalg.norm((Y[sel] - Yh[sel]).reshape(sel.sum(), -1, 3)[:, :, :2], axis=2)
            e[k] = f"{d.mean():6.0f} / {d[:, -1].mean():6.0f}"
        lines.append(f"     {name:26s} n {sel.sum():6d}   straight line {e['straight line']}   "
                     f"learned {e['learned']}")
    return lines


def track_summary(path):
    """One line on a track file: tracks, hours, turned and pattern tracks, and where the traffic
    at pattern height beside the runway flies after turning (share north of the runway,
    share westbound there, median height and distance from the runway on the north side)."""
    f = np.load(path)
    raw = np.split(f["data"], np.cumsum(f["lengths"])[:-1])
    turned = sum(pattern_seconds(rotate_180(k)) > pattern_seconds(k) for k in raw) if ROTATE_26 else 0
    trk = load_tracks(path)
    n_pat = sum(track_kind(k) == "real pattern" for k in trk)
    d = np.vstack(trk)
    vx = np.concatenate([np.gradient(k[:, 1]) for k in trk])
    beside = (d[:, 1] > -2000) & (d[:, 1] < 6000) & (np.abs(d[:, 3] - 1000) < 400)
    north = beside & (d[:, 2] > 3000) & (d[:, 2] < 6500)
    south = beside & (d[:, 2] < -3000) & (d[:, 2] > -6500)
    name = os.path.basename(path)[:-len(".npz")]
    return (f"{name} tracks {len(trk)} turned {turned} pattern {n_pat} other {len(trk) - n_pat} "
            f"hours {f['lengths'].sum() / 3600:.1f}; at pattern height beside the runway: "
            f"north {100 * north.sum() / (north.sum() + south.sum()):.1f}%, westbound {100 * (vx[north] < 0).mean():.1f}%, "
            f"median height {np.median(d[north, 3]):.0f} ft, median distance {np.median(d[north, 2]):.0f} ft")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "--summary":
        lines = [track_summary(os.path.join(HERE, "results", f"{n}.npz")) for n in ("kbtp2022_tracks", "trajair_tracks")]
        with open(os.path.join(HERE, "results", "real_traffic_tracks.txt"), "w", encoding="utf8") as fh:
            fh.write("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    if sys.argv[1] == "--errors":
        lines = prediction_errors()
        with open(TRACKS_FILE[:-len("_tracks.npz")] + "_prediction.txt", "w", encoding="utf8") as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    trk = tracks(sys.argv[1:])
    lens = np.array([len(k) for k in trk])
    path = TRACKS_FILE
    np.savez_compressed(path, data=np.vstack(trk), lengths=lens)
    allp = np.vstack(trk)
    print(f"{len(trk)} tracks, {lens.sum() / 3600:.1f} h, median {np.median(lens):.0f} s -> {path}")
    print("height above field (ft), 25/50/75 %:", np.percentile(allp[:, 3], [25, 50, 75]).round())


if __name__ == "__main__":
    main()
