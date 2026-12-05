"""Causal training-only observation interfaces and reusable packet provenance replay."""

import hashlib
import time

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from lidar_debias.decoder_validation.pcap_reader import iter_packets
from lidar_debias.packet_robustness.temporal import segment_anchors


def index_capture(path):
    """Host receipt times,not independently verified laser firing times."""
    times = [0.0]
    packets, blocks, azimuth = [], [], []
    with path.open("rb") as stream:
        for packet in iter_packets(stream):
            sec, ns = divmod(packet.timestamp_ns, 10**9)
            times.append(sec * 1000 + ns / 10**6)
            data = packet.payload
            if data[:4] != bytes.fromhex("55aa055a"):
                continue
            packets.append(packet.ordinal)
            for b in range(12):
                offset = 42 + b * 100
                if data[offset : offset + 2] == b"\xff\xee":
                    blocks.append(packet.ordinal * 12 + b)
                    azimuth.append(int.from_bytes(data[offset + 2 : offset + 4], "big"))
    return np.array(times), np.array(packets, dtype="u4"), np.array(blocks), np.array(azimuth)


class ReusableReplay:
    """Reuse immutable reference XYZI;recompute segmentation from retained blocks."""

    def __init__(self, points, ownership, block_keys, azimuth, packet_times):
        self.points = points
        self.ownership = ownership
        self.blocks = block_keys
        self.azimuth = azimuth
        self.times = packet_times
        keys = ownership[:, 0].astype("i8") * 12 + ownership[:, 1]
        self.point_blocks = np.searchsorted(block_keys, keys)
        if not np.array_equal(block_keys[self.point_blocks], keys):
            raise ValueError("Unknown provenance block")
        self.counts = np.bincount(self.point_blocks, minlength=len(block_keys))

    def reconstruct(self, dropped):
        anchors = segment_anchors(
            self.blocks // 12, self.azimuth, self.counts, self.times[self.blocks // 12], dropped
        )
        mapping = np.zeros(len(self.blocks), dtype="i4")
        mapping[anchors["kept"]] = anchors["block_segment"]
        ids = mapping[self.point_blocks]
        retained = np.flatnonzero(ids)
        segment_ids = ids[retained]
        cuts = np.searchsorted(segment_ids, np.arange(1, len(anchors["segments"]) + 2))
        return anchors, retained, cuts

    def segment(self, anchors, retained, cuts, index):
        take = retained[cuts[index] : cuts[index + 1]]
        owner = self.ownership[take].copy()
        owner[:, 5] = anchors["segments"][index]["segment"]
        return self.points[take], owner


def stable_seed(*values):
    return int.from_bytes(
        hashlib.sha256(":".join(map(str, values)).encode()).digest()[:8], "little"
    )


def spatial_descriptors(points):
    if len(points) < 2:
        return np.full(8, np.nan, dtype="f4")
    xyz = points[:, :3].astype("f8")
    xyz -= np.median(xyz, axis=0)
    radii = np.linalg.norm(xyz[:, :2], axis=1)
    angles = np.floor((np.arctan2(xyz[:, 1], xyz[:, 0]) + np.pi) * 180 / np.pi).astype(int) % 360
    bins = np.bincount(angles, minlength=360)
    occupied = np.flatnonzero(bins)
    gaps = np.diff(np.r_[occupied, occupied[0] + 360])
    probability = bins[bins > 0] / len(points)
    distances = cKDTree(xyz).query(xyz, k=2)[0][:, 1]
    return np.array(
        [
            np.log1p(len(np.unique(np.floor(xyz / 0.25), axis=0))),
            len(occupied) / 360,
            (gaps.max() - 1) / 360,
            -(probability * np.log(probability)).sum() / np.log(360),
            np.median(np.abs(xyz[:, 2])),
            np.median(np.abs(radii - np.median(radii))),
            np.median(distances),
            np.subtract(*np.percentile(radii, [75, 25])),
        ],
        dtype="f4",
    )


def causal_clip(points, point_times, delivery, anchor, horizon=2000):
    if delivery > anchor or delivery < anchor - horizon:
        return points[:0], point_times[:0]
    keep = (point_times >= anchor - horizon) & (point_times <= anchor)
    return points[keep], point_times[keep]


def window(events, anchor, arm, dropped, packet_times, seed, horizon=2000, steps=32, budget=1024):
    """A/B share clean-derived delivery boundaries,explicitly counterfactual."""
    selected = [e for e in events if anchor - horizon <= e["delivery"] <= anchor]
    observations = []
    ab_equal = True
    for event in selected:
        points, owner = event["points"], event["owner"]
        eligible = (packet_times[owner[:, 0]] >= anchor - horizon) & (
            packet_times[owner[:, 0]] <= anchor
        )
        indexes = np.flatnonzero(eligible)
        if arm in {"A", "B"}:
            b = indexes[~np.isin(owner[indexes, 0], dropped)]
            if arm == "A":
                indexes = np.sort(
                    np.random.default_rng(stable_seed(seed, event["segment"], anchor)).choice(
                        indexes, len(b), replace=False
                    )
                )
            else:
                indexes = b
            ab_equal &= len(indexes) == len(b)
        clipped = points[indexes]
        times = packet_times[owner[indexes, 0]]
        observations.append((event["delivery"], clipped, times, True))
    # Known schedule placeholders carry missingness,never invented source callbacks.
    for grid in np.arange(anchor - horizon, anchor + 1, 200):
        if not any(abs(o[0] - grid) < 100 for o in observations):
            observations.append((grid, np.empty((0, 4), dtype="f4"), np.empty(0), False))
    observations.sort(key=lambda o: o[0])
    truncated = max(0, len(observations) - steps)
    observations = observations[-steps:]
    points_out = np.zeros((steps, budget, 4), dtype="f4")
    valid = np.zeros((steps, budget), dtype=bool)
    present = np.zeros(steps, dtype=bool)
    spatial = np.full((steps, 8), np.nan, dtype="f4")
    temporal = np.zeros((steps, 6), dtype="f4")
    previous_delivery = anchor - horizon
    previous_event = anchor - horizon
    delivery_intervals = []
    missing_fraction = sum(not o[3] for o in observations) / max(1, len(observations))
    empty_deliveries = 0
    for i, (delivery, cloud, timestamps, delivered) in enumerate(observations):
        delta = max(0, delivery - previous_event) / 1000
        delivery_delta = max(0, delivery - previous_delivery) / 1000
        if delivered:
            delivery_intervals.append(delivery_delta)
        temporal[i] = [
            np.log1p(delta),
            np.ptp(timestamps) / horizon if len(timestamps) else 0,
            bool(len(cloud)),
            missing_fraction,
            max(0, anchor - delivery) / horizon,
            np.subtract(*np.percentile(delivery_intervals, [75, 25])) / 2
            if delivery_intervals
            else 0,
        ]
        if delivered:
            previous_delivery = delivery
        previous_event = delivery
        empty_deliveries += delivered and not len(cloud)
        if not len(cloud):
            continue
        rng = np.random.default_rng(stable_seed(seed, i, "sample"))
        chosen = np.sort(rng.choice(len(cloud), min(budget, len(cloud)), replace=False))
        cloud = cloud[chosen].copy()
        spatial[i] = spatial_descriptors(cloud)
        cloud[:, :3] = (cloud[:, :3] - np.median(cloud[:, :3], axis=0)) / 30
        cloud[:, 3] /= 255
        points_out[i, : len(cloud)] = cloud
        valid[i, : len(cloud)] = True
        present[i] = True
    return dict(
        points=points_out,
        point_valid=valid,
        observation_mask=present,
        spatial=spatial,
        temporal=temporal,
    ), dict(
        ab_equal=bool(ab_equal),
        empty_deliveries=int(empty_deliveries),
        unavailable=not bool(present.any()),
        delivered=sum(o[3] for o in observations),
        truncated=truncated,
        retained_sampled_points=int(valid.sum()),
        naturally_sparse=int(((valid.sum(1) > 0) & (valid.sum(1) < budget)).sum()),
    )


class TrainNormalizer:
    def fit(self, windows, roles):
        if not roles or set(roles) != {"train"}:
            raise PermissionError("Training-only fit required")
        values = np.concatenate([w["spatial"][w["observation_mask"]] for w in windows])
        self.mean = np.nanmean(values, axis=0)
        self.mean = np.nan_to_num(self.mean)
        self.std = np.nanstd(values, axis=0)
        self.std = np.where(np.isfinite(self.std) & (self.std > 1e-6), self.std, 1)
        return self

    def transform(self, features):
        result = dict(features)
        result["spatial"] = np.nan_to_num((features["spatial"] - self.mean) / self.std).astype("f4")
        result["spatial"][~features["observation_mask"]] = 0
        return result


class ObservationDataset(Dataset):
    def __init__(self, windows, labels, normalizer):
        self.windows, self.labels, self.normalizer = windows, labels, normalizer

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        features = self.normalizer.transform(self.windows[index])
        return {k: torch.from_numpy(v) for k, v in features.items()}, torch.tensor(
            self.labels[index], dtype=torch.long
        )


def clocked_exports(segments, metas):
    events = []
    clock = 0.0
    last_export = 0.0
    for (points, owner), meta in zip(segments, metas, strict=True):
        if not meta["callback"]:
            continue
        stamp = meta["timestamp"]
        clock = max(clock, stamp)
        if stamp - last_export >= 195:
            last_export = stamp
            events.append(dict(points=points, owner=owner, delivery=clock, segment=meta["segment"]))
    return events


def timed_window(*args, **kwargs):
    start = time.perf_counter()
    features, audit = window(*args, **kwargs)
    return features, audit, time.perf_counter() - start
