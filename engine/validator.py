"""
Module 1: Stop Normalizer & Request Validator.

Resolves stop aliases via `stop_aliases.csv`, verifies stops against `stops.csv`,
maps 24h preferred detour times into `time_window` and `Office Time` / `Normal Time`,
enforces passenger count bounds, and detects duplicate pending requests.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import re
from typing import Optional

from engine.data_loader import TransitContext, norm_key

TIME_SLOT_RANGES = [
    ("06:00-08:30", 6 * 60, 8 * 60 + 30, 0),
    ("08:30-11:00", 8 * 60 + 30, 11 * 60, 1),
    ("11:00-16:30", 11 * 60, 16 * 60 + 30, 0),
    ("16:30-20:00", 16 * 60 + 30, 20 * 60, 1),
    ("20:00-22:30", 20 * 60, 22 * 60 + 30, 0),
    ("22:30-00:00", 22 * 60 + 30, 24 * 60, 0),
]


@dataclass
class ValidatedRequest:
    request_id: str
    source_stop_input: str
    source_stop_id: str
    source_stop_name: str
    destination_stop_input: str
    destination_stop_id: str
    destination_stop_name: str
    number_of_passengers: int
    preferred_detour_time: str
    time_window: str
    requested_time_period: str
    office_time_flag: int
    day_of_week: str
    day_type: str
    request_time: str
    status: str = "validated"
    rejection_reason: str = ""


class StopNormalizer:
    """Resolves canonical stop IDs from raw stop names or known Kolkata aliases."""

    def __init__(self, ctx: TransitContext) -> None:
        self.ctx = ctx

    def resolve(self, raw_stop: str) -> Optional[tuple[str, str]]:
        key = norm_key(raw_stop)
        if not key:
            return None
        sid = self.ctx.stop_name_lookup.get(key)
        if sid is None and key in self.ctx.stops_by_id:
            sid = key
        if sid is None:
            return None
        canon_name = str(self.ctx.stops_by_id[sid]["stop_name"])
        return sid, canon_name


def parse_hhmm_to_slot(hhmm: str, day_type: str) -> tuple[str, int]:
    """Convert HH:MM 24h time string into (time_window, office_time_flag)."""
    m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*$", str(hhmm))
    if not m:
        raise ValueError(f"Invalid 24-hour time format '{hhmm}'; expected HH:MM")
    hour, minute = int(m.group(1)), int(m.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Hour/minute out of range in '{hhmm}'")

    mins = hour * 60 + minute
    for slot, start_m, end_m, slot_off in TIME_SLOT_RANGES:
        if start_m <= mins < end_m:
            is_office = 1 if (day_type == "Weekday" and slot_off == 1) else 0
            return slot, is_office
    # Early morning 00:00 - 06:00 fallback to Night Off-Peak Normal
    return "22:30-00:00", 0


class RequestValidator:
    """Validates incoming passenger requests and deduplicates active requests."""

    def __init__(self, ctx: TransitContext) -> None:
        self.ctx = ctx
        self.normalizer = StopNormalizer(ctx)
        self._seen_keys: dict[tuple[str, str, str, str], datetime] = {}

    def validate(
        self,
        request_id: str,
        source_stop: str,
        destination_stop: str,
        number_of_passengers: int,
        preferred_detour_time: str,
        day_of_week: str = "Tuesday",
        request_time: Optional[str] = None,
        requested_time_period: Optional[str] = None,
    ) -> ValidatedRequest:
        day_clean = day_of_week.strip().title()
        day_type = "Weekend" if day_clean in ("Saturday", "Sunday") else "Weekday"
        req_ts = request_time or datetime.now().strftime("%Y-%m-%d %H:%M")

        src_res = self.normalizer.resolve(source_stop)
        dst_res = self.normalizer.resolve(destination_stop)

        if src_res is None:
            return self._rejected(
                request_id, source_stop, destination_stop, number_of_passengers,
                preferred_detour_time, day_clean, day_type, req_ts,
                f"Unsupported or unknown source stop: '{source_stop}'",
            )
        if dst_res is None:
            return self._rejected(
                request_id, source_stop, destination_stop, number_of_passengers,
                preferred_detour_time, day_clean, day_type, req_ts,
                f"Unsupported or unknown destination stop: '{destination_stop}'",
            )

        src_sid, src_name = src_res
        dst_sid, dst_name = dst_res
        if src_sid == dst_sid:
            return self._rejected(
                request_id, source_stop, destination_stop, number_of_passengers,
                preferred_detour_time, day_clean, day_type, req_ts,
                "Source and destination stops cannot be identical",
            )

        if not isinstance(number_of_passengers, int) or number_of_passengers <= 0 or number_of_passengers > 60:
            return self._rejected(
                request_id, source_stop, destination_stop, number_of_passengers,
                preferred_detour_time, day_clean, day_type, req_ts,
                f"Invalid passenger count ({number_of_passengers}); must be 1..60",
            )

        try:
            slot, inferred_office = parse_hhmm_to_slot(preferred_detour_time, day_type)
        except ValueError as exc:
            return self._rejected(
                request_id, source_stop, destination_stop, number_of_passengers,
                preferred_detour_time, day_clean, day_type, req_ts,
                str(exc),
            )

        if requested_time_period:
            period_norm = requested_time_period.strip().lower()
            office_flag = 1 if "office" in period_norm else 0
            period_label = "Office Time" if office_flag == 1 else "Normal Time"
        else:
            office_flag = inferred_office
            period_label = "Office Time" if office_flag == 1 else "Normal Time"

        # Deduplicate identical requests submitted within 5 minutes
        dedup_key = (src_sid, dst_sid, preferred_detour_time.strip(), day_clean)
        try:
            ts_dt = datetime.strptime(req_ts, "%Y-%m-%d %H:%M")
        except ValueError:
            ts_dt = datetime.now()
        if dedup_key in self._seen_keys:
            diff_sec = abs((ts_dt - self._seen_keys[dedup_key]).total_seconds())
            if diff_sec < 300:
                return self._rejected(
                    request_id, source_stop, destination_stop, number_of_passengers,
                    preferred_detour_time, day_clean, day_type, req_ts,
                    "Duplicate request submitted within 5-minute window",
                )
        self._seen_keys[dedup_key] = ts_dt

        return ValidatedRequest(
            request_id=request_id,
            source_stop_input=source_stop,
            source_stop_id=src_sid,
            source_stop_name=src_name,
            destination_stop_input=destination_stop,
            destination_stop_id=dst_sid,
            destination_stop_name=dst_name,
            number_of_passengers=number_of_passengers,
            preferred_detour_time=preferred_detour_time.strip(),
            time_window=slot,
            requested_time_period=period_label,
            office_time_flag=office_flag,
            day_of_week=day_clean,
            day_type=day_type,
            request_time=req_ts,
            status="validated",
        )

    @staticmethod
    def _rejected(
        request_id: str,
        src_in: str,
        dst_in: str,
        pax: int,
        pref_time: str,
        day_clean: str,
        day_type: str,
        req_ts: str,
        reason: str,
    ) -> ValidatedRequest:
        return ValidatedRequest(
            request_id=request_id,
            source_stop_input=src_in,
            source_stop_id="",
            source_stop_name=src_in,
            destination_stop_input=dst_in,
            destination_stop_id="",
            destination_stop_name=dst_in,
            number_of_passengers=pax,
            preferred_detour_time=pref_time,
            time_window="",
            requested_time_period="",
            office_time_flag=0,
            day_of_week=day_clean,
            day_type=day_type,
            request_time=req_ts,
            status="rejected",
            rejection_reason=reason,
        )
