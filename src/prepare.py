"""Build the hourly Mapo inventory, trip counts, weather and calendar arrays."""

import argparse
from array import array
from collections import defaultdict
import csv
from datetime import datetime, timedelta
from pathlib import Path
import re
import time

START = datetime(2023, 1, 1)
END = datetime(2026, 1, 1)
HOUR = timedelta(hours=1)
COUNT = (END - START) // HOUR
WEATHER_COLUMNS = ("기온(°C)", "강수량(mm)", "풍속(m/s)", "습도(%)")
INVENTORY_HEADER = ["일시", "대여소번호", "대여소명", "시간대", "거치대수량"]


def inspect_files(data):
    inventory = sorted(data.rglob("data_2[345]*.csv"), key=lambda path: path.name)
    trips = {}
    for path in data.rglob("*.csv"):
        match = re.search(r"_(22(?:12)|2[345](?:0[1-9]|1[0-2]))\.csv$", path.name)
        if match and not path.name.startswith("data_"):
            month = match[1]
            if month in trips:
                raise ValueError(f"Duplicate trip file for {month}")
            trips[month] = path
    weather = sorted(data.rglob("SURFACE_ASOS_108_HR_202[345]_*.csv"))
    months = {f"{year}{month:02d}" for year in (23, 24, 25) for month in range(1, 13)}
    inventory_months = {path.name[5:9] for path in inventory}
    if len(inventory) != 48 or inventory_months != months:
        raise ValueError("Expected 24 half-month inventory files in 2023 and 24 monthly files in 2024–2025.")
    if set(trips) != months | {"2212"} or len(weather) != 3:
        raise ValueError("Expected trip files from 2022-12 through 2025-12 and three ASOS annual files.")
    return inventory, sorted(trips.items()), weather


def load_inventory(files, indices, hour_index, series, excluded_hours):
    for path in files:
        with path.open("rb") as stream:
            header = next(stream)
            if not header.startswith(b'"20'):
                decoded_header = next(csv.reader([header.decode("cp949")]))
                if decoded_header != INVENTORY_HEADER:
                    raise ValueError(f"Unexpected inventory header in {path.name}")
            else:
                stream.seek(0)
            for line in stream:
                fields = line.split(b',', 2)
                if len(fields) < 3:
                    continue
                station = indices.get(fields[1].strip(b'"'))
                if station is None:
                    continue
                day, _, _, hour, count = next(csv.reader([line.decode("cp949")]))
                index = hour_index[f"{day} {int(hour):02d}".encode()]
                value = int(count) if count.strip() else -1
                previous = series[station][index]
                if previous == -2 or (previous >= 0 and value >= 0 and previous != value):
                    series[station][index] = -2
                    excluded_hours.add((station, index))
                elif value >= 0:
                    series[station][index] = value
        print(f"Inventory {path.name}", flush=True)


def load_trips(files, indices, hour_index, rents, returns):
    required = {1: "대여일시", 2: "대여 대여소번호", 5: "반납일시", 6: "반납대여소번호"}
    for month, path in files:
        with path.open("rb") as stream:
            header = next(csv.reader([next(stream).decode("cp949")]))
            if any(header[field] != name for field, name in required.items()):
                raise ValueError(f"Unexpected trip schema in {path.name}")
            # The four fields are quoted in the supplied monthly exports. Splitting
            # on the quoted separator also preserves commas in station names.
            for line in stream:
                fields = line.split(b'","', 7)
                if len(fields) != 8 or not (fields[2].isdigit() and fields[6].isdigit()):
                    fields = next(csv.reader([line.decode("cp949")]))
                    if len(fields) != len(header):
                        raise ValueError(f"Malformed trip record in {path.name}")
                    rent_time, rent_no, return_time, return_no = (
                        fields[field].encode() for field in required
                    )
                else:
                    rent_time, rent_no, return_time, return_no = (
                        fields[field] for field in required
                    )
                station = indices.get(rent_no)
                if station is not None and (index := hour_index.get(rent_time[:13])) is not None:
                    rents[station][index] += 1
                station = indices.get(return_no)
                if station is not None and (index := hour_index.get(return_time[:13])) is not None:
                    returns[station][index] += 1
        print(f"Trips 20{month[:2]}-{month[2:]}", flush=True)


def load_weather(files, lag_hours):
    import numpy as np

    weather = np.full((COUNT, len(WEATHER_COLUMNS)), np.nan, dtype=np.float32)
    seen = set()
    for path in files:
        with path.open(encoding="cp949", newline="") as stream:
            for row in csv.DictReader(stream):
                observed = datetime.fromisoformat(row["일시"])
                index = (observed - START) // HOUR
                if index in seen or row["지점"] != "108":
                    raise ValueError(f"Unexpected ASOS record {row['일시']} in {path.name}")
                seen.add(index)
                available = index + lag_hours
                if 0 <= available < COUNT:
                    values = [row[column].strip() for column in WEATHER_COLUMNS]
                    # Empty precipitation fields are treated as no rain in this experiment.
                    values[1] = values[1] or "0"
                    weather[available] = [float(value) if value else np.nan for value in values]
    return weather


def calendar_features():
    import holidays
    import numpy as np

    calendar = holidays.KR(years=(2023, 2024, 2025))
    points = (START + index * HOUR for index in range(COUNT))
    return np.asarray([(p.hour, p.weekday(), p.date() in calendar) for p in points], dtype=np.int16)


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset"))
    parser.add_argument("--stations", type=Path, default=Path("config/mapo_stations.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/hourly.npz"))
    parser.add_argument("--asos-lag-hours", type=int, default=1)
    args = parser.parse_args()
    if args.asos_lag_hours < 0:
        parser.error("--asos-lag-hours must be nonnegative")
    started = time.monotonic()
    inventory_files, trip_files, weather_files = inspect_files(args.data)
    with args.stations.open(encoding="utf-8", newline="") as stream:
        stations = list(csv.DictReader(stream))
    codes = [station["station_no"] for station in stations]
    if not codes or len(set(codes)) != len(codes):
        raise ValueError("Station list must contain unique station numbers.")
    indices = {code.encode(): index for index, code in enumerate(codes)}
    hour_index = {(START + index * HOUR).strftime("%Y-%m-%d %H").encode(): index for index in range(COUNT)}
    inventory = [array("i", [-1]) * COUNT for _ in codes]
    rents = [array("I", [0]) * COUNT for _ in codes]
    returns = [array("I", [0]) * COUNT for _ in codes]
    conflicts = set()
    load_inventory(inventory_files, indices, hour_index, inventory, conflicts)
    load_trips(trip_files, indices, hour_index, rents, returns)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        station_no=codes,
        station_name=[station["station_name"] for station in stations],
        bike=np.array(inventory, dtype=np.int32),
        rent=np.array(rents, dtype=np.int32),
        returns=np.array(returns, dtype=np.int32),
        weather=load_weather(weather_files, args.asos_lag_hours),
        calendar=calendar_features(),
        start=START.isoformat(),
        asos_lag_hours=args.asos_lag_hours,
    )
    print(f"Saved {args.output} for {len(codes)} stations. Conflicting inventory hours: {len(conflicts)}. "
          f"Elapsed: {time.monotonic() - started:.0f}s.")


if __name__ == "__main__":
    main()
