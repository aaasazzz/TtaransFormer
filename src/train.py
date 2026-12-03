"""Train the Keras inventory forecaster and evaluate the ASOS ablation."""

import argparse
import csv
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras import layers

TRAIN_END = datetime(2024, 10, 1)
VALIDATION_END = datetime(2025, 1, 1)
HOUR = timedelta(hours=1)
SEED = 42


@keras.saving.register_keras_serializable(package="ttaransformer")
class PositionEmbedding(layers.Layer):
    def build(self, shape):
        self.positions = self.add_weight(
            shape=(shape[1], shape[2]), initializer="glorot_uniform", name="positions"
        )

    def call(self, inputs):
        return inputs + self.positions


def build_model(lookback, n_features, n_stations, learning_rate):
    history = keras.Input((lookback, n_features), name="history")
    station = keras.Input((), dtype="int32", name="station")
    next_calendar = keras.Input((5,), name="next_calendar")
    last_inventory = keras.Input((1,), name="last_inventory")
    hidden_size = 24
    # Encoder pattern adapted from the Keras time-series Transformer example.
    x = PositionEmbedding()(layers.Dense(hidden_size)(history))
    attended = layers.MultiHeadAttention(num_heads=2, key_dim=12)(x, x)
    x = layers.Add()([x, layers.Dropout(0.1)(layers.LayerNormalization()(attended))])
    feed_forward = layers.Conv1D(48, kernel_size=1, activation="gelu")(x)
    feed_forward = layers.Conv1D(hidden_size, kernel_size=1)(feed_forward)
    x = layers.Add()([x, layers.LayerNormalization()(feed_forward)])
    station_embedding = layers.Embedding(n_stations, 8)(station)
    context = layers.Concatenate()([x[:, -1], station_embedding, next_calendar])
    delta = layers.Dense(1, kernel_initializer="zeros")(layers.Dense(24, activation="gelu")(context))
    output = layers.Add()([last_inventory, delta])
    model = keras.Model([history, station, next_calendar, last_inventory], output)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="mae")
    return model


def make_calendar(raw):
    hour, weekday, holiday = raw.T
    hour = hour * (2 * np.pi / 24)
    weekday = weekday * (2 * np.pi / 7)
    return np.column_stack((np.sin(hour), np.cos(hour), np.sin(weekday), np.cos(weekday), holiday))


def complete_windows(bike, weather, lookback):
    # Index t is eligible when the actual at t and every input t-lookback ... t-1 exist.
    good = bike >= 0
    valid_weather = np.isfinite(weather).all(axis=1)
    inventory_sum = np.pad(np.cumsum(good, axis=1), ((0, 0), (1, 0)))
    weather_sum = np.pad(np.cumsum(valid_weather), (1, 0))
    complete_inventory = (inventory_sum[:, lookback:-1] - inventory_sum[:, :-lookback - 1]) == lookback
    complete_weather = (weather_sum[lookback:-1] - weather_sum[:-lookback - 1]) == lookback
    station, target = np.where(complete_inventory & complete_weather & good[:, lookback:])
    return np.column_stack((station, target + lookback)).astype(np.int32)


def select_period(windows, start, stop, trained_stations=None):
    in_period = (windows[:, 1] >= start) & (windows[:, 1] < stop)
    if trained_stations is not None:
        in_period &= np.isin(windows[:, 0], trained_stations)
    return windows[in_period]


def sample(windows, limit):
    if not limit or len(windows) <= limit:
        return windows
    rng = np.random.default_rng(SEED)
    mandatory = np.unique(windows[:, 0], return_index=True)[1]
    if limit < len(mandatory):
        raise ValueError("Window limit is smaller than the number of stations.")
    remaining = np.setdiff1d(np.arange(len(windows)), mandatory, assume_unique=True)
    picks = rng.choice(remaining, size=limit - len(mandatory), replace=False)
    return windows[np.sort(np.concatenate((mandatory, picks)))]


class WindowData:
    def __init__(self, raw, fit_stop, lookback, batch, use_weather):
        self.bike = tf.constant(raw["bike"], tf.float32)
        self.lookback = lookback
        self.batch = batch
        calendar = make_calendar(raw["calendar"]).astype(np.float32)
        trips = np.stack((raw["bike"], raw["rent"], raw["returns"]), axis=-1).astype(np.float32)
        trips[:, 1:, 1:] = trips[:, :-1, 1:]
        trips[:, 0, 1:] = 0
        valid = raw["bike"][:, :fit_stop] >= 0
        observed = trips[:, :fit_stop][valid]
        trip_mean = observed.mean(axis=0)
        trip_scale = np.maximum(observed.std(axis=0), 0.01)
        self.normalization = dict(trip_mean=trip_mean, trip_scale=trip_scale)
        self.trips = tf.constant((trips - trip_mean) / trip_scale)
        if use_weather:
            weather = raw["weather"]
            observed_weather = weather[:fit_stop]
            mean = np.nanmean(observed_weather, axis=0)
            scale = np.maximum(np.nanstd(observed_weather, axis=0), 0.01)
            self.normalization.update(weather_mean=mean, weather_scale=scale)
            self.weather = tf.constant((weather - mean) / scale)
        else:
            self.weather = None
        self.calendar = tf.constant(calendar)
        self.n_features = 3 + calendar.shape[1] + (raw["weather"].shape[1] if use_weather else 0)

    def dataset(self, windows, shuffle=False):
        data = tf.data.Dataset.from_tensor_slices(windows)
        if shuffle:
            data = data.shuffle(min(len(windows), 32768), seed=SEED)
        return data.batch(self.batch).map(self._batch, num_parallel_calls=2).prefetch(2)

    def _batch(self, batch):
        station, target = tf.unstack(batch, axis=1)
        hours = target[:, None] + tf.range(-self.lookback, 0)
        by_station = tf.broadcast_to(station[:, None], tf.shape(hours))
        history = [
            tf.gather_nd(self.trips, tf.stack((by_station, hours), axis=-1)),
            tf.gather(self.calendar, hours),
        ]
        if self.weather is not None:
            history.append(tf.gather(self.weather, hours))
        last = tf.gather_nd(self.bike, tf.stack((station, target - 1), axis=1))
        actual = tf.gather_nd(self.bike, batch)
        return (tf.concat(history, axis=-1), station, tf.gather(self.calendar, target), last[:, None]), actual[:, None]


def train_model(raw, windows, stop, lookback, rate, epochs, batch, use_weather, validation=None):
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    data = WindowData(raw, stop, lookback, batch, use_weather)
    model = build_model(lookback, data.n_features, len(raw["station_no"]), rate)
    validation_data = data.dataset(validation) if validation is not None else None
    history = model.fit(
        data.dataset(windows, shuffle=True), validation_data=validation_data, epochs=epochs,
        shuffle=False, verbose=2,
    )
    return model, data, history


def tune(raw, train_stop, validation_stop, args):
    results = []
    for lookback in args.lookbacks:
        windows = complete_windows(raw["bike"], raw["weather"], lookback)
        train = select_period(windows, 0, train_stop)
        seen = np.unique(train[:, 0])
        valid = select_period(windows, train_stop, validation_stop, seen)
        # Common timestamps for comparing short and long history.
        key = lambda rows: rows[:, 0].astype(np.int64) * raw["bike"].shape[1] + rows[:, 1]
        valid = valid[np.isin(key(valid), args.common_validation)]
        train = sample(train, args.train_limit)
        valid = sample(valid, args.validation_limit)
        if len(train) == 0 or len(valid) == 0:
            raise ValueError("No complete training or validation windows for this experiment.")
        for rate in args.learning_rates:
            print(f"Tuning history={lookback}, learning_rate={rate}: train={len(train)}, validation={len(valid)}", flush=True)
            _, _, history = train_model(raw, train, train_stop, lookback, rate, args.epochs, args.batch, False, valid)
            losses = history.history["val_loss"]
            best = int(np.argmin(losses))
            results.append(dict(lookback=lookback, learning_rate=rate, epochs=best + 1, validation_mae=losses[best]))
    return sorted(results, key=lambda result: result["validation_mae"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/hourly.npz"))
    parser.add_argument("--output", type=Path, default=Path("outputs/experiment"))
    parser.add_argument("--stations", nargs="+", help="Limit stations by five-digit number for a pilot.")
    parser.add_argument("--lookbacks", nargs="+", type=int, default=[24, 168])
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[1e-3, 3e-4])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--train-limit", type=int, default=120_000, help="Windows per run; 0 uses all windows.")
    parser.add_argument("--validation-limit", type=int, default=40_000, help="Windows per run; 0 uses all windows.")
    args = parser.parse_args()
    if min(args.lookbacks + [args.epochs, args.batch]) < 1 or min(args.learning_rates) <= 0:
        parser.error("Lookbacks, batch size, epochs and learning rates must be positive.")
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    with np.load(args.input) as archive:
        raw = {name: archive[name] for name in archive.files}
    if args.stations:
        keep = np.isin(raw["station_no"], args.stations)
        if keep.sum() != len(set(args.stations)):
            parser.error("Requested station list contains unknown numbers.")
        for name in ("station_no", "station_name", "bike", "rent", "returns"):
            raw[name] = raw[name][keep]
    start = datetime.fromisoformat(raw["start"].item())
    train_stop = (TRAIN_END - start) // HOUR
    validation_stop = (VALIDATION_END - start) // HOUR
    longest = complete_windows(raw["bike"], raw["weather"], max(args.lookbacks))
    seen = np.unique(select_period(longest, 0, train_stop)[:, 0])
    longest_validation = select_period(longest, train_stop, validation_stop, seen)
    args.common_validation = (
        longest_validation[:, 0].astype(np.int64) * raw["bike"].shape[1] + longest_validation[:, 1]
    )
    tuning = tune(raw, train_stop, validation_stop, args)
    best = tuning[0]
    windows = complete_windows(raw["bike"], raw["weather"], best["lookback"])
    all_final_train = select_period(windows, 0, validation_stop)
    final_train = sample(all_final_train, args.train_limit)
    final_seen = np.unique(final_train[:, 0])
    test = select_period(windows, validation_stop, raw["bike"].shape[1], final_seen)
    if len(test) == 0:
        raise ValueError("No eligible test windows.")
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = []
    for included, name in [(False, "without_asos"), (True, "with_asos")]:
        print(f"Final {name}: train={len(final_train)}, test={len(test)}", flush=True)
        model, data, _ = train_model(
            raw, final_train, validation_stop, best["lookback"], best["learning_rate"], best["epochs"],
            args.batch, included,
        )
        model.save(args.output / f"{name}.keras")
        np.savez(args.output / f"{name}_inputs.npz", station_no=raw["station_no"], **data.normalization)
        prediction = model.predict(data.dataset(test), verbose=0)
        predictions.append(np.maximum(prediction[:, 0], 0))
    stations, targets = test.T
    actual = raw["bike"][stations, targets]
    baseline = raw["bike"][stations, targets - 1]
    methods = dict(persistence=baseline, without_asos=predictions[0], with_asos=predictions[1])

    def mae(mask):
        return {name: float(np.abs(values[mask] - actual[mask]).mean()) for name, values in methods.items()}

    quarters = [(2025, m) for m in (1, 4, 7, 10)] + [(2026, 1)]
    edges = [(datetime(year, month, 1) - start) // HOUR for year, month in quarters]
    quarter_mae = {}
    for index, (left, right) in enumerate(zip(edges, edges[1:]), start=1):
        mask = (targets >= left) & (targets < right)
        if mask.any():
            quarter_mae[f"Q{index}"] = {"samples": int(mask.sum()), "mae": mae(mask)}
    observed_before_test = (raw["bike"][:, :validation_stop] >= 0).any(axis=1)
    observed_in_test = (raw["bike"][:, validation_stop:] >= 0).any(axis=1)
    cold = raw["station_no"][~observed_before_test & observed_in_test].tolist()
    has_training_window = np.isin(np.arange(len(raw["station_no"])), final_seen)
    no_training_window = raw["station_no"][
        observed_before_test & observed_in_test & ~has_training_window
    ].tolist()
    observed_before_test_count = int(observed_before_test.sum())
    observed_test_rows = int((raw["bike"][final_seen, validation_stop:] >= 0).sum())
    metrics = dict(
        tuning=tuning, best=best, seed=SEED, asos_lag_hours=int(raw["asos_lag_hours"]),
        station_count=int(len(raw["station_no"])), observed_pretest_station_count=observed_before_test_count,
        train_windows=int(len(final_train)), available_train_windows=int(len(all_final_train)),
        eligible_test_windows=int(len(test)), test_station_count=int(len(np.unique(stations))),
        observed_test_rows_for_trained_stations=observed_test_rows,
        cold_start_stations=cold, stations_without_complete_training_window=no_training_window,
        mae=mae(slice(None)), quarterly=quarter_mae,
    )
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    dates = [(start + index * HOUR).isoformat(sep=" ") for index in range(raw["bike"].shape[1])]
    with gzip.open(args.output / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["station_no", "datetime", "actual", *methods])
        writer.writerows(
            (raw["station_no"][station], dates[t], actual[i], baseline[i], predictions[0][i], predictions[1][i])
            for i, (station, t) in enumerate(test)
        )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
