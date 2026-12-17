import os
import pickle
import random

import numpy as np
import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from catanatron.models.player import Color
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.players.value import ValueFunctionPlayer

from model import feature_names, MODEL_PATH, SCALER_PATH, MyPlayer, play_game

DATA_URL = "https://github.com/eosterloh/catan-final/releases/download/data/train_data.npz"
DATA_PATH = os.path.join(os.path.dirname(__file__), "train_data.npz")


def build_model():
  model = keras.Sequential([
    keras.Input(shape=(len(feature_names),)),
    layers.Dense(128, activation="relu"),
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
  ])
  return model


def pretrain(X, y, epochs=6, batch_size=4096):
  X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

  scaler = StandardScaler()
  X_train = scaler.fit_transform(X_train)
  X_val = scaler.transform(X_val)

  with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)

  model = build_model()
  model.compile(
    optimizer=keras.optimizers.Adam(3e-4),
    loss="bce",
  )
  model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=epochs,
    batch_size=batch_size,
    verbose=2,
  )
  model.save(MODEL_PATH)
  return model, scaler


def eval_bot(model, scaler, opp_class, games=10):
  wins = 0
  total_vp = 0
  for i in range(games):
    colors = [Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE]
    random.shuffle(colors)
    hero = colors[0]

    players = [MyPlayer(hero, model=model, scaler=scaler, epsilon=0.0)]
    for col in colors[1:]:
      players.append(opp_class(col))

    winner, vps = play_game(players, record=False)
    if winner == hero:
      wins += 1
    total_vp += vps[hero.name]

  return 100.0 * wins / games, total_vp / games


def generate_self_play_games(model, scaler, n_games=20, eps=0.15):
  all_X = []
  all_y = []
  for i in range(n_games):
    colors = [Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE]
    players = []
    for col in colors:
      players.append(MyPlayer(col, model=model, scaler=scaler, epsilon=eps))
    _, _, X, y = play_game(players, record=True)
    if len(X) > 0:
      all_X.append(X)
      all_y.append(y)
  return np.concatenate(all_X, axis=0), np.concatenate(all_y, axis=0)


def self_play(model, scaler, rounds=4, games_per_round=20):
  model.compile(
    optimizer=keras.optimizers.Adam(1e-4),
    loss="bce",
  )

  wr_w, vp_w = eval_bot(model, scaler, WeightedRandomPlayer, games=10)
  wr_v, vp_v = eval_bot(model, scaler, ValueFunctionPlayer, games=10)
  print("round 0 | vs weighted:", round(wr_w, 1), "% vp:", round(vp_w, 1), "| vs value:", round(wr_v, 1), "% vp:", round(vp_v, 1))

  buf_X = []
  buf_y = []
  best_wr = wr_w

  for r in range(1, rounds + 1):

    X_new, y_new = generate_self_play_games(model, scaler, n_games=games_per_round, eps=0.15)
    buf_X.append(X_new)

    buf_y.append(y_new)

    if len(buf_X) > 3:
      buf_X.pop(0)
      buf_y.pop(0)

    X_buf = np.concatenate(buf_X, axis=0)
    y_buf = np.concatenate(buf_y, axis=0)
    X_buf = scaler.transform(X_buf)
    model.fit(X_buf, y_buf, epochs=4, batch_size=512, verbose=0)

    wr_w, vp_w = eval_bot(model, scaler, WeightedRandomPlayer, games=10)
    wr_v, vp_v = eval_bot(model, scaler, ValueFunctionPlayer, games=10)
    print("round", r, "| rows:", len(X_new), "| vs weighted:", round(wr_w, 1), "% vp:", round(vp_w, 1), "| vs value:", round(wr_v, 1), "% vp:", round(vp_v, 1))
    if wr_w >= best_wr:
      best_wr = wr_w
      model.save(MODEL_PATH)
      print("saved")


if not os.path.exists(DATA_PATH):
  raise SystemExit(DATA_URL)

d = np.load(DATA_PATH)
model, scaler = pretrain(d["X"], d["y"], epochs=6, batch_size=4096)
self_play(model, scaler, rounds=1000, games_per_round=20)
