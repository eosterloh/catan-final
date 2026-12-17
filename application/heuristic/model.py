import os
import pickle
import random

import numpy as np
import keras

from catanatron.game import Game
from catanatron.models.player import Color, Player
from catanatron.models.enums import RESOURCES, SETTLEMENT, CITY, KNIGHT
from catanatron.state_functions import (
  get_actual_victory_points,
  get_visible_victory_points,
  get_player_buildings,
  get_longest_road_length,
  get_played_dev_cards,
  get_enemy_colors,
  player_key,
  player_num_resource_cards,
  player_num_dev_cards,
)
from catanatron.features import get_node_production, reachability_features
from catanatron.players.tree_search_utils import execute_spectrum, list_prunned_actions
from catanatron.players.weighted_random import WeightedRandomPlayer


feature_names = [
  "vp", "pips_total", "pips_wheat", "pips_ore",
  "n_resources", "missing_wheat", "missing_ore",
  "has_3to1", "port_2to1_pips", "reach_1road_pips",
  "hand_size", "over_7_cards",
  "knights_played", "devs_in_hand", "road_len", "max_enemy_vp",
  "turn_num", "vp_gap", "vp_ratio",
  "num_settlements", "num_cities",
  "has_longest_road", "has_largest_army", "max_enemy_pips",
]

MODEL_PATH = os.path.join(os.path.dirname(__file__), "value_mlp.keras")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "scaler.pkl")


def get_pips(board, state, color):
  robber = board.robber_coordinate
  settles = get_player_buildings(state, color, SETTLEMENT)
  cities = get_player_buildings(state, color, CITY)

  pips = {}
  for res in RESOURCES:
    prob = 0.0
    for n in settles:
      prob += get_node_production(board.map, n, res, robber)
    for n in cities:
      prob += 2 * get_node_production(board.map, n, res, robber)
    pips[res] = prob * 36.0

  return pips, len(settles), len(cities)


def extract_features(game, color):
  state = game.state
  board = state.board
  pkey = player_key(state, color)

  vp = get_actual_victory_points(state, color)

  pips, n_settles, n_cities = get_pips(board, state, color)
  pips_total = 0
  for v in pips.values():
    pips_total = pips_total + v

  n_resources = 0.0
  for p in pips.values():
    if p > 0:
      n_resources += 1.0

  ports = board.get_player_port_resources(color)
  if None in ports:
    has_3to1 = 1
  else:
    has_3to1 = 0

  port_2to1_pips = 0.0
  for r in ports:
    if r is not None:
      port_2to1_pips += pips[r]

  reach = reachability_features(game, color, levels=2)
  reach_1road = 0.0
  for r in RESOURCES:
    reach_1road += reach["P0_1_ROAD_REACHABLE_" + r] * 36.0

  hand_size = player_num_resource_cards(state, color)
  over_7 = hand_size - 7
  if over_7 < 0:
    over_7 = 0

  knights = get_played_dev_cards(state, color, KNIGHT)
  devs_in_hand = player_num_dev_cards(state, color)
  road_len = get_longest_road_length(state, color)
  if board.road_color == color:
    has_lr = 1
  else:
    has_lr = 0
  if state.player_state[pkey + "_HAS_ARMY"]:
    has_la = 1
  else:
    has_la = 0

  max_enemy_vp = 0.0
  max_enemy_pips = 0.0
  for opp in get_enemy_colors(state.colors, color):
    evp = get_visible_victory_points(state, opp)
    got = get_pips(board, state, opp)
    epips = got[0]
    epips_total = 0
    for v in epips.values():
      epips_total = epips_total + v
    if evp > max_enemy_vp:
      max_enemy_vp = evp
    if epips_total > max_enemy_pips:
      max_enemy_pips = epips_total

  if pips["WHEAT"] == 0:
    missing_wheat = 1
  else:
    missing_wheat = 0
  if pips["ORE"] == 0:
    missing_ore = 1
  else:
    missing_ore = 0
  denom = max_enemy_vp
  if denom < 1:
    denom = 1
  vp_ratio = vp / denom

  return {
    "vp": vp,
    "pips_total": pips_total,
    "pips_wheat": pips["WHEAT"],
    "pips_ore": pips["ORE"],
    "n_resources": n_resources,
    "missing_wheat": missing_wheat,
    "missing_ore": missing_ore,
    "has_3to1": has_3to1,
    "port_2to1_pips": port_2to1_pips,
    "reach_1road_pips": reach_1road,
    "hand_size": hand_size,
    "over_7_cards": over_7,
    "knights_played": knights,
    "devs_in_hand": devs_in_hand,
    "road_len": road_len,
    "max_enemy_vp": max_enemy_vp,
    "turn_num": state.num_turns,
    "vp_gap": vp - max_enemy_vp,
    "vp_ratio": vp_ratio,
    "num_settlements": n_settles,
    "num_cities": n_cities,
    "has_longest_road": has_lr,
    "has_largest_army": has_la,
    "max_enemy_pips": max_enemy_pips,
  }


def to_vec(features):
  vals = []
  for name in feature_names:
    vals.append(features[name])
  return np.array(vals, dtype=np.float32)


class MyPlayer(Player):
  def __init__(self, color, model, scaler, epsilon=0.0):
    super().__init__(color)
    self.model = model
    self.scaler = scaler
    self.epsilon = epsilon

  def h(self, game):
    feats = extract_features(game, self.color)
    if feats["vp"] >= 10:
      return float("inf")
    if feats["max_enemy_vp"] >= 10:
      return float("-inf")

    x = to_vec(feats).reshape(1, -1)
    x = self.scaler.transform(x)
    out = self.model(x, training=False)
    nums = keras.ops.convert_to_numpy(out)
    return nums[0, 0]

  def decide(self, game, playable_actions):
    if len(playable_actions) == 1:
      return playable_actions[0]

    actions = list_prunned_actions(game)
    if not actions:
      actions = list(playable_actions)

    if self.epsilon > 0 and random.random() < self.epsilon:
      return random.choice(actions)

    best_action = actions[0]
    best_score = None

    for action in actions:
      outcomes = execute_spectrum(game, action)
      score = 0
      for next_game, prob in outcomes:
        score = score + prob * self.h(next_game)
      if best_score is None or score > best_score:
        best_score = score
        best_action = action

    return best_action


def play_game(players, record=True):
  game = Game(players)
  xs = []
  who = []
  last_turn = -1

  while game.winning_color() is None:
    game.play_tick()

    if record and not game.state.is_initial_build_phase and game.state.num_turns != last_turn:
      last_turn = game.state.num_turns
      if game.winning_color() is not None:
        break
      for col in game.state.colors:
        xs.append(to_vec(extract_features(game, col)))
        who.append(col)

  winner = game.winning_color()
  vps = {}
  for c in game.state.colors:
    vps[c.name] = get_actual_victory_points(game.state, c)

  if not record:
    return winner, vps

  if len(xs) > 0:
    X = np.stack(xs)
  else:
    X = np.empty((0, len(feature_names)), dtype=np.float32)

  ys = []
  for c in who:
    if c == winner:
      ys.append(1.0)
    else:
      ys.append(0.0)
  y = np.array(ys, dtype=np.float32)

  return winner, vps, X, y


def main():
  model = keras.saving.load_model(MODEL_PATH)
  with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

  wins = 0
  n_games = 5
  for g in range(n_games):
    colors = [Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE]
    random.shuffle(colors)
    hero = colors[0]

    players = [MyPlayer(hero, model=model, scaler=scaler)]
    for col in colors[1:]:
      players.append(WeightedRandomPlayer(col))

    winner, vps, X, y = play_game(players, record=True)
    won = (winner == hero)
    if won:
      wins += 1
    print("game", g + 1, "hero:", hero.name, "won:", won, "vps:", vps, "states:", len(X))

  print("wins:", wins, "out of", n_games, "win rate:", round(100 * wins / n_games, 1), "%")
