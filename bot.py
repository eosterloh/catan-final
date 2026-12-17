import sys
import random

from catanatron.game import Game
from catanatron.models.player import Color, Player, RandomPlayer
from catanatron.models.enums import RESOURCES, SETTLEMENT, CITY, KNIGHT
from catanatron.models.board import get_node_distances
from catanatron.state_functions import (
  get_actual_victory_points,
  get_visible_victory_points,
  get_player_buildings,
  get_player_freqdeck,
  get_longest_road_length,
  get_played_dev_cards,
  get_enemy_colors,
  player_key,
  player_num_dev_cards,
  player_num_resource_cards,
)
from catanatron.features import get_node_production, reachability_features
from catanatron.players.tree_search_utils import execute_spectrum, list_prunned_actions
from catanatron.players.weighted_random import WeightedRandomPlayer
from catanatron.players.value import ValueFunctionPlayer

from heuristic import h


COLORS = [Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE]


def player_pips(board, state, color):
  robber = board.robber_coordinate
  settles = get_player_buildings(state, color, SETTLEMENT)
  cities = get_player_buildings(state, color, CITY)
  pips = {}
  
  for r in RESOURCES:
    p = 0
    for n in settles:
      p = p + get_node_production(board.map, n, r, robber)
    for n in cities:
      p = p + 2 * get_node_production(board.map, n, r, robber)
    pips[r] = p * 36

  nums = set()

  for n in settles:
    for tile in board.map.adjacent_tiles[n]:
      if tile.number is not None:
        nums.add(tile.number)
  for n in cities:
    for tile in board.map.adjacent_tiles[n]:
      if tile.number is not None:
        nums.add(tile.number)

  return pips, len(nums)


def open_port_synergy(board, color, pips, owned_ports):
  comps = board.connected_components.get(color, [])
  my_nodes = set()
  for c in comps:
    for n in c:
      my_nodes.add(n)
  if len(my_nodes) == 0:
    return 0

  buildable = board.board_buildable_ids
  dists = get_node_distances()
  best = 0

  for res in board.map.port_nodes:
    port_nodes = board.map.port_nodes[res]
    if res is None:
      continue
    if res in owned_ports:
      continue
    rp = pips[res]
    if rp <= 0:
      continue
    for pn in port_nodes:
      if pn not in buildable:
        continue
      d = None
      for u in my_nodes:
        du = dists[u][pn]
        if d is None or du < d:
          d = du
      if d <= 3:
        score = rp / (1 + d)
        if score > best:
          best = score

  return best


def extract_features(game, color):
  state = game.state
  board = state.board
  pkey = player_key(state, color)

  vp = get_actual_victory_points(state, color)
  settles = get_player_buildings(state, color, SETTLEMENT)
  cities = get_player_buildings(state, color, CITY)
  n_settles = len(settles)
  n_cities = len(cities)

  pips, n_nums = player_pips(board, state, color)
  pips_total = 0
  n_res = 0
  for v in pips.values():
    pips_total = pips_total + v
    if v > 0:
      n_res = n_res + 1

  if pips["WHEAT"] == 0:
    miss_wheat = 1
  else:
    miss_wheat = 0
  if pips["ORE"] == 0:
    miss_ore = 1
  else:
    miss_ore = 0
  if n_res == 5:
    all_5 = 1
  else:
    all_5 = 0

  ports = board.get_player_port_resources(color)
  if None in ports:
    has_3to1 = 1
  else:
    has_3to1 = 0
  ports_2to1 = []
  for r in ports:
    if r is not None:
      ports_2to1.append(r)
  port_2to1_pips = 0
  for r in ports_2to1:
    port_2to1_pips = port_2to1_pips + pips[r]
  port_syn = open_port_synergy(board, color, pips, ports)

  reach = reachability_features(game, color, levels=2)
  r0 = 0
  r1 = 0
  r2 = 0
  for r in RESOURCES:
    r0 = r0 + reach["P0_0_ROAD_REACHABLE_" + r]
    r1 = r1 + reach["P0_1_ROAD_REACHABLE_" + r]
    r2 = r2 + reach["P0_2_ROAD_REACHABLE_" + r]
  r0 = r0 * 36
  r1 = r1 * 36
  r2 = r2 * 36

  hand = get_player_freqdeck(state, color)
  hand_size = player_num_resource_cards(state, color)
  over_7 = hand_size - 7
  if over_7 < 0:
    over_7 = 0

  knights = get_played_dev_cards(state, color, KNIGHT)
  devs = player_num_dev_cards(state, color)
  road_len = get_longest_road_length(state, color)
  if state.player_state[pkey + "_HAS_ARMY"]:
    has_army = 1
  else:
    has_army = 0
  if board.road_color == color:
    has_road = 1
  else:
    has_road = 0

  max_evp = 0
  max_epips = 0
  enemies = get_enemy_colors(state.colors, color)
  for opp in enemies:
    evp = get_visible_victory_points(state, opp)
    ep, _ = player_pips(board, state, opp)
    epips_total = 0
    for v in ep.values():
      epips_total = epips_total + v
    if evp > max_evp:
      max_evp = evp
    if epips_total > max_epips:
      max_epips = epips_total

  return {
    "vp": vp,
    "num_settlements": n_settles,
    "num_cities": n_cities,
    "pips_wood": pips["WOOD"],
    "pips_brick": pips["BRICK"],
    "pips_sheep": pips["SHEEP"],
    "pips_wheat": pips["WHEAT"],
    "pips_ore": pips["ORE"],
    "pips_total": pips_total,
    "n_resources": n_res,
    "n_distinct_nums": n_nums,
    "missing_wheat": miss_wheat,
    "missing_ore": miss_ore,
    "has_all_5": all_5,
    "has_3to1_port": has_3to1,
    "num_2to1_ports": len(ports_2to1),
    "port_2to1_pips": port_2to1_pips,
    "open_2to1_synergy": port_syn,
    "reach_0road": r0,
    "reach_1road": r1,
    "reach_2road": r2,
    "hand_size": hand_size,
    "over_7": over_7,
    "hand_wood": hand[0],
    "hand_brick": hand[1],
    "hand_sheep": hand[2],
    "hand_wheat": hand[3],
    "hand_ore": hand[4],
    "knights_played": knights,
    "devs_in_hand": devs,
    "road_len": road_len,
    "has_army": has_army,
    "has_road": has_road,
    "max_enemy_vp": max_evp,
    "max_enemy_pips": max_epips,
    "vp_gap": vp - max_evp,
  }


class MyBot(Player):
  def __init__(self, color, score_fn=h):
    super().__init__(color)
    self.score_fn = score_fn

  def decide(self, game, playable_actions):
    if len(playable_actions) == 1:
      return playable_actions[0]

    actions = list_prunned_actions(game)
    if not actions:
      actions = list(playable_actions)

    best_a = actions[0]
    best_s = None
    for a in actions:
      outcomes = execute_spectrum(game, a)
      s = 0
      for sim, p in outcomes:
        s = s + p * self.score_fn(extract_features(sim, self.color))
      if best_s is None or s > best_s:
        best_s = s
        best_a = a
    return best_a


OPPONENTS = {
  "random": RandomPlayer,
  "weighted": WeightedRandomPlayer,
  "value": ValueFunctionPlayer,
  "self": MyBot,
}


def play(opp, seed):
  rng = random.Random(seed)
  seats = []
  for col in COLORS:
    seats.append(col)
  rng.shuffle(seats)
  hero = rng.randrange(4)
  players = []
  i = 0
  for col in seats:
    if i == hero:
      players.append(MyBot(col))
    else:
      players.append(OPPONENTS[opp](col))
    i = i + 1
  game = Game(players)
  winner = game.play()
  if winner == seats[hero]:
    return 1
  return 0


if __name__ == "__main__":
  opp = sys.argv[1]
  n = int(sys.argv[2])
  wins = 0
  i = 0
  while i < n:
    wins = wins + play(opp, i)
    i = i + 1
  print(wins, n)
